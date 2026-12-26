"""chunks.jsonl -> vector store, through LangChain's Indexing API.

Only new or changed chunks are embedded, and vectors whose chunks are gone are deleted after
every new one is stored. A run that would drop more than half of the recorded vectors is
refused before the model is loaded or anything is written.

The records remember which output folder owns them. A copy of that folder is refused: its
records list the original's vectors, so syncing it would delete them. A moved folder takes over.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from langchain_core.documents import Document
from langchain_core.indexing import index

from ragpipe.config import Config
from ragpipe.embedding.embedders import build_embedder
from ragpipe.indexing.prepare import IndexingError, prepare_chunks
from ragpipe.indexing.stores import RECORD_NAMESPACES, VECTOR_STORES
from ragpipe.io import read_jsonl

RECORDS_FILE = "record_manager.db"
# Also the upsert size: Pinecone takes 2 MB a request, and a record can be about 60 KB.
BATCH_SIZE = 16
DELETE_BATCH_SIZE = 1000  # Pinecone's limit on ids per delete
_PENDING = "pending:"  # record namespace prefix for the sync that has started but not finished
_OWNER = "owner"  # record namespace whose one key is the output folder these records belong to


@dataclass
class IndexResult:
    added: int
    skipped: int
    deleted: int
    namespace: str


@dataclass
class Shrink:
    recorded: int
    new: int
    namespace: str


@dataclass
class _Plan:
    """One read of the chunk files, so the guard and the sync judge the same data."""

    docs: list[Document]
    namespace: str
    owner: str

    def key(self, doc: Document) -> str:
        """The vector id. It includes the output folder, so that two folders sharing a
        namespace never own, and so never delete, the same vector."""
        text = json.dumps([self.owner, doc.page_content, doc.metadata],
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def digest(self) -> str:
        keys = "\n".join(sorted(self.key(doc) for doc in self.docs))
        return hashlib.sha256(keys.encode("ascii")).hexdigest()


def _namespace(cfg: Config, chunks: list[Document]) -> str:
    strategies = {chunk.metadata.get("strategy") for chunk in chunks}
    if len(strategies) > 1:
        names = ", ".join(sorted(str(s) for s in strategies))
        raise IndexingError(f"chunks.jsonl holds more than one chunking strategy ({names}); "
                            "run `ragpipe chunk` again")
    if not cfg.vector_store.namespace_from_strategy:
        return cfg.vector_store.namespace
    if not chunks:
        return cfg.chunking.strategy
    [strategy] = strategies
    if not strategy:
        raise IndexingError("chunks have no strategy in their metadata; run `ragpipe chunk` again")
    return strategy


def _load(cfg: Config, out_dir: Path) -> _Plan:
    if cfg.embedding is None or cfg.vector_store is None:
        raise ValueError("indexing needs the embedding and vector_store blocks in the config")
    path = out_dir / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `ragpipe chunk` first")
    chunks = read_jsonl(path)
    if any("source" not in chunk.metadata for chunk in chunks):
        raise IndexingError("chunks have no source in their metadata; run `ragpipe chunk` again")
    namespace = _namespace(cfg, chunks)
    # parents.jsonl is read only when a chunk points into it: it may be left from an earlier run.
    parents_path = out_dir / "parents.jsonl"
    needs_parents = any(chunk.metadata.get("parent_id") is not None for chunk in chunks)
    parents = read_jsonl(parents_path) if needs_parents and parents_path.exists() else []
    docs = prepare_chunks(chunks, parents, cfg.chunking.title_in_chunks)
    plan = _Plan(docs, namespace, str(out_dir.resolve()))
    # Identical chunks become one vector, so they must count once.
    plan.docs = list({plan.key(doc): doc for doc in plan.docs}.values())
    return plan


@contextmanager
def _records(out_dir: Path, namespace: str) -> Iterator:
    from langchain_classic.indexes import SQLRecordManager
    from sqlalchemy.engine import URL

    url = URL.create("sqlite", database=str(out_dir / RECORDS_FILE))
    records = SQLRecordManager(namespace, db_url=url)
    try:
        yield records
    finally:
        records.engine.dispose()


def _check_owner(out_dir: Path) -> None:
    """Refuse a copied output folder. Reads only.

    Records with no owner (written before owners were recorded) are accepted. So is a moved
    folder: the original no longer has its records.
    """
    database = out_dir / RECORDS_FILE
    if not database.exists():
        return
    from sqlalchemy import inspect

    with _records(out_dir, _OWNER) as owners:
        if not inspect(owners.engine).has_table("upsertion_record"):
            return
        recorded = owners.list_keys()
    here = out_dir.resolve()
    for owner in recorded:
        original = Path(owner) / RECORDS_FILE
        # samefile: a moved folder may be reachable through a link at its old path.
        if owner != str(here) and original.exists() and not original.samefile(database):
            raise IndexingError(
                f"{here} is a copy of {owner}: its records list the vectors of that folder, and "
                f"indexing the copy would delete them. To index the copy, delete "
                f"{here / RECORDS_FILE} and run again; that run only adds vectors")


def _take_ownership(out_dir: Path) -> None:
    here = str(out_dir.resolve())
    with _records(out_dir, _OWNER) as owners:
        recorded = owners.list_keys()
        if recorded != [here]:
            owners.delete_keys(recorded)
            owners.update([here])


def _recorded(out_dir: Path, record_namespace: str, digest: str) -> int:
    """How many vectors the guard protects. Reads only; creates no file or table.

    0 when this exact set of chunks already passed the guard and its sync was interrupted:
    the records then hold old and new keys together, and counting them would block the retry.
    """
    if not (out_dir / RECORDS_FILE).exists():
        return 0
    from sqlalchemy import inspect

    with _records(out_dir, record_namespace) as records:
        if not inspect(records.engine).has_table("upsertion_record"):
            return 0
        count = len(records.list_keys())
    with _records(out_dir, _PENDING + record_namespace) as pending:
        if digest in pending.list_keys():
            return 0
    return count


def _too_small(cfg: Config, plan: _Plan, out_dir: Path) -> Shrink | None:
    """The shrink that needs approval, if there is one."""
    new = len(plan.docs)
    if new and cfg.vector_store.allow_shrink:
        return None
    record_namespace = RECORD_NAMESPACES[cfg.vector_store.provider](cfg, plan.namespace)
    if record_namespace is None:
        return None
    recorded = _recorded(out_dir, record_namespace, plan.digest())
    if new * 2 >= recorded:
        return None
    return Shrink(recorded, new, plan.namespace)


def check_shrink(cfg: Config, out_dir: Path) -> Shrink | None:
    """What ``run_indexing`` would refuse without an approval, or None.

    Also None when there is no index yet. Creates nothing and does not load the model.
    Raises ``IndexingError`` for a copied output folder, as ``run_indexing`` does.
    """
    out_dir = Path(out_dir)
    plan = _load(cfg, out_dir)
    _check_owner(out_dir)
    return _too_small(cfg, plan, out_dir)


def run_indexing(cfg: Config, out_dir: Path, approved_count: int | None = None) -> IndexResult:
    """Make the namespace match ``chunks.jsonl`` for the vectors this ``out_dir`` owns.

    ``approved_count`` accepts a shrink to exactly that many chunks. No setting or approval
    lets an empty set through. Running again after a crash finishes the job.
    """
    out_dir = Path(out_dir)
    plan = _load(cfg, out_dir)
    _check_owner(out_dir)
    if not plan.docs:
        raise IndexingError("there are no chunks to index, which would delete every vector; "
                            "refused, even with vector_store.allow_shrink")
    if approved_count != len(plan.docs):
        shrink = _too_small(cfg, plan, out_dir)
        if shrink is not None:
            raise IndexingError(
                f"namespace {shrink.namespace!r} would shrink from {shrink.recorded} to "
                f"{shrink.new} chunks; check chunks.jsonl, or set vector_store.allow_shrink: "
                "true if this is intended")

    embeddings = build_embedder(cfg.embedding)
    handle = VECTOR_STORES[cfg.vector_store.provider](cfg, embeddings, plan.namespace)
    with _records(out_dir, handle.record_namespace) as records, \
            _records(out_dir, _PENDING + handle.record_namespace) as pending:
        records.create_schema()
        _take_ownership(out_dir)  # before the sync, so an interrupted one is still owned
        pending.delete_keys(pending.list_keys())
        pending.update([plan.digest()])
        result = index(plan.docs, records, handle.store, cleanup="full", source_id_key="source",
                       key_encoder=plan.key, batch_size=BATCH_SIZE,
                       cleanup_batch_size=DELETE_BATCH_SIZE)
        pending.delete_keys(pending.list_keys())
    return IndexResult(result["num_added"] + result["num_updated"], result["num_skipped"],
                       result["num_deleted"], plan.namespace)
