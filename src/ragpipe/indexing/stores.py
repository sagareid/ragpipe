"""Vector stores, registered by the provider name used in config.

pinecone and chromadb are imported only when a store is opened. ragpipe never deletes an index,
and never writes to one it did not create.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from ragpipe.config import Config, VectorStoreConfig
from ragpipe.embedding.embedders import build_embedder
from ragpipe.indexing.prepare import IndexingError

METRIC = "cosine"
READY_TIMEOUT_S = 300
_NEW_INDEX = "use a new vector_store.index"
_EMBEDDER_PACKAGES = ("langchain_huggingface", "sentence_transformers", "langchain_classic",
                      "greenlet")
# provider -> (package, the extra that installs it)
_PACKAGES = {
    "pinecone": [*((name, "index") for name in _EMBEDDER_PACKAGES),
                 ("pinecone", "index"), ("langchain_pinecone", "index")],
    "chroma": [*((name, "index") for name in _EMBEDDER_PACKAGES),
               ("langchain_chroma", "chroma")],
}
_sleep = time.sleep
_monotonic = time.monotonic


@dataclass
class StoreHandle:
    """An open store, and the record manager namespace that belongs to its index."""

    store: VectorStore
    record_namespace: str


def _api_key() -> str:
    """The Pinecone key. Errors never include it, so it cannot reach a log."""
    key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not key:
        raise ValueError("PINECONE_API_KEY is not set (add it to .env)")
    if not (key.isascii() and key.isprintable()):
        # An HTTP library would reject it with a message that quotes the whole value.
        raise ValueError("PINECONE_API_KEY has characters a key cannot contain; check .env")
    return key


def check_index_ready(cfg: Config) -> None:
    """Raise ``ValueError`` before any slow work. Checks packages and the key only."""
    if cfg.vector_store is None:
        raise ValueError("indexing needs the embedding and vector_store blocks in the config")
    provider = cfg.vector_store.provider
    missing = [(name, extra) for name, extra in _PACKAGES[provider] if find_spec(name) is None]
    if missing:
        names = ", ".join(name for name, _ in missing)
        extras = ",".join(sorted({extra for _, extra in missing}, reverse=True))
        raise ValueError(f"{provider} indexing needs {names}: pip install -e '.[{extras}]'")
    if provider == "pinecone":
        _api_key()


def _model_tag(model: str) -> str:
    """``model`` as a Pinecone tag value: at most 120 of the characters every API version allows."""
    base = model.replace("/", "_")
    safe = re.sub(r"[^A-Za-z0-9_.-]", "-", base)
    if safe == base and len(safe) <= 120:
        return safe
    # Something else was changed: add a digest so that different models stay different.
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    return f"{safe[:107]}-{digest}"


def _tags(description: Any) -> dict:
    tags = getattr(description, "tags", None)
    if tags is None:
        return {}
    return tags.to_dict() if hasattr(tags, "to_dict") else dict(tags)


def _validate(description: Any, name: str, model: str, dimension: int | None) -> str:
    """The generation of an index ragpipe created for this model, else ``IndexingError``.

    ``dimension`` is None when no model is loaded; the size is then checked on opening.
    """
    tags = _tags(description)
    tagged_model, generation = tags.get("embedding_model"), tags.get("generation")
    if not tagged_model or not generation:
        raise IndexingError(f"index {name!r} was not created by ragpipe (it lacks the "
                            f"embedding_model and generation tags); {_NEW_INDEX}")
    if description.metric != METRIC:
        raise IndexingError(f"index {name!r} uses the {description.metric} metric, not {METRIC}; "
                            f"{_NEW_INDEX}")
    size = description.dimension if dimension is None else dimension
    if tagged_model != _model_tag(model) or description.dimension != size:
        wanted = model if dimension is None else f"{model} of size {dimension}"
        raise IndexingError(f"index {name!r} holds {tagged_model} vectors of size "
                            f"{description.dimension}, but the config gives {wanted}; "
                            f"{_NEW_INDEX}")
    return generation


def _wait_until_ready(pc: Any, name: str, description: Any) -> None:
    deadline = _monotonic() + READY_TIMEOUT_S
    while not description.status.ready:
        if description.status.state == "InitializationFailed":
            raise IndexingError(f"index {name!r} failed to initialize; check the Pinecone console")
        if _monotonic() >= deadline:
            raise IndexingError(f"index {name!r} is not ready after {READY_TIMEOUT_S} seconds; "
                                "try again later")
        _sleep(2)
        description = pc.describe_index(name)


def ensure_pinecone_index(pc: Any, cfg: VectorStoreConfig, model: str, dimension: int) -> str:
    """Create the index if it is missing, wait until it is ready and return its generation."""
    name = cfg.index
    if not pc.has_index(name):
        try:
            pc.create_index(
                name=name,
                spec={"serverless": {"cloud": cfg.cloud, "region": cfg.region}},
                dimension=dimension,
                metric=METRIC,
                timeout=-1,  # waited for below, the same way as for an existing index
                tags={"embedding_model": _model_tag(model), "generation": uuid.uuid4().hex},
            )
        except Exception as exc:
            if getattr(exc, "status", None) != 409:  # 409: another process created it first
                raise
    description = pc.describe_index(name)
    generation = _validate(description, name, model, dimension)
    _wait_until_ready(pc, name, description)
    return generation


def read_pinecone_generation(pc: Any, cfg: VectorStoreConfig, model: str) -> str | None:
    """The generation of an existing index, or None. Creates and waits for nothing."""
    name = cfg.index
    if not pc.has_index(name):
        return None
    return _validate(pc.describe_index(name), name, model, None)


def _record_namespace(provider: str, index: str, generation: str, namespace: str) -> str:
    return f"{provider}/{index}/{generation}/{namespace}"


def _dimension(embeddings: Embeddings) -> int:
    return len(embeddings.embed_query("dimension probe"))


def _pinecone(cfg: Config, embeddings: Embeddings, namespace: str) -> StoreHandle:
    key = _api_key()
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone

    name = cfg.vector_store.index
    pc = Pinecone(api_key=key)
    generation = ensure_pinecone_index(pc, cfg.vector_store, cfg.embedding.model,
                                       _dimension(embeddings))
    store = PineconeVectorStore(index=pc.Index(name), embedding=embeddings, namespace=namespace)
    return StoreHandle(store, _record_namespace("pinecone", name, generation, namespace))


def _chroma_settings() -> Any:
    from chromadb.config import Settings

    # _env_file=None: chromadb would otherwise read .env itself.
    return Settings(_env_file=None, anonymized_telemetry=False)


def _collection_name(index: str, namespace: str) -> str:
    """``{index}-{namespace}``, or a safe stand-in when Chroma would refuse that."""
    name = f"{index}-{namespace}"
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]", name) and ".." not in name:
        return name
    readable = re.sub(r"[^a-zA-Z0-9_-]", "-", name)[:40]
    digest = hashlib.sha256(json.dumps([index, namespace]).encode("utf-8")).hexdigest()[:16]
    return f"c-{readable}-{digest}"


def _chroma_state_path(folder: Path, index: str) -> Path:
    return folder / f"ragpipe-{index}.json"


def _chroma_state(folder: Path, index: str, model: str, dimension: int) -> str:
    """The generation of ``index`` in this folder, recorded on first use."""
    path = _chroma_state_path(folder, index)
    if not path.exists():
        state = {"generation": uuid.uuid4().hex, "embedding_model": model, "dimension": dimension}
        folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state), encoding="utf-8")
        temporary.replace(path)
    return _read_chroma_state(folder, index, model, dimension)


def _read_chroma_state(folder: Path, index: str, model: str, dimension: int | None) -> str:
    """The recorded generation. ``dimension`` None: no model is loaded to compare it with."""
    path = _chroma_state_path(folder, index)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        generation = state["generation"]
        stored_model, stored_dimension = state["embedding_model"], state["dimension"]
    except (ValueError, KeyError, TypeError) as exc:
        raise IndexingError(f"{path} is damaged; delete the {folder} folder and index again, "
                            f"or {_NEW_INDEX}") from exc
    size = stored_dimension if dimension is None else dimension
    if stored_model != model or stored_dimension != size:
        wanted = model if dimension is None else f"{model} of size {dimension}"
        raise IndexingError(f"index {index!r} in {folder} holds {stored_model} vectors of size "
                            f"{stored_dimension}, but the config gives {wanted}; {_NEW_INDEX}")
    return generation


def _check_collection(collection: Any, ours: dict, folder: Path) -> None:
    space = (collection.configuration_json.get("hnsw") or {}).get("space")
    if collection.metadata != ours or space != METRIC:
        raise IndexingError(f"collection {collection.name!r} in {folder} was not created by "
                            f"ragpipe for this index; {_NEW_INDEX}")


def _chroma(cfg: Config, embeddings: Embeddings, namespace: str) -> StoreHandle:
    import chromadb
    from chromadb.api.client import SharedSystemClient
    from chromadb.errors import NotFoundError
    from langchain_chroma import Chroma

    index = cfg.vector_store.index
    folder = cfg.output_dir / "chroma"
    if not folder.exists():
        # chromadb caches open databases by path; a deleted folder must not be served from there.
        SharedSystemClient.clear_system_cache()
    generation = _chroma_state(folder, index, cfg.embedding.model, _dimension(embeddings))
    client = chromadb.PersistentClient(path=str(folder), settings=_chroma_settings())
    name = _collection_name(index, namespace)
    ours = {"ragpipe_index": index, "ragpipe_generation": generation}
    try:
        collection = client.get_collection(name, embedding_function=None)
    except NotFoundError:
        collection = client.create_collection(name, metadata=ours, embedding_function=None,
                                              configuration={"hnsw": {"space": METRIC}})
    _check_collection(collection, ours, folder)
    store = Chroma(client=client, collection_name=name, embedding_function=embeddings,
                   create_collection_if_not_exists=False)
    return StoreHandle(store, _record_namespace("chroma", index, generation, namespace))


VECTOR_STORES: dict[str, Callable[[Config, Embeddings, str], StoreHandle]] = {
    "pinecone": _pinecone,
    "chroma": _chroma,
}


def _pinecone_records(cfg: Config, namespace: str) -> str | None:
    key = _api_key()
    from pinecone import Pinecone

    generation = read_pinecone_generation(Pinecone(api_key=key), cfg.vector_store,
                                          cfg.embedding.model)
    if generation is None:
        return None
    return _record_namespace("pinecone", cfg.vector_store.index, generation, namespace)


def _chroma_records(cfg: Config, namespace: str) -> str | None:
    index, folder = cfg.vector_store.index, cfg.output_dir / "chroma"
    if not _chroma_state_path(folder, index).exists():
        return None
    generation = _read_chroma_state(folder, index, cfg.embedding.model, None)
    return _record_namespace("chroma", index, generation, namespace)


# The record namespace of an index that already exists, found without creating or embedding
# anything; None when there is no index yet.
RECORD_NAMESPACES: dict[str, Callable[[Config, str], str | None]] = {
    "pinecone": _pinecone_records,
    "chroma": _chroma_records,
}


# Searching. Everything below only reads: nothing is created on disk or in the account.


def _not_indexed(what: str) -> IndexingError:
    return IndexingError(f"{what}; run `ragpipe index` first")


def _read_pinecone(cfg: Config, namespace: str) -> VectorStore:
    key = _api_key()
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone

    name, model = cfg.vector_store.index, cfg.embedding.model
    pc = Pinecone(api_key=key)
    if read_pinecone_generation(pc, cfg.vector_store, model) is None:
        raise _not_indexed(f"there is no index {name!r}")
    description = pc.describe_index(name)
    _wait_until_ready(pc, name, description)
    index = pc.Index(name)
    if namespace not in (index.describe_index_stats().namespaces or {}):
        raise _not_indexed(f"index {name!r} has nothing in namespace {namespace!r}")
    embeddings = build_embedder(cfg.embedding)
    _validate(description, name, model, _dimension(embeddings))
    return PineconeVectorStore(index=index, embedding=embeddings, namespace=namespace)


def _read_chroma(cfg: Config, namespace: str) -> VectorStore:
    index, model = cfg.vector_store.index, cfg.embedding.model
    folder = cfg.output_dir / "chroma"
    missing = _not_indexed(f"there is no index {index!r} with namespace {namespace!r} in {folder}")
    # chromadb creates its database when a client is opened on a folder without one.
    if not (_chroma_state_path(folder, index).exists() and (folder / "chroma.sqlite3").exists()):
        raise missing
    generation = _read_chroma_state(folder, index, model, None)

    import chromadb
    from chromadb.errors import NotFoundError
    from langchain_chroma import Chroma

    client = chromadb.PersistentClient(path=str(folder), settings=_chroma_settings())
    name = _collection_name(index, namespace)
    try:
        collection = client.get_collection(name, embedding_function=None)
    except NotFoundError:
        raise missing from None
    _check_collection(collection, {"ragpipe_index": index, "ragpipe_generation": generation},
                      folder)
    embeddings = build_embedder(cfg.embedding)
    _read_chroma_state(folder, index, model, _dimension(embeddings))
    return Chroma(client=client, collection_name=name, embedding_function=embeddings,
                  create_collection_if_not_exists=False)


STORE_READERS: dict[str, Callable[[Config, str], VectorStore]] = {
    "pinecone": _read_pinecone,
    "chroma": _read_chroma,
}


def open_store(cfg: Config) -> VectorStore:
    """The existing index, for searching. Raises ``ValueError`` if it is not there."""
    if cfg.vector_store is None:
        raise ValueError("search needs the embedding and vector_store blocks in the config")
    check_index_ready(cfg)
    namespace = (cfg.chunking.strategy if cfg.vector_store.namespace_from_strategy
                 else cfg.vector_store.namespace)
    return STORE_READERS[cfg.vector_store.provider](cfg, namespace)


def search_with_similarity(store: VectorStore, question: str, k: int,
                           wanted: dict[str, str]) -> list[tuple[Any, float]]:
    """The ``k`` closest chunks whose metadata matches ``wanted``. Higher scores are better."""
    chroma = any(cls.__module__.startswith("langchain_chroma") for cls in type(store).__mro__)
    options = {}
    if wanted:
        options["filter"] = dict(wanted)
        if chroma and len(wanted) > 1:  # Chroma takes one condition unless they are joined
            options["filter"] = {"$and": [{key: value} for key, value in wanted.items()]}
    found = store.similarity_search_with_score(question, k=k, **options)
    if chroma:  # it returns the cosine distance; Pinecone returns the similarity
        return [(doc, 1.0 - distance) for doc, distance in found]
    return found
