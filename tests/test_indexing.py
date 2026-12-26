import hashlib
import shutil

import pytest

pytest.importorskip("langchain_classic", reason="needs the index extra")
pytest.importorskip("greenlet", reason="needs the index extra")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

from ragpipe.config import Config  # noqa: E402
from ragpipe.embedding.embedders import EMBEDDERS  # noqa: E402
from ragpipe.indexing import pipeline  # noqa: E402
from ragpipe.indexing.pipeline import IndexResult, Shrink, check_shrink, run_indexing  # noqa: E402
from ragpipe.indexing.prepare import IndexingError  # noqa: E402
from ragpipe.indexing.stores import RECORD_NAMESPACES, VECTOR_STORES, StoreHandle  # noqa: E402
from ragpipe.io import write_jsonl  # noqa: E402


class Crash(Exception):
    pass


class Store(InMemoryVectorStore):
    """Logs writes; can be told to fail on the n-th add or delete call."""

    def __init__(self, embedding, log):
        super().__init__(embedding)
        self.log = log
        self.fail = {}

    def _call(self, kind, size):
        self.log.append((kind, size))
        if kind in self.fail:
            self.fail[kind] -= 1
            if self.fail[kind] < 0:
                raise Crash(kind)

    def add_documents(self, documents, ids=None, **kwargs):
        self._call("add", len(documents))
        return super().add_documents(documents, ids=ids, **kwargs)

    def delete(self, ids=None, **kwargs):
        self._call("delete", len(ids))
        super().delete(ids, **kwargs)

    def texts(self):
        return sorted(item["text"] for item in self.store.values())


class Backend:
    """One fake vector database: an index with a generation, holding one store per namespace."""

    def __init__(self):
        self.generation = None  # no index yet
        self.stores = {}
        self.log = []
        self.models_built = 0
        self.opened = 0
        self._created = 0

    def embedder(self, cfg):
        self.models_built += 1
        return DeterministicFakeEmbedding(size=8)

    def open(self, cfg, embeddings, namespace):
        self.opened += 1
        if self.generation is None:
            self._created += 1
            self.generation = f"gen-{self._created}"
        store = self.stores.setdefault(namespace, Store(embeddings, self.log))
        return StoreHandle(store, f"pinecone/ragpipe/{self.generation}/{namespace}")

    def records(self, cfg, namespace):
        if self.generation is None:
            return None
        return f"pinecone/ragpipe/{self.generation}/{namespace}"

    def recreate(self):
        self.generation, self.stores = None, {}

    def texts(self, namespace="recursive"):
        return self.stores[namespace].texts()


@pytest.fixture
def backend(monkeypatch):
    fake = Backend()
    monkeypatch.setitem(EMBEDDERS, "huggingface", fake.embedder)
    monkeypatch.setitem(VECTOR_STORES, "pinecone", fake.open)
    monkeypatch.setitem(RECORD_NAMESPACES, "pinecone", fake.records)
    return fake


def config(out, **vector_store):
    return Config.model_validate({
        "output_dir": str(out),
        "embedding": {"provider": "huggingface", "model": "test/fake"},
        "vector_store": {"provider": "pinecone", **vector_store},
    })


def chunk(source, text, strategy="recursive", **extra):
    chunk_id = hashlib.sha256(f"{source}|{text}".encode()).hexdigest()[:32]
    return Document(page_content=text, metadata={
        "source": source, "chunk_id": chunk_id, "strategy": strategy, "start_index": 0, **extra})


def numbered(n, source="doc"):
    return [chunk(f"{source}{i}", f"{source} text {i}") for i in range(n)]


def write(out, chunks):
    write_jsonl(out / "chunks.jsonl", chunks)


def sync(out, chunks, approved_count=None, **vector_store):
    write(out, chunks)
    return run_indexing(config(out, **vector_store), out, approved_count)


def files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_first_run_adds_all(tmp_path, backend):
    result = sync(tmp_path, numbered(5))
    assert result == IndexResult(added=5, skipped=0, deleted=0, namespace="recursive")
    assert backend.texts() == sorted(f"doc text {i}" for i in range(5))
    assert (tmp_path / "record_manager.db").exists()


def test_rerun_is_noop(tmp_path, backend):
    sync(tmp_path, numbered(5))
    backend.log.clear()
    assert sync(tmp_path, numbered(5)) == IndexResult(0, 5, 0, "recursive")
    assert backend.log == []


def test_edited_doc_only(tmp_path, backend):
    a, b = [chunk("a", "a one"), chunk("a", "a two")], [chunk("b", "b one")]
    sync(tmp_path, a + b)
    result = sync(tmp_path, [chunk("a", "a one"), chunk("a", "a changed")] + b)
    assert (result.added, result.skipped, result.deleted) == (1, 2, 1)
    assert backend.texts() == ["a changed", "a one", "b one"]


def test_removed_source_deleted(tmp_path, backend):
    sync(tmp_path, numbered(3))
    result = sync(tmp_path, numbered(2))
    assert (result.added, result.skipped, result.deleted) == (0, 2, 1)
    assert backend.texts() == ["doc text 0", "doc text 1"]


def assert_refused(tmp_path, backend, chunks, match="vector_store.allow_shrink",
                   approved_count=None, **vector_store):
    write(tmp_path, chunks)
    before = files(tmp_path), backend.texts(), backend.models_built, backend.opened
    backend.log.clear()
    with pytest.raises(IndexingError, match=match):
        run_indexing(config(tmp_path, **vector_store), tmp_path, approved_count)
    assert (files(tmp_path), backend.texts(), backend.models_built, backend.opened) == before
    assert backend.log == []


def test_shrink_guard(tmp_path, backend):
    sync(tmp_path, numbered(10))
    assert_refused(tmp_path, backend, [])
    assert_refused(tmp_path, backend, numbered(4))
    assert_refused(tmp_path, backend, [], allow_shrink=True)
    assert_refused(tmp_path, backend, [], approved_count=0)
    assert sync(tmp_path, numbered(4), allow_shrink=True).deleted == 6
    assert len(backend.texts()) == 4


def test_exactly_half_is_allowed(tmp_path, backend):
    sync(tmp_path, numbered(10))
    assert sync(tmp_path, numbered(5)).deleted == 5


def test_zero_chunks_refused_on_first_run(tmp_path, backend):
    write(tmp_path, [])
    with pytest.raises(IndexingError, match="vector_store.allow_shrink"):
        run_indexing(config(tmp_path, allow_shrink=True), tmp_path, approved_count=0)
    assert backend.models_built == 0 and backend.opened == 0
    assert list(files(tmp_path)) == ["chunks.jsonl"]


def test_repeated_lines_do_not_hide_a_shrink(tmp_path, backend):
    sync(tmp_path, numbered(10))
    assert_refused(tmp_path, backend, numbered(2) * 5)


def test_approval_covers_one_count(tmp_path, backend):
    sync(tmp_path, numbered(100))
    assert_refused(tmp_path, backend, numbered(39), approved_count=40)
    assert_refused(tmp_path, backend, numbered(41), approved_count=40)
    assert sync(tmp_path, numbered(40), approved_count=40).deleted == 60


def test_check_shrink(tmp_path, backend):
    write(tmp_path, numbered(10))
    before = files(tmp_path)
    assert check_shrink(config(tmp_path), tmp_path) is None  # no index yet
    assert files(tmp_path) == before and backend.generation is None

    run_indexing(config(tmp_path), tmp_path)
    write(tmp_path, numbered(4))
    before = files(tmp_path), backend.models_built, backend.opened
    assert check_shrink(config(tmp_path), tmp_path) == Shrink(10, 4, "recursive")
    assert check_shrink(config(tmp_path, allow_shrink=True), tmp_path) is None
    assert (files(tmp_path), backend.models_built, backend.opened) == before

    write(tmp_path, numbered(5))
    assert check_shrink(config(tmp_path), tmp_path) is None
    write(tmp_path, [])
    assert check_shrink(config(tmp_path, allow_shrink=True), tmp_path) == Shrink(10, 0, "recursive")


def test_check_shrink_index_without_records_creates_nothing(tmp_path, backend):
    backend.generation = "made-elsewhere"
    write(tmp_path, numbered(1))
    assert check_shrink(config(tmp_path), tmp_path) is None
    assert list(files(tmp_path)) == ["chunks.jsonl"]


def test_check_shrink_empty_record_file(tmp_path, backend):
    backend.generation = "gen"
    write(tmp_path, numbered(1))
    (tmp_path / "record_manager.db").touch()
    assert check_shrink(config(tmp_path), tmp_path) is None
    assert (tmp_path / "record_manager.db").read_bytes() == b""


def test_recreated_index_reembeds(tmp_path, backend):
    sync(tmp_path, numbered(5))
    backend.recreate()
    result = sync(tmp_path, numbered(5))
    assert (result.added, result.skipped, result.deleted) == (5, 0, 0)


def test_namespace_from_chunks(tmp_path, backend):
    write(tmp_path, numbered(2))
    cfg = config(tmp_path)
    cfg = Config.model_validate({**cfg.model_dump(mode="json", exclude={"chunking"}),
                                 "chunking": {"strategy": "small_to_big"}})
    assert run_indexing(cfg, tmp_path).namespace == "recursive"
    assert list(backend.stores) == ["recursive"]


def test_fixed_namespace(tmp_path, backend):
    result = sync(tmp_path, numbered(2), namespace_from_strategy=False, namespace="mine")
    assert result.namespace == "mine" and list(backend.stores) == ["mine"]


@pytest.mark.parametrize("fixed", [{}, {"namespace_from_strategy": False, "namespace": "mine"}])
def test_mixed_strategies(tmp_path, backend, fixed):
    write(tmp_path, [chunk("a", "x"), chunk("b", "y", strategy="small_to_big")])
    with pytest.raises(IndexingError, match="more than one chunking strategy"):
        run_indexing(config(tmp_path, **fixed), tmp_path)
    assert backend.models_built == 0 and backend.opened == 0


@pytest.mark.parametrize("key", ["source", "strategy"])
def test_missing_metadata(tmp_path, backend, key):
    bad = chunk("a", "x")
    del bad.metadata[key]
    write(tmp_path, [bad])
    with pytest.raises(IndexingError, match=key):
        run_indexing(config(tmp_path), tmp_path)
    assert backend.models_built == 0


def test_stale_parents_ignored(tmp_path, backend):
    (tmp_path / "parents.jsonl").write_text("left over, not even JSON\n")
    assert sync(tmp_path, numbered(2)).added == 2


def test_parent_text_indexed(tmp_path, backend):
    parent = Document(page_content="the whole parent",
                      metadata={"chunk_id": "p1", "start_index": 7})
    write_jsonl(tmp_path / "parents.jsonl", [parent])
    sync(tmp_path, [chunk("a", "child", strategy="small_to_big", parent_id="p1")])
    [item] = backend.stores["small_to_big"].store.values()
    assert item["metadata"]["parent_text"] == "the whole parent"
    assert item["metadata"]["parent_start_index"] == 7


def test_files_read_once(tmp_path, backend, monkeypatch):
    seen = []
    real = pipeline.read_jsonl
    monkeypatch.setattr(pipeline, "read_jsonl", lambda p: seen.append(p.name) or real(p))
    write_jsonl(tmp_path / "parents.jsonl",
                [Document(page_content="p", metadata={"chunk_id": "p1", "start_index": 0})])
    sync(tmp_path, [chunk("a", "c", strategy="small_to_big", parent_id="p1")])
    assert sorted(seen) == ["chunks.jsonl", "parents.jsonl"]


def test_missing_chunks_file(tmp_path, backend):
    with pytest.raises(FileNotFoundError, match="ragpipe chunk"):
        run_indexing(config(tmp_path), tmp_path)
    with pytest.raises(FileNotFoundError, match="ragpipe chunk"):
        check_shrink(config(tmp_path), tmp_path)
    assert backend.models_built == 0 and files(tmp_path) == {}


@pytest.mark.parametrize("function", [run_indexing, check_shrink])
def test_missing_blocks(tmp_path, function):
    cfg = Config.model_validate({"output_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="embedding and vector_store"):
        function(cfg, tmp_path)


def test_batches_stay_within_pinecone_limits(tmp_path, backend):
    sync(tmp_path, numbered(2100))
    sync(tmp_path, numbered(2100, "new"))
    adds = [n for kind, n in backend.log if kind == "add"]
    deletes = [n for kind, n in backend.log if kind == "delete"]
    # 2 MB per upsert request at up to about 60 KB a record; 1000 ids per delete
    assert max(adds) <= 32 and sum(adds) == 4200
    assert max(deletes) <= 1000 and sum(deletes) == 2100


def test_old_vectors_deleted_after_new_ones_stored(tmp_path, backend):
    sync(tmp_path, numbered(50))
    backend.log.clear()
    sync(tmp_path, numbered(50, "new"))
    kinds = [kind for kind, _ in backend.log]
    assert kinds == sorted(kinds) and set(kinds) == {"add", "delete"}


# new chunk count for an old set of 100: a shrink that is allowed, so a retry must be too
@pytest.mark.parametrize("kind,after,new", [
    ("add", 0, 60), ("add", 2, 60), ("delete", 0, 60), ("add", 1, 100), ("delete", 0, 50),
])
def test_rerun_after_crash(tmp_path, backend, kind, after, new):
    sync(tmp_path, numbered(100))
    old = set(backend.texts())
    target = numbered(new, "new")
    backend.stores["recursive"].fail = {kind: after}
    with pytest.raises(Crash):
        sync(tmp_path, target)
    assert old <= set(backend.texts())  # nothing lost before all new vectors are stored
    backend.stores["recursive"].fail = {}
    assert check_shrink(config(tmp_path), tmp_path) is None
    sync(tmp_path, target)
    assert backend.texts() == sorted(c.page_content for c in target)
    assert sync(tmp_path, target) == IndexResult(0, new, 0, "recursive")


def test_crash_does_not_approve_other_chunks(tmp_path, backend):
    sync(tmp_path, numbered(100))
    backend.stores["recursive"].fail = {"add": 0}
    with pytest.raises(Crash):
        sync(tmp_path, numbered(60, "new"))
    backend.stores["recursive"].fail = {}
    assert_refused(tmp_path, backend, numbered(10))


def test_finished_run_leaves_no_standing_approval(tmp_path, backend):
    sync(tmp_path, numbered(10))
    sync(tmp_path, numbered(4), approved_count=4)
    sync(tmp_path, numbered(10))
    assert_refused(tmp_path, backend, numbered(4))


def test_output_dirs_keep_their_own_vectors(tmp_path, backend):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(), two.mkdir()
    shared = chunk("same", "identical in both")
    sync(one, [shared, chunk("a", "only one")])
    sync(two, [shared, chunk("b", "only two")])
    assert backend.texts() == ["identical in both"] * 2 + ["only one", "only two"]
    assert sync(one, [chunk("a", "only one")]).deleted == 1
    assert backend.texts() == ["identical in both", "only one", "only two"]


def test_chroma_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("langchain_chroma")
    monkeypatch.setitem(EMBEDDERS, "huggingface",
                        lambda cfg: DeterministicFakeEmbedding(size=8))
    cfg = config(tmp_path, provider="chroma")

    def run(chunks):
        write(tmp_path, chunks)
        result = run_indexing(cfg, tmp_path)
        handle = VECTOR_STORES["chroma"](cfg, DeterministicFakeEmbedding(size=8), "recursive")
        counts = (result.added, result.skipped, result.deleted)
        return counts, sorted(handle.store.get()["documents"])

    a, b, c = chunk("a", "alpha"), chunk("b", "beta"), chunk("c", "gamma")
    write(tmp_path, [a, b, c])
    before = files(tmp_path)
    assert check_shrink(cfg, tmp_path) is None
    assert files(tmp_path) == before and not (tmp_path / "chroma").exists()

    assert run([a, b, c]) == ((3, 0, 0), ["alpha", "beta", "gamma"])
    assert run([a, b, c]) == ((0, 3, 0), ["alpha", "beta", "gamma"])
    assert run([a, chunk("b", "beta edited"), c]) == ((1, 2, 1), ["alpha", "beta edited", "gamma"])
    assert run([a, chunk("b", "beta edited")]) == ((0, 2, 1), ["alpha", "beta edited"])

    write(tmp_path, [])
    assert check_shrink(cfg, tmp_path) == Shrink(2, 0, "recursive")
    shutil.rmtree(tmp_path / "chroma")
    write(tmp_path, [a])
    assert check_shrink(cfg, tmp_path) is None
    assert not (tmp_path / "chroma").exists()


# The records remember which output folder owns them


def original_and_copy(tmp_path, backend, n=5):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    sync(a, numbered(n))
    shutil.copytree(a, b)
    return a, b


def vectors(backend, namespace="recursive"):
    return {key: item["text"] for key, item in backend.stores[namespace].store.items()}


def test_copied_folder_is_refused_before_anything(tmp_path, backend):
    a, b = original_and_copy(tmp_path, backend)
    before = files(a), files(b), vectors(backend), backend.models_built, backend.opened
    backend.log.clear()
    for call in (lambda: run_indexing(config(b), b),
                 lambda: run_indexing(config(b), b, approved_count=5),
                 lambda: run_indexing(config(b, allow_shrink=True), b),
                 lambda: check_shrink(config(b), b)):
        with pytest.raises(IndexingError) as error:
            call()
        message = str(error.value)
        assert str(a.resolve()) in message
        assert f"delete {b.resolve() / 'record_manager.db'} and run again" in message
    assert (files(a), files(b), vectors(backend), backend.models_built, backend.opened) == before
    assert backend.log == []


def test_copied_folder_following_the_advice_only_adds(tmp_path, backend):
    a, b = original_and_copy(tmp_path, backend)
    originals = vectors(backend)
    (b / "record_manager.db").unlink()
    assert check_shrink(config(b), b) is None
    assert sync(b, numbered(5)) == IndexResult(5, 0, 0, "recursive")
    assert originals.items() <= vectors(backend).items() and len(vectors(backend)) == 10
    assert sync(a, numbered(5)) == IndexResult(0, 5, 0, "recursive")
    # and the copy now owns only its own vectors
    assert sync(b, numbered(3)).deleted == 2
    assert originals.items() <= vectors(backend).items()


def test_moved_folder_takes_over(tmp_path, backend):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    sync(a, numbered(10))
    old = set(vectors(backend))
    shutil.move(a, b)
    before = files(b), backend.models_built, backend.opened
    assert check_shrink(config(b), b) is None
    write(b, numbered(4))
    before = files(b), backend.models_built, backend.opened
    assert check_shrink(config(b), b) == Shrink(10, 4, "recursive")
    assert (files(b), backend.models_built, backend.opened) == before

    assert sync(b, numbered(10)) == IndexResult(10, 0, 10, "recursive")
    assert not old & set(vectors(backend)) and len(vectors(backend)) == 10
    assert sync(b, numbered(10)) == IndexResult(0, 10, 0, "recursive")
    # the new folder is now the owner, so a copy of it is refused
    shutil.copytree(b, a)
    with pytest.raises(IndexingError, match=str(b.resolve())):
        run_indexing(config(a), a)


def test_folder_moved_and_linked_back_is_not_a_copy(tmp_path, backend):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    sync(a, numbered(3))
    shutil.move(a, b)
    a.symlink_to(b)
    assert sync(b, numbered(3)) == IndexResult(3, 0, 3, "recursive")


def test_records_without_an_owner_keep_working(tmp_path, backend):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    sync(a, numbered(5))
    with pipeline._records(a, pipeline._OWNER) as owners:  # as written before owners existed
        owners.delete_keys(owners.list_keys())
    write(a, numbered(5))
    before = files(a)
    assert check_shrink(config(a), a) is None and files(a) == before
    assert sync(a, numbered(5)) == IndexResult(0, 5, 0, "recursive")
    shutil.copytree(a, b)  # that run recorded the owner
    with pytest.raises(IndexingError, match="record_manager.db"):
        run_indexing(config(b), b)


# Titles in chunks


def titled_config(out, on):
    data = config(out).model_dump(mode="json")
    data["chunking"] = {"strategy": "small_to_big", "title_in_chunks": on}
    return Config.model_validate(data)


def family(*sources, title="Mutual_NDA", text="the clause"):
    """One parent and one child for each source, all with the same words and title."""
    parents, children = [], []
    for source in sources:
        parent = chunk(source, f"parent: {text}", "small_to_big", level="parent", title=title)
        parents.append(parent)
        children.append(chunk(source, text, "small_to_big", level="child", title=title,
                              parent_id=parent.metadata["chunk_id"]))
    return children, parents


def test_turning_titles_on_replaces_every_vector(tmp_path, backend):
    children, parents = family("a", "b", "c")
    write(tmp_path, children)
    write_jsonl(tmp_path / "parents.jsonl", parents)
    before = files(tmp_path)

    run_indexing(titled_config(tmp_path, False), tmp_path)
    assert backend.texts("small_to_big") == ["the clause"] * 3
    result = run_indexing(titled_config(tmp_path, True), tmp_path)
    assert (result.added, result.skipped, result.deleted) == (3, 0, 3)
    assert backend.texts("small_to_big") == ["Mutual NDA\n\nthe clause"] * 3
    assert {name: files(tmp_path)[name] for name in before} == before  # chunk files untouched
    assert run_indexing(titled_config(tmp_path, True), tmp_path).skipped == 3


def test_the_same_title_keeps_both_documents(tmp_path, backend):
    children, parents = family("a", "b")
    write(tmp_path, children)
    write_jsonl(tmp_path / "parents.jsonl", parents)
    assert run_indexing(titled_config(tmp_path, True), tmp_path).added == 2
    stored = backend.stores["small_to_big"].store.values()
    assert sorted(item["metadata"]["source"] for item in stored) == ["a", "b"]
