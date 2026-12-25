import json
import logging
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from ragpipe.config import Config, VectorStoreConfig
from ragpipe.indexing import stores
from ragpipe.indexing.prepare import IndexingError
from ragpipe.indexing.stores import (
    RECORD_NAMESPACES,
    VECTOR_STORES,
    StoreHandle,
    check_index_ready,
    ensure_pinecone_index,
    read_pinecone_generation,
)

MODEL = "Qwen/Qwen3-Embedding-0.6B"
SECRET = "pcsk_fake_secret_value"


def description(dimension=1024, metric="cosine", tags=None, ready=True, state="Ready"):
    return SimpleNamespace(dimension=dimension, metric=metric, tags=tags,
                           status=SimpleNamespace(ready=ready, state=state))


def tags(model="Qwen_Qwen3-Embedding-0.6B", generation="gen-1"):
    return {"embedding_model": model, "generation": generation}


class Conflict(Exception):
    status = 409


class FakePinecone:
    """Records every call. ``not_ready`` is how many describes report the index as starting."""

    def __init__(self, existing=None, not_ready=0, create_error=None, rival=None):
        self.indexes = dict(existing or {})
        self.not_ready, self.create_error, self.rival = not_ready, create_error, rival
        self.calls = []

    def has_index(self, name):
        self.calls.append(("has_index", name))
        return name in self.indexes

    def describe_index(self, name):
        self.calls.append(("describe_index", name))
        found = self.indexes[name]
        if self.not_ready:
            self.not_ready -= 1
            return description(found.dimension, found.metric, found.tags, False, "Initializing")
        return found

    def create_index(self, **kwargs):
        self.calls.append(("create_index", kwargs))
        if self.create_error is not None:
            if self.rival is not None:
                self.indexes[kwargs["name"]] = self.rival
            raise self.create_error
        self.indexes[kwargs["name"]] = description(kwargs["dimension"], kwargs["metric"],
                                                   dict(kwargs["tags"]))

    def names(self):
        return [call[0] for call in self.calls]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(stores, "_sleep", lambda seconds: None)


def store_cfg(**kwargs):
    return VectorStoreConfig(**kwargs)


def config(tmp_path, provider="pinecone", model=MODEL, **vector_store):
    return Config.model_validate({
        "output_dir": str(tmp_path),
        "embedding": {"provider": "huggingface", "model": model},
        "vector_store": {"provider": provider, **vector_store},
    })


# Pinecone index


def test_creates_index():
    pc = FakePinecone()
    generation = ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)
    [created] = [call[1] for call in pc.calls if call[0] == "create_index"]
    assert created["name"] == "ragpipe"
    assert created["spec"] == {"serverless": {"cloud": "aws", "region": "us-east-1"}}
    assert created["metric"] == "cosine"
    assert created["dimension"] == 1024
    assert created["tags"] == tags(generation=generation)
    assert re.fullmatch(r"[0-9a-f]{32}", generation)


def test_each_new_index_gets_a_new_generation():
    assert (ensure_pinecone_index(FakePinecone(), store_cfg(), MODEL, 8)
            != ensure_pinecone_index(FakePinecone(), store_cfg(), MODEL, 8))


def test_existing_index_reused():
    existing = tags(generation="Kept As Is")
    pc = FakePinecone({"ragpipe": description(tags=dict(existing))})
    assert ensure_pinecone_index(pc, store_cfg(), MODEL, 1024) == "Kept As Is"
    assert "create_index" not in pc.names()
    assert pc.indexes["ragpipe"].tags == existing


@pytest.mark.parametrize("model,dimension", [("other/model", 1024), (MODEL, 8)])
def test_other_model_or_dimension_rejected(model, dimension):
    pc = FakePinecone({"ragpipe": description(tags=tags())})
    with pytest.raises(IndexingError, match="use a new vector_store.index"):
        ensure_pinecone_index(pc, store_cfg(), model, dimension)
    assert set(pc.names()) <= {"has_index", "describe_index"}


def test_other_metric_rejected():
    pc = FakePinecone({"ragpipe": description(metric="dotproduct", tags=tags())})
    with pytest.raises(IndexingError, match="dotproduct.*use a new vector_store.index"):
        ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)
    assert set(pc.names()) <= {"has_index", "describe_index"}


@pytest.mark.parametrize("found", [
    None,
    {},
    {"team": "search"},
    {"embedding_model": "Qwen_Qwen3-Embedding-0.6B"},
    {"generation": "gen-1"},
    {"embedding_model": "Qwen_Qwen3-Embedding-0.6B", "generation": ""},
])
def test_untagged_index_rejected(found):
    pc = FakePinecone({"ragpipe": description(tags=found)})
    with pytest.raises(IndexingError, match="not created by ragpipe.*vector_store.index"):
        ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)
    assert set(pc.names()) <= {"has_index", "describe_index"}


@pytest.mark.parametrize("existing", [True, False])
def test_waits_until_ready(existing):
    pc = FakePinecone({"ragpipe": description(tags=tags())} if existing else None, not_ready=3)
    ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)
    assert pc.not_ready == 0 and pc.names()[-1] == "describe_index"
    assert pc.names().count("describe_index") == 4


def test_failed_initialization_raises():
    pc = FakePinecone({"ragpipe": description(tags=tags(), ready=False,
                                             state="InitializationFailed")})
    with pytest.raises(IndexingError, match="failed to initialize"):
        ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)


def test_never_ready_times_out(monkeypatch):
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(stores, "_monotonic", lambda: next(clock))
    pc = FakePinecone({"ragpipe": description(tags=tags(), ready=False, state="Initializing")})
    with pytest.raises(IndexingError, match="not ready"):
        ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)


def test_created_by_another_process():
    pc = FakePinecone(create_error=Conflict(), rival=description(tags=tags(generation="theirs")),
                      not_ready=2)
    assert ensure_pinecone_index(pc, store_cfg(), MODEL, 1024) == "theirs"
    assert pc.names().count("create_index") == 1 and pc.not_ready == 0


def test_rival_index_is_validated():
    pc = FakePinecone(create_error=Conflict(), rival=description(dimension=8, tags=tags()))
    with pytest.raises(IndexingError, match="use a new vector_store.index"):
        ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)


def test_other_create_errors_propagate():
    error = RuntimeError("quota")
    pc = FakePinecone(create_error=error)
    with pytest.raises(RuntimeError) as caught:
        ensure_pinecone_index(pc, store_cfg(), MODEL, 1024)
    assert caught.value is error


@pytest.mark.parametrize("model", [
    "org/name:v2", "C:\\models\\qwen", "modèle", "x" * 300, "org/" + "y" * 200,
])
def test_model_tag_is_allowed_by_pinecone(model):
    pc = FakePinecone()
    ensure_pinecone_index(pc, store_cfg(), model, 8)
    value = pc.indexes["ragpipe"].tags["embedding_model"]
    assert re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", value)
    ensure_pinecone_index(pc, store_cfg(), model, 8)  # the same model still matches


@pytest.mark.parametrize("first,second", [
    ("m:1", "m;1"),
    ("x" * 300 + "a", "x" * 300 + "b"),
])
def test_changed_model_tags_stay_distinct(first, second):
    pc = FakePinecone()
    ensure_pinecone_index(pc, store_cfg(), first, 8)
    with pytest.raises(IndexingError):
        ensure_pinecone_index(pc, store_cfg(), second, 8)


def test_reads_real_pinecone_descriptions():
    pytest.importorskip("pinecone")
    from pinecone.core.openapi.db_control.model.index_model import IndexModel as ApiModel
    from pinecone.core.openapi.db_control.model.index_model_status import IndexModelStatus
    from pinecone.core.openapi.db_control.model.index_tags import IndexTags
    from pinecone.db_control.models import IndexModel

    def real(**extra):
        return IndexModel(ApiModel._from_openapi_data(
            name="ragpipe", metric="cosine", dimension=1024, host="h",
            spec={"serverless": {"cloud": "aws", "region": "us-east-1"}},
            status=IndexModelStatus(ready=True, state="Ready"), **extra))

    pc = FakePinecone({"ragpipe": real(tags=IndexTags(**tags()))})
    assert ensure_pinecone_index(pc, store_cfg(), MODEL, 1024) == "gen-1"
    with pytest.raises(IndexingError, match="not created by ragpipe"):
        ensure_pinecone_index(FakePinecone({"ragpipe": real()}), store_cfg(), MODEL, 1024)


def test_pinecone_store(monkeypatch, tmp_path, caplog):
    pytest.importorskip("langchain_pinecone")
    import pinecone

    real_index = pinecone.Pinecone(api_key=SECRET).Index(host="https://ragpipe-x.pinecone.io")
    pc = FakePinecone()
    pc.Index = lambda name: real_index
    seen = {}

    def client(api_key):
        seen["api_key"] = api_key
        return pc

    monkeypatch.setattr(pinecone, "Pinecone", client)
    monkeypatch.setenv("PINECONE_API_KEY", f" {SECRET}\n")
    caplog.set_level(logging.DEBUG)
    embeddings = DeterministicFakeEmbedding(size=8)
    handle = VECTOR_STORES["pinecone"](config(tmp_path), embeddings, "recursive")

    assert seen["api_key"] == SECRET
    generation = pc.indexes["ragpipe"].tags["generation"]
    assert pc.indexes["ragpipe"].dimension == 8
    assert isinstance(handle, StoreHandle)
    assert handle.record_namespace == f"pinecone/ragpipe/{generation}/recursive"
    assert handle.store.index is real_index
    assert handle.store._namespace == "recursive"
    assert handle.store.embeddings is embeddings
    assert SECRET not in repr(handle) + caplog.text


# Readiness


@pytest.fixture
def installed(monkeypatch):
    """Pretend every package is installed, except the names added to the returned set."""
    missing = set()
    monkeypatch.setattr(stores, "find_spec",
                        lambda name: None if name in missing else object())
    return missing


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key(installed, monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("PINECONE_API_KEY", value)
    message = re.escape("PINECONE_API_KEY is not set (add it to .env)")
    with pytest.raises(ValueError, match=message):
        check_index_ready(config(tmp_path))
    with pytest.raises(ValueError, match=message):
        VECTOR_STORES["pinecone"](config(tmp_path), None, "recursive")


@pytest.mark.parametrize("value", [f"{SECRET}\r\nmore", f"{SECRET}é", f"{SECRET}\tx"])
def test_malformed_key_is_not_echoed(installed, monkeypatch, tmp_path, value):
    monkeypatch.setenv("PINECONE_API_KEY", value)
    with pytest.raises(ValueError) as caught:
        check_index_ready(config(tmp_path))
    assert "PINECONE_API_KEY" in str(caught.value)
    assert SECRET not in str(caught.value) + repr(caught.value)


def test_ready(installed, monkeypatch, tmp_path):
    monkeypatch.setenv("PINECONE_API_KEY", SECRET)
    assert check_index_ready(config(tmp_path)) is None
    monkeypatch.delenv("PINECONE_API_KEY")
    assert check_index_ready(config(tmp_path, "chroma")) is None  # no key needed


@pytest.mark.parametrize("provider,package,extra", [
    ("pinecone", "langchain_pinecone", "index"),
    ("pinecone", "sentence_transformers", "index"),
    ("pinecone", "langchain_classic", "index"),
    ("chroma", "langchain_huggingface", "index"),
    ("chroma", "greenlet", "index"),
    ("chroma", "langchain_chroma", "chroma"),
])
def test_missing_package(installed, monkeypatch, tmp_path, provider, package, extra):
    monkeypatch.setenv("PINECONE_API_KEY", SECRET)
    installed.add(package)
    with pytest.raises(ValueError, match=re.escape(f"pip install -e '.[{extra}]'")) as caught:
        check_index_ready(config(tmp_path, provider))
    assert SECRET not in str(caught.value)


def test_chroma_does_not_need_pinecone(installed, tmp_path):
    installed.update({"pinecone", "langchain_pinecone"})
    assert check_index_ready(config(tmp_path, "chroma")) is None


def test_no_vector_store(tmp_path):
    with pytest.raises(ValueError, match="vector_store"):
        check_index_ready(Config(output_dir=tmp_path))


def test_imports_stay_light(tmp_path):
    script = (
        "import sys\n"
        "import ragpipe, ragpipe.cli, ragpipe.indexing.stores\n"
        "from ragpipe.config import Config\n"
        "cfg = Config.model_validate({'embedding': {'provider': 'huggingface', 'model': 'm'},\n"
        "                             'vector_store': {'provider': 'pinecone'}})\n"
        "try:\n"
        "    ragpipe.indexing.stores.check_index_ready(cfg)\n"
        "except ValueError:\n"
        "    pass\n"
        "bad = [n for n in sys.modules if n.split('.')[0] in\n"
        "       ('pinecone', 'chromadb', 'torch', 'langchain_pinecone', 'langchain_chroma',\n"
        "        'sentence_transformers', 'langchain_huggingface')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, cwd=tmp_path)


# Chroma


@pytest.fixture
def chroma():
    pytest.importorskip("langchain_chroma")
    from chromadb.api.client import SharedSystemClient

    SharedSystemClient.clear_system_cache()
    yield SharedSystemClient.clear_system_cache  # call it to reopen as a new process would
    SharedSystemClient.clear_system_cache()


def open_chroma(tmp_path, namespace="recursive", size=8, **kwargs):
    cfg = config(tmp_path, "chroma", **kwargs)
    return VECTOR_STORES["chroma"](cfg, DeterministicFakeEmbedding(size=size), namespace)


def texts(handle):
    return sorted(handle.store.get()["documents"])


def test_chroma_namespaces_separate(chroma, tmp_path):
    first = open_chroma(tmp_path, "recursive")
    second = open_chroma(tmp_path, "small_to_big")
    first.store.add_documents([Document(page_content="alpha")])
    second.store.add_documents([Document(page_content="beta")])
    assert texts(first) == ["alpha"] and texts(second) == ["beta"]
    assert [d.page_content for d in first.store.similarity_search("beta", k=5)] == ["alpha"]
    assert first.record_namespace != second.record_namespace
    assert (tmp_path / "chroma").is_dir()


def test_chroma_collection_name_and_cosine(chroma, tmp_path):
    collection = open_chroma(tmp_path, "small_to_big").store._collection
    assert collection.name == "ragpipe-small_to_big"
    assert collection.configuration_json["hnsw"]["space"] == "cosine"


@pytest.mark.parametrize("index", ["a", "ab", "-", "--", "-abc", "abc-", "a" * 45])
@pytest.mark.parametrize("namespace", ["recursive", "small_to_big"])
def test_chroma_any_index_name(chroma, tmp_path, index, namespace):
    handle = open_chroma(tmp_path, namespace, index=index)
    handle.store.add_documents([Document(page_content="alpha")])
    assert texts(handle) == ["alpha"]


def test_chroma_awkward_namespaces_stay_separate(chroma, tmp_path):
    namespaces = ["x_", "x.", "x..y", "x y", "x-y", "é", "n" * 100, "n" * 101, "-"]
    handles = [open_chroma(tmp_path, ns) for ns in namespaces]
    assert len({h.store._collection.name for h in handles}) == len(namespaces)


def test_chroma_generation_survives_reopen(chroma, tmp_path):
    first = open_chroma(tmp_path)
    first.store.add_documents([Document(page_content="alpha")])
    assert re.fullmatch(r"chroma/ragpipe/[0-9a-f]{32}/recursive", first.record_namespace)
    chroma()
    again = open_chroma(tmp_path)
    assert again.record_namespace == first.record_namespace
    assert texts(again) == ["alpha"]


@pytest.mark.parametrize("new_process", [True, False])
def test_chroma_new_generation_after_folder_deleted(chroma, tmp_path, new_process):
    first = open_chroma(tmp_path)
    first.store.add_documents([Document(page_content="alpha")])
    shutil.rmtree(tmp_path / "chroma")
    if new_process:
        chroma()
    again = open_chroma(tmp_path)
    assert again.record_namespace != first.record_namespace
    assert texts(again) == []
    again.store.add_documents([Document(page_content="beta")])
    assert texts(again) == ["beta"]


@pytest.mark.parametrize("change", [{"model": "other/model"}, {"size": 16}])
def test_chroma_other_model_or_dimension_rejected(chroma, tmp_path, change):
    open_chroma(tmp_path).store.add_documents([Document(page_content="alpha")])
    for namespace in ("recursive", "small_to_big"):
        with pytest.raises(IndexingError, match="use a new vector_store.index"):
            open_chroma(tmp_path, namespace, **change)
    assert texts(open_chroma(tmp_path)) == ["alpha"]
    open_chroma(tmp_path, index="second", **change)  # the advice works


@pytest.mark.parametrize("metadata,space", [
    (None, "cosine"),
    ({"ragpipe_index": "ragpipe", "ragpipe_generation": "stale"}, "cosine"),
    ("ours", "l2"),
])
def test_chroma_foreign_collection_rejected(chroma, tmp_path, metadata, space):
    import chromadb

    open_chroma(tmp_path, "small_to_big")
    state = json.loads((tmp_path / "chroma" / "ragpipe-ragpipe.json").read_text())
    if metadata == "ours":
        metadata = {"ragpipe_index": "ragpipe", "ragpipe_generation": state["generation"]}
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"),
                                       settings=stores._chroma_settings())
    foreign = client.create_collection("ragpipe-recursive", metadata=metadata,
                                       configuration={"hnsw": {"space": space}},
                                       embedding_function=None)
    with pytest.raises(IndexingError, match="vector_store.index"):
        open_chroma(tmp_path)
    assert client.get_collection("ragpipe-recursive").metadata == metadata
    assert foreign.count() == 0


def test_chroma_unreadable_state_rejected(chroma, tmp_path):
    open_chroma(tmp_path)
    (tmp_path / "chroma" / "ragpipe-ragpipe.json").write_text("{")
    with pytest.raises(IndexingError, match="ragpipe-ragpipe.json"):
        open_chroma(tmp_path)


def test_chroma_telemetry_off(chroma, tmp_path):
    client = open_chroma(tmp_path).store._client
    assert client.get_settings().anonymized_telemetry is False


# Real Pinecone


class PlainFloatEmbedding(DeterministicFakeEmbedding):
    """The fake returns numpy float64, which the Pinecone client rejects; the real embedder
    returns plain floats."""

    def embed_documents(self, texts):
        return [[float(x) for x in vector] for vector in super().embed_documents(texts)]

    def embed_query(self, text):
        return [float(x) for x in super().embed_query(text)]


def roundtrip_embeddings():
    return PlainFloatEmbedding(size=8)


def test_roundtrip_vectors_accepted_by_pinecone_client():
    pytest.importorskip("pinecone")
    from pinecone.db_data.vector_factory import VectorFactory

    embeddings = roundtrip_embeddings()
    for values in (embeddings.embed_documents(["alpha"])[0], embeddings.embed_query("alpha")):
        assert VectorFactory.build(("1", values, {"text": "alpha"})).values == values


@pytest.mark.network
def test_pinecone_roundtrip(tmp_path, monkeypatch):
    """Creates and deletes its own index. Needs PINECONE_API_KEY (environment or .env)."""
    pytest.importorskip("langchain_pinecone")
    from dotenv import load_dotenv
    from pinecone import Pinecone

    load_dotenv(Path(__file__).parents[1] / ".env", override=False)
    key = __import__("os").environ.get("PINECONE_API_KEY", "").strip()
    if not key:
        pytest.skip("PINECONE_API_KEY is not set")
    monkeypatch.setattr(stores, "_sleep", time.sleep)
    pc = Pinecone(api_key=key)
    name = f"ragpipe-test-{uuid.uuid4().hex[:12]}"
    assert not pc.has_index(name), "refusing to touch an index this test did not create"
    cfg = config(tmp_path, model="test/fake-embedding", index=name)
    embeddings = roundtrip_embeddings()
    try:
        handle = VECTOR_STORES["pinecone"](cfg, embeddings, "recursive")
        handle.store.add_documents([Document(page_content="alpha")], ids=["1"])
        found = []
        for _ in range(60):  # upserts become searchable after a short delay
            found = handle.store.similarity_search("alpha", k=1)
            if found:
                break
            time.sleep(2)
        assert [d.page_content for d in found] == ["alpha"]
        again = VECTOR_STORES["pinecone"](cfg, embeddings, "recursive")
        assert again.record_namespace == handle.record_namespace
    finally:
        if pc.has_index(name):
            pc.delete_index(name)


# Read-only lookup, used by the shrink guard


def test_read_generation_without_an_index():
    pc = FakePinecone()
    assert read_pinecone_generation(pc, store_cfg(), MODEL) is None
    assert pc.names() == ["has_index"]


def test_read_generation_only_reads():
    pc = FakePinecone({"ragpipe": description(tags=tags(), ready=False, state="Initializing")})
    assert read_pinecone_generation(pc, store_cfg(), MODEL) == "gen-1"
    assert pc.names() == ["has_index", "describe_index"]


@pytest.mark.parametrize("found,match", [
    (description(tags=None), "not created by ragpipe"),
    (description(tags=tags(model="other")), "use a new vector_store.index"),
    (description(metric="dotproduct", tags=tags()), "dotproduct"),
])
def test_read_generation_checks_tags(found, match):
    with pytest.raises(IndexingError, match=match):
        read_pinecone_generation(FakePinecone({"ragpipe": found}), store_cfg(), MODEL)


def test_chroma_record_namespace_is_read_only(tmp_path):
    cfg = config(tmp_path, provider="chroma")
    assert RECORD_NAMESPACES["chroma"](cfg, "recursive") is None
    assert list(tmp_path.iterdir()) == []

    stores._chroma_state(tmp_path / "chroma", "ragpipe", MODEL, 8)
    found = RECORD_NAMESPACES["chroma"](cfg, "recursive")
    assert re.fullmatch(r"chroma/ragpipe/[0-9a-f]{32}/recursive", found)
    with pytest.raises(IndexingError, match="use a new vector_store.index"):
        RECORD_NAMESPACES["chroma"](config(tmp_path, "chroma", "other/model"), "recursive")


def test_chroma_record_namespace_matches_the_store(tmp_path):
    pytest.importorskip("langchain_chroma")
    cfg = config(tmp_path, provider="chroma")
    handle = VECTOR_STORES["chroma"](cfg, DeterministicFakeEmbedding(size=8), "recursive")
    assert RECORD_NAMESPACES["chroma"](cfg, "recursive") == handle.record_namespace
