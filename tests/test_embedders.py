import gc
import math
import subprocess
import sys
import weakref

import pytest
from langchain_core.embeddings import Embeddings

from ragpipe.config import EmbeddingConfig
from ragpipe.embedding import embedders
from ragpipe.embedding.embedders import CpuFallbackEmbeddings, build_embedder, resolve_device

QWEN = "Qwen/Qwen3-Embedding-0.6B"


@pytest.fixture
def torch():
    """torch comes with the ``index`` extra; tests that need it are skipped without it."""
    return pytest.importorskip("torch")


class FakeModel(Embeddings):
    """Returns [1.0] per text on CPU and [2.0] on CUDA; raises ``error()`` if set."""

    def __init__(self, device, error=None):
        self.device, self.error, self.batches = device, error, []

    def _embed(self, texts):
        self.batches.append(list(texts))
        if self.error is not None:
            # a new exception each time, as torch does; a kept one would hold this model alive
            raise self.error()
        return [[1.0 if self.device == "cpu" else 2.0] for _ in texts]

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


def out_of_memory():
    import torch

    return torch.cuda.OutOfMemoryError("CUDA out of memory")


def builder(gpu_error):
    built = []

    def build(device):
        model = FakeModel(device, gpu_error if device == "cuda" else None)
        built.append(weakref.ref(model))
        if device == "cpu":
            build.cpu = model
        return model

    return build, built


@pytest.mark.parametrize("method,arg,expected,batch", [
    ("embed_documents", ["a", "b", "c"], [[1.0]] * 3, ["a", "b", "c"]),
    ("embed_query", "q", [1.0], ["q"]),
])
def test_oom_moves_to_cpu(torch, method, arg, expected, batch):
    build, built = builder(out_of_memory)
    embedder = CpuFallbackEmbeddings(build, "cuda")
    assert embedder.device == "cuda"
    assert getattr(embedder, method)(arg) == expected
    assert embedder.device == "cpu"
    assert build.cpu.batches == [batch]
    gc.collect()
    assert built[0]() is None, "the GPU model is still referenced"
    getattr(embedder, method)(arg)
    assert len(built) == 2 and build.cpu.batches == [batch, batch]


def test_oom_while_loading_moves_to_cpu(torch):
    def build(device):
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return FakeModel(device)

    embedder = CpuFallbackEmbeddings(build, "cuda")
    assert embedder.device == "cpu" and embedder.embed_query("q") == [1.0]


@pytest.mark.parametrize("device,error", [
    ("cuda", RuntimeError("CUDA driver broke")),
    ("cuda", ValueError("bad input")),
    ("cpu", out_of_memory),  # built in the test, because it needs torch
])
def test_other_errors_propagate(request, device, error):
    if error is out_of_memory:
        request.getfixturevalue("torch")
        error = out_of_memory()
    built = []

    def build(name):
        built.append(name)
        return FakeModel(name, lambda: error)

    embedder = CpuFallbackEmbeddings(build, device)
    with pytest.raises(type(error)) as caught:
        embedder.embed_documents(["a"])
    assert caught.value is error
    with pytest.raises(type(error)):
        embedder.embed_query("a")
    assert built == [device] and embedder.device == device


def test_auto_without_cuda_is_cpu(torch, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cpu") == "cpu"


def test_auto_with_cuda_is_cuda(torch, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda") == "cuda"


def test_cuda_requested_but_missing(torch, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="cuda"):
        resolve_device("cuda")


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), ("cuda", "float16")])
def test_model_arguments(torch, monkeypatch, device, dtype):
    langchain_huggingface = pytest.importorskip("langchain_huggingface")

    seen = {}

    class Client:
        prompts = {"query": "Instruct: ", "document": ""}
        max_seq_length = 32768

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.__dict__.update(kwargs)
            self._client = seen["client"] = Client()

    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", Recorder)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cfg = EmbeddingConfig(provider="huggingface", model="m", device=device,
                          batch_size=3, max_seq_length=77)
    assert build_embedder(cfg).device == device
    assert seen["model_name"] == "m"
    assert seen["model_kwargs"] == {"device": device, "model_kwargs": {"dtype": getattr(torch, dtype)}}
    assert seen["encode_kwargs"] == {"normalize_embeddings": True, "batch_size": 3, "prompt": ""}
    assert seen["query_encode_kwargs"] == {
        "normalize_embeddings": True, "batch_size": 3, "prompt_name": "query"}
    assert seen["client"].max_seq_length == 77
    assert set(embedders.EMBEDDERS) == {"huggingface"}


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    """A real, untrained sentence-transformers model built on disk, with a query prompt."""
    pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("langchain_huggingface")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules as st_models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "find", "alpha", "beta"]
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(words))
    bert = tmp_path / "bert"
    BertModel(BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=16)).save_pretrained(bert)
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(bert)
    transformer = st_models.Transformer(str(bert))
    model = SentenceTransformer(
        modules=[transformer, st_models.Pooling(16)], device="cpu",
        prompts={"query": "find ", "document": ""}, default_prompt_name="query")
    path = tmp_path / "tiny"
    model.save(str(path))
    return str(path)


def test_real_library_wiring(torch, tiny_model):
    cfg = EmbeddingConfig(provider="huggingface", model=tiny_model, device="cpu", max_seq_length=6)
    embedder = build_embedder(cfg)
    client = embedder._model._client
    assert client.max_seq_length == 6
    assert {p.dtype for p in client.parameters()} == {torch.float32}
    assert client.tokenize(["alpha " * 50])["input_ids"].shape[1] == 6

    query = embedder.embed_query("alpha")
    document = embedder.embed_documents(["alpha"])[0]
    assert math.isclose(sum(x * x for x in query), 1.0, rel_tol=1e-5)
    assert math.isclose(sum(x * x for x in document), 1.0, rel_tol=1e-5)
    # "find " is the query prompt; it is also the model's default, which documents must not get
    assert document == pytest.approx(client.encode(["alpha"], prompt="", normalize_embeddings=True)[0].tolist())
    assert query == pytest.approx(embedder.embed_documents(["find alpha"])[0])
    assert query != pytest.approx(document)


def test_imports_stay_light():
    script = (
        "import sys\n"
        "import ragpipe, ragpipe.cli, ragpipe.embedding, ragpipe.embedding.embedders\n"
        "import ragpipe.indexing.prepare\n"
        "from ragpipe.embedding.embedders import resolve_device\n"
        "assert resolve_device('cpu') == 'cpu'\n"
        "bad = [n for n in sys.modules\n"
        "       if n.split('.')[0] in ('torch', 'sentence_transformers', 'langchain_huggingface')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.network
def test_real_model():
    pytest.importorskip("torch")
    pytest.importorskip("langchain_huggingface")
    embedder = build_embedder(EmbeddingConfig(provider="huggingface", model=QWEN))
    for vector in [embedder.embed_query("What is a confidentiality clause?"),
                   *embedder.embed_documents(["The receiving party shall keep it secret."])]:
        assert len(vector) == 1024
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-3)
