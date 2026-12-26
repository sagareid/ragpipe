import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from ragpipe.config import Config, load_config, apply_overrides, SmallToBigParams, RecursiveParams


def write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_defaults_from_empty_file(tmp_path):
    cfg = load_config(write(tmp_path, "{}"))
    assert cfg.output_dir == Path("data")
    assert cfg.chunking.strategy == "recursive"
    assert isinstance(cfg.chunking.params, RecursiveParams)
    assert cfg.crawling.user_agent == "ragpipe-crawler/0.1"


def test_small_to_big_params(tmp_path):
    cfg = load_config(write(tmp_path, "chunking: {strategy: small_to_big, params: {child_chunk_size: 200}}"))
    assert isinstance(cfg.chunking.params, SmallToBigParams)
    assert cfg.chunking.params.parent_chunk_size == 1024 and cfg.chunking.params.child_chunk_size == 200


def test_set_override(tmp_path):
    cfg = load_config(write(tmp_path, "{}"), overrides=["chunking.params.chunk_size=300", "crawling.max_depth=0"])
    assert cfg.chunking.params.chunk_size == 300 and cfg.crawling.max_depth == 0


def test_strategy_switch_resets_params(tmp_path):
    p = write(tmp_path, "chunking: {strategy: recursive, params: {chunk_size: 500}}")
    cfg = load_config(p, strategy="small_to_big")
    assert isinstance(cfg.chunking.params, SmallToBigParams)


def test_apply_overrides_creates_nested():
    assert apply_overrides({}, ["a.b=[1, 2]"]) == {"a": {"b": [1, 2]}}


def test_bad_strategy(tmp_path):
    with pytest.raises(ValidationError, match="strategy"):
        load_config(write(tmp_path, "chunking: {strategy: recursiv}"))


def test_child_not_smaller_than_parent(tmp_path):
    with pytest.raises(ValidationError, match="child_chunk_size must be smaller than parent_chunk_size"):
        load_config(write(tmp_path, "chunking: {strategy: small_to_big, params: {parent_chunk_size: 200, child_chunk_size: 200}}"))


def test_overlap_must_be_smaller(tmp_path):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        load_config(write(tmp_path, "chunking: {params: {chunk_size: 100, chunk_overlap: 100}}"))


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ValidationError, match="chunk_szie"):
        load_config(write(tmp_path, "chunking: {params: {chunk_szie: 100}}"))


def test_invalid_regex_rejected(tmp_path):
    with pytest.raises(ValidationError, match="exclude_patterns"):
        load_config(write(tmp_path, "crawling: {exclude_patterns: ['(unclosed']}"))


def test_seed_must_be_absolute_url(tmp_path):
    with pytest.raises(ValidationError, match="seeds"):
        load_config(write(tmp_path, "crawling: {seeds: ['docs.example.com']}"))


def test_tokens_requires_transformers(tmp_path, monkeypatch):
    import ragpipe.config as config_module
    monkeypatch.setattr(config_module, "find_spec", lambda name: None)
    with pytest.raises(ValidationError, match=r"pip install -e '\.\[tokens\]'"):
        load_config(write(tmp_path, "chunking: {length_fn: tokens}"))


INDEX_BLOCKS = "embedding: {provider: huggingface, model: Qwen/Qwen3-Embedding-0.6B}\nvector_store: {}\n"


def test_phase1_config_has_no_index():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "simple.yaml")
    assert cfg.embedding is None and cfg.vector_store is None


def test_embedding_defaults(tmp_path):
    cfg = load_config(write(tmp_path, INDEX_BLOCKS))
    assert cfg.embedding.provider == "huggingface"
    assert cfg.embedding.model == "Qwen/Qwen3-Embedding-0.6B"
    assert cfg.embedding.device == "auto"
    assert cfg.embedding.batch_size == 16
    assert cfg.embedding.max_seq_length == 512
    store = cfg.vector_store
    assert (store.provider, store.index) == ("pinecone", "ragpipe")
    assert store.namespace_from_strategy is True and store.namespace is None
    assert (store.cloud, store.region) == ("aws", "us-east-1")
    assert store.allow_shrink is False


@pytest.mark.parametrize("block", [
    "embedding: {provider: huggingface, model: m}",
    "vector_store: {}",
])
def test_index_blocks_go_together(tmp_path, block):
    with pytest.raises(ValidationError, match="embedding and vector_store must be set together"):
        load_config(write(tmp_path, block))


@pytest.mark.parametrize("name", ["My_Index", "", "a" * 46, "ragpipe\n"])
def test_index_name_rule(tmp_path, name):
    with pytest.raises(ValidationError, match="index"):
        load_config(write(tmp_path, INDEX_BLOCKS), overrides=[f"vector_store.index={json.dumps(name)}"])
    assert load_config(write(tmp_path, INDEX_BLOCKS),
                       overrides=[f"vector_store.index={'a' * 45}"]).vector_store.index == "a" * 45


@pytest.mark.parametrize("namespace", ["", ", namespace: ''"])
def test_fixed_namespace_required(tmp_path, namespace):
    text = INDEX_BLOCKS.replace("vector_store: {}",
                                f"vector_store: {{namespace_from_strategy: false{namespace}}}")
    with pytest.raises(ValidationError, match="namespace is required"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("block,key", [("embedding", "batch_sise"), ("vector_store", "regon")])
def test_unknown_index_key_rejected(tmp_path, block, key):
    with pytest.raises(ValidationError, match=rf"{block}\.{key}"):
        load_config(write(tmp_path, INDEX_BLOCKS), overrides=[f"{block}.{key}=1"])


def test_loading_index_config_imports_no_index_packages(tmp_path):
    script = (
        "import importlib.util, sys\n"
        "heavy = ('torch', 'sentence_transformers', 'pinecone', 'chroma', 'chromadb',\n"
        "         'langchain_huggingface', 'langchain_pinecone', 'langchain_chroma')\n"
        "seen = []\n"
        "real = importlib.util.find_spec\n"
        "importlib.util.find_spec = lambda n, *a: seen.append(n) or real(n, *a)\n"
        "from ragpipe.config import load_config\n"
        "for provider in ('pinecone', 'chroma'):\n"
        "    load_config(sys.argv[1], overrides=[f'vector_store.provider={provider}'])\n"
        "bad = [n for n in [*sys.modules, *seen] if n.split('.')[0] in heavy]\n"
        "assert not bad, bad\n"
    )
    path = write(tmp_path, INDEX_BLOCKS)
    subprocess.run([sys.executable, "-c", script, str(path)], check=True)


@pytest.mark.parametrize("key", ["batch_size", "max_seq_length"])
@pytest.mark.parametrize("value", [0, -1])
def test_embedding_sizes_must_be_positive(tmp_path, key, value):
    with pytest.raises(ValidationError, match=rf"embedding\.{key}"):
        load_config(write(tmp_path, INDEX_BLOCKS), overrides=[f"embedding.{key}={value}"])


def test_retrieval_defaults(tmp_path):
    for text in ("{}", "retrieval: {}"):
        r = load_config(write(tmp_path, text)).retrieval
        assert (r.k, r.max_sources, r.filter) == (20, 5, {})


def test_retrieval_settings(tmp_path):
    p = write(tmp_path, "retrieval: {k: 8, max_sources: 2}")
    r = load_config(p, overrides=["retrieval.filter={source_type: txt}"]).retrieval
    assert (r.k, r.max_sources, r.filter) == (8, 2, {"source_type": "txt"})


@pytest.mark.parametrize("block", ["{k: 0}", "{max_sources: 0}", "{filter: {a: [1]}}", "{top: 3}"])
def test_bad_retrieval(tmp_path, block):
    with pytest.raises(ValidationError, match="retrieval"):
        load_config(write(tmp_path, f"retrieval: {block}"))


def test_evaluation_off_by_default(tmp_path):
    assert load_config(write(tmp_path, "{}")).evaluation is None


def test_evaluation_defaults(tmp_path):
    p = write(tmp_path, "evaluation: {benchmarks: [no/such.json], corpus_root: no/such}")
    e = load_config(p).evaluation  # loading opens neither path
    assert (e.answer_sample, e.seed, e.judge_model) == (50, 7, None)
    assert [str(b) for b in e.benchmarks] == ["no/such.json"]


@pytest.mark.parametrize("block", [
    "{corpus_root: c}", "{benchmarks: [], corpus_root: c}", "{benchmarks: [a.json]}",
    "{benchmarks: [a.json], corpus_root: c, answer_sample: 0}",
    "{benchmarks: [a.json], corpus_root: c, typo: 1}",
])
def test_bad_evaluation(tmp_path, block):
    with pytest.raises(ValidationError, match="evaluation"):
        load_config(write(tmp_path, f"evaluation: {block}"))


def test_retrieval_modes():
    cfg = Config.model_validate({"retrieval": {}})
    assert (cfg.retrieval.mode, cfg.retrieval.rerank) == ("dense", None)
    cfg = Config.model_validate({"retrieval": {"mode": "hybrid", "rerank": {}}})
    assert cfg.retrieval.rerank.model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    for bad in ({"mode": "keyword"}, {"rerank": {"device": "tpu"}},
                {"rerank": {"batch_size": 0}}, {"rerank": {"models": "x"}}):
        with pytest.raises(ValidationError):
            Config.model_validate({"retrieval": bad})


TITLED = "chunking: {strategy: small_to_big, title_in_chunks: true}\n"


def test_title_in_chunks_is_off_by_default(tmp_path):
    assert load_config(write(tmp_path, "")).chunking.title_in_chunks is False


def test_title_in_chunks_with_small_to_big(tmp_path):
    assert load_config(write(tmp_path, TITLED)).chunking.title_in_chunks is True


@pytest.mark.parametrize("text,strategy", [
    ("chunking: {title_in_chunks: true}\n", None),
    (TITLED, "recursive"),  # as --strategy recursive does
])
def test_title_in_chunks_refused_with_recursive(tmp_path, text, strategy):
    with pytest.raises(ValueError, match="--set chunking.title_in_chunks=false"):
        load_config(write(tmp_path, text), strategy=strategy)


def test_recursive_from_a_titled_config_with_titles_off(tmp_path):
    cfg = load_config(write(tmp_path, TITLED), ["chunking.title_in_chunks=false"],
                      strategy="recursive")
    assert (cfg.chunking.strategy, cfg.chunking.title_in_chunks) == ("recursive", False)
