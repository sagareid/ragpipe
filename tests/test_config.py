import pytest
from pathlib import Path
from pydantic import ValidationError
from ragpipe.config import load_config, apply_overrides, SmallToBigParams, RecursiveParams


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
