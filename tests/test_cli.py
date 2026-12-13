# tests/test_cli.py
from typer.testing import CliRunner
from ragpipe.cli import app
from ragpipe.io import read_jsonl

runner = CliRunner()

def cfg_file(tmp_path, corpus, strategy="recursive"):
    p = tmp_path / "c.yaml"
    p.write_text(f"ingestion: {{paths: ['{corpus}']}}\nchunking: {{strategy: {strategy}}}\noutput_dir: '{tmp_path / 'data'}'\n")
    return p

def test_run_with_broken_file_exits_zero(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 0, r.output
    assert "chunks:" in r.output and "broken.pdf" in r.output and "run_id:" in r.output

def test_chunk_switch_strategy(tmp_path, corpus):
    c = str(cfg_file(tmp_path, corpus))
    runner.invoke(app, ["ingest", "-c", c])
    r = runner.invoke(app, ["chunk", "-c", c, "--strategy", "small_to_big"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "data" / "parents.jsonl").exists()

def test_set_override(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus)), "--set", "chunking.params.chunk_size=120",
                            "--set", "chunking.params.chunk_overlap=10"])
    assert r.exit_code == 0, r.output
    assert max(len(d.page_content) for d in read_jsonl(tmp_path / "data" / "chunks.jsonl")) <= 120

def test_cli_bad_strategy(tmp_path, corpus):
    r = runner.invoke(app, ["chunk", "-c", str(cfg_file(tmp_path, corpus)), "--strategy", "nope"])
    assert r.exit_code == 2 and "strategy" in r.output

def test_chunk_without_documents(tmp_path, corpus):
    r = runner.invoke(app, ["chunk", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 2 and "ragpipe ingest" in r.output and "Traceback" not in r.output


def test_yaml_syntax_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("chunking: {strategy: [unclosed\n")
    r = runner.invoke(app, ["run", "-c", str(p)])
    assert r.exit_code == 2 and "Traceback" not in r.output


def test_resume_unknown_run_id(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus)), "--resume", "nope"])
    assert r.exit_code == 2 and "no run" in r.output


def test_failed_source_exits_nonzero(tmp_path):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, tmp_path / "unmounted"))])
    assert r.exit_code == 1, r.output
