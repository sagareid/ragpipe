"""Langfuse tracing. No network: a fake ``langfuse`` package, or the real SDK with its
span exporter and HTTP transport replaced by in-memory recorders."""

import json
import logging
import subprocess
import sys
import types

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from test_graph import index_backend, index_cfg  # noqa: F401  (index_backend is a fixture)
from typer.testing import CliRunner

from ragpipe import observability
from ragpipe.cli import app
from ragpipe.config import Config
from ragpipe.observability import tracing

runner = CliRunner()

FAKE_KEYS = {
    "LANGFUSE_PUBLIC_KEY": "pk-lf-fake-public-0001",
    "LANGFUSE_SECRET_KEY": "sk-lf-fake-secret-0002",
    "PINECONE_API_KEY": "pcsk-fake-pinecone-0003",
    "GOOGLE_API_KEY": "AIza-fake-google-0004",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No real keys, no real .env, and fresh one-warning state for every test."""
    monkeypatch.chdir(tmp_path)
    for name in [*FAKE_KEYS, "LANGFUSE_BASE_URL", "LANGFUSE_HOST"]:
        monkeypatch.delenv(name, raising=False)
    observability.reset_warnings()
    yield
    observability.reset_warnings()


@pytest.fixture
def keys(monkeypatch):
    for name, value in FAKE_KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")


def traced_config(**observability_block):
    return Config.model_validate({"observability": observability_block})


def warnings_of(caplog):
    """Warnings about tracing, not the pipeline's own (the test corpus has a broken PDF)."""
    return [r for r in caplog.records if r.levelno >= logging.WARNING
            and r.name.startswith(("ragpipe.observability", "langfuse", "opentelemetry"))]


def cfg_file(tmp_path, corpus, extra="observability: {}\n"):
    path = tmp_path / "c.yaml"
    path.write_text(f"ingestion: {{paths: ['{corpus}']}}\noutput_dir: '{tmp_path / 'data'}'\n{extra}")
    return path


# --- fake langfuse package -------------------------------------------------

class Recorder(BaseCallbackHandler):
    def __init__(self, **kwargs):
        self.roots, self.chains = [], []

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                       metadata=None, **kwargs):
        self.chains.append(kwargs.get("name"))
        if parent_run_id is None:
            self.roots.append(dict(metadata or {}))


@pytest.fixture
def fake_langfuse(monkeypatch):
    fake = types.SimpleNamespace(clients=[], handlers=[], attributes=[], flush_error=None)

    class Client:
        def __init__(self, **kwargs):
            self.kwargs, self.flushes = kwargs, 0
            fake.clients.append(self)

        def auth_check(self):
            return True

        def flush(self):
            self.flushes += 1
            if fake.flush_error:
                raise fake.flush_error

    class Handler(Recorder):
        def __init__(self, **kwargs):
            super().__init__()
            fake.handlers.append(self)

    class Propagate:
        def __init__(self, **kwargs):
            fake.attributes.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    root = types.ModuleType("langfuse")
    root.Langfuse, root.propagate_attributes = Client, Propagate
    langchain = types.ModuleType("langfuse.langchain")
    langchain.CallbackHandler = Handler
    monkeypatch.setitem(sys.modules, "langfuse", root)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", langchain)
    return fake


# --- the real SDK, recording what would be sent ----------------------------

@pytest.fixture
def real_langfuse(monkeypatch, keys):
    langfuse = pytest.importorskip("langfuse")
    import httpx
    from langfuse._client.resource_manager import LangfuseResourceManager
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    sent = types.SimpleNamespace(spans=InMemorySpanExporter(), requests=[], exporter=True)

    def handle(request):
        sent.requests.append(request.content.decode())
        if request.url.path.endswith("/projects"):
            return httpx.Response(200, json={"data": [{
                "id": "p", "name": "p", "metadata": {},
                "organization": {"id": "o", "name": "o"}}]})
        return httpx.Response(200, json={"id": "s"})

    real = langfuse.Langfuse

    def build(**kwargs):
        if sent.exporter:
            kwargs["span_exporter"] = sent.spans
        return real(**kwargs, tracer_provider=TracerProvider(),
                    httpx_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(langfuse, "Langfuse", build)
    LangfuseResourceManager.reset()
    yield sent
    LangfuseResourceManager.reset()


def payload(sent):
    """Everything recorded for sending: spans (attributes, status, events) and API bodies."""
    return "\n".join([span.to_json() for span in sent.spans.get_finished_spans()] + sent.requests)


QUESTION = "QUESTION-what is the notice period"
PASSAGE = "PASSAGE-either party may terminate"
ANSWER = "ANSWER-thirty days"


class NamedFakeModel(GenericFakeChatModel):
    """Reports its model name the way real chat models do."""

    def _get_ls_params(self, stop=None, **kwargs):
        return {"ls_model_name": "fake-model-1", "ls_model_type": "chat"}


def ask_like_chain(extra=""):
    model = NamedFakeModel(messages=iter([AIMessage(
        content=ANSWER + extra,
        usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18})]))

    def answer(inputs, config):
        passage = Document(page_content=PASSAGE + extra, metadata={"note": PASSAGE})
        reply = model.invoke([HumanMessage(content=f"{inputs['question']} {passage.page_content}")],
                             config=config)
        return {"answer": reply.content, "passages": [passage], "count": 1}

    return RunnableLambda(answer, name="answer_step")


def run_ask(cfg, extra=""):
    with tracing(cfg, "ask", ["cli"]) as tracer:
        ask_like_chain(extra).invoke(
            {"question": QUESTION + extra},
            config={"callbacks": tracer.callbacks, "metadata": {"run_id": "run-123"}})
        tracer.client.create_score(name="faithfulness", value=0.75,
                                   trace_id=tracer.callbacks[0].last_trace_id)


def generation_of(sent):
    return next(s for s in sent.spans.get_finished_spans()
                if s.attributes.get("langfuse.observation.type") == "generation")


# --- tests -----------------------------------------------------------------

def test_off_without_config(tmp_path, corpus):
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from ragpipe.cli import app\n"
        "r = CliRunner().invoke(app, ['run', '-c', sys.argv[1]])\n"
        "assert r.exit_code == 0, r.output\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'langfuse']\n"
    )
    done = subprocess.run([sys.executable, "-c", code, str(cfg_file(tmp_path, corpus, extra=""))],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr


def test_missing_keys_warn_once(tmp_path, corpus, caplog, fake_langfuse):
    for _ in range(2):
        with tracing(traced_config(), "run", []) as tracer:
            assert tracer.callbacks == [] and tracer.client is None
    assert len(warnings_of(caplog)) == 1
    assert "LANGFUSE_SECRET_KEY" in warnings_of(caplog)[0].getMessage()
    assert not fake_langfuse.clients
    result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert result.exit_code == 0 and "chunks:" in result.output


def test_flush_after_error(keys, fake_langfuse):
    with pytest.raises(RuntimeError, match="boom"):
        with tracing(traced_config(), "run", []):
            raise RuntimeError("boom")
    assert fake_langfuse.clients[0].flushes == 1


def test_flush_failure_does_not_fail_run(tmp_path, corpus, keys, fake_langfuse, caplog):
    fake_langfuse.flush_error = ConnectionError("langfuse is down")
    result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert result.exit_code == 0, result.output
    assert len(warnings_of(caplog)) == 1
    # and it must not hide the run's own error
    with pytest.raises(RuntimeError, match="boom"):
        with tracing(traced_config(), "run", []):
            raise RuntimeError("boom")


def test_capture_content_off(real_langfuse):
    run_ask(traced_config(capture_content=False))
    everything = payload(real_langfuse)
    for text in (QUESTION, PASSAGE, ANSWER):
        assert text not in everything
    assert "[masked]" in everything
    generation = generation_of(real_langfuse)
    assert generation.attributes["langfuse.observation.model.name"] == "fake-model-1"
    usage = json.loads(generation.attributes["langfuse.observation.usage_details"])
    assert usage["input"] == 11 and usage["output"] == 7
    assert generation.end_time > generation.start_time
    assert "faithfulness" in everything and "0.75" in everything


def test_capture_content_off_masks_error_text(real_langfuse):
    def fail(inputs):
        raise ValueError(f"cannot parse {PASSAGE}")

    with pytest.raises(ValueError):
        with tracing(traced_config(capture_content=False), "run", []) as tracer:
            RunnableLambda(fail).invoke(QUESTION, config={"callbacks": tracer.callbacks})
    everything = payload(real_langfuse)
    assert PASSAGE not in everything and QUESTION not in everything
    assert "ValueError" in everything


def test_capture_content_on_by_default(real_langfuse):
    run_ask(traced_config())
    everything = payload(real_langfuse)
    for text in (QUESTION, PASSAGE, ANSWER):
        assert text in everything


@pytest.mark.parametrize("capture", [True, False])
def test_secrets_never_in_trace(real_langfuse, capture):
    secrets = [FAKE_KEYS[n] for n in ("LANGFUSE_SECRET_KEY", "PINECONE_API_KEY", "GOOGLE_API_KEY")]
    cfg = traced_config(capture_content=capture)
    run_ask(cfg, extra=" " + " ".join(secrets))

    def fail(inputs):
        raise ValueError(f"rejected key {secrets[0]}")

    with pytest.raises(ValueError):
        with tracing(cfg, "run", []) as tracer:
            RunnableLambda(fail).invoke(
                " ".join(secrets), config={"callbacks": tracer.callbacks,
                                           "metadata": {"note": secrets[1]}})
    assert real_langfuse.spans.get_finished_spans()
    everything = payload(real_langfuse)
    for secret in secrets:
        assert secret not in everything


def test_pipeline_run_traced(tmp_path, corpus, keys, fake_langfuse):
    result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert result.exit_code == 0, result.output
    run_id = result.output.split("run_id: ")[1].split()[0]
    handler, client = fake_langfuse.handlers[0], fake_langfuse.clients[0]
    assert handler.roots[0]["run_id"] == run_id
    assert {"plan", "ingest_files", "merge_dedupe", "chunk_recursive", "validate"} <= set(handler.chains)
    assert fake_langfuse.attributes[0]["trace_name"] == "ragpipe run"
    assert client.kwargs["environment"] == "development"
    assert client.flushes == 1


def test_real_sdk_trace_has_nodes_and_run_id(tmp_path, corpus, real_langfuse):
    result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert result.exit_code == 0, result.output
    run_id = result.output.split("run_id: ")[1].split()[0]
    spans = real_langfuse.spans.get_finished_spans()
    assert {"plan", "ingest_files", "merge_dedupe", "chunk_recursive", "validate"} <= {s.name for s in spans}
    assert {json.loads(s.attributes["langfuse.trace.metadata.run_id"]) for s in spans} == {run_id}
    assert {s.attributes.get("langfuse.trace.name") for s in spans} == {"ragpipe run"}


def test_unreachable_langfuse_warns_once(tmp_path, corpus, keys, caplog):
    pytest.importorskip("langfuse")
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()
    try:
        result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    finally:
        LangfuseResourceManager.reset()
    assert result.exit_code == 0, result.output
    assert len(warnings_of(caplog)) == 1


def test_outage_during_run_warns_once(tmp_path, corpus, real_langfuse, caplog):
    real_langfuse.exporter = False  # the real OTLP exporter, pointed at a closed port
    result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert result.exit_code == 0, result.output
    assert len(warnings_of(caplog)) == 1


def test_agent_calls_stay_untraced(monkeypatch, tmp_path, keys, fake_langfuse):
    from ragpipe.agent.graph import handle_request

    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path / "corpus"))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "a.txt").write_text("Some text to chunk.")
    reply = handle_request(
        f"ingestion: {{paths: ['{tmp_path / 'corpus'}']}}\noutput_dir: '{tmp_path / 'data' / 'x'}'\n"
        "observability: {}\nstages: [ingest, chunk]\n")
    assert reply["status"] == "ok", reply
    assert not fake_langfuse.clients and not fake_langfuse.handlers


def test_cli_loads_dotenv_without_overriding(tmp_path, corpus, monkeypatch, fake_langfuse):
    (tmp_path / ".env").write_text(
        "LANGFUSE_PUBLIC_KEY=pk-from-file-000\nLANGFUSE_SECRET_KEY=sk-from-file-000\n")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-from-environment")
    # registered so monkeypatch removes what load_dotenv adds
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "x")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    result = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert result.exit_code == 0, result.output
    import os
    assert os.environ["LANGFUSE_PUBLIC_KEY"] == "pk-from-environment"
    assert os.environ["LANGFUSE_SECRET_KEY"] == "sk-from-file-000"
    assert fake_langfuse.clients


def test_approval_pause_is_not_an_error(tmp_path, real_langfuse, index_backend):
    from ragpipe.graph.builder import run_pipeline

    run_pipeline(index_cfg(tmp_path, 10), ["ingest", "chunk", "index"])
    cfg = index_cfg(tmp_path, 3).model_copy(update={"observability": traced_config().observability})
    with tracing(cfg, "ragpipe index", ["cli", "index"]) as tracer:
        out = run_pipeline(cfg, ["ingest", "chunk", "index"], callbacks=tracer.callbacks,
                           approve=lambda pause: True)
    assert out["counts"]["index_deleted"] == 7
    spans = real_langfuse.spans.get_finished_spans()
    assert {"approve_index", "embed_index"} <= {span.name for span in spans}
    assert not [s.name for s in spans if s.attributes.get("langfuse.observation.level") == "ERROR"
                or s.status.status_code.name == "ERROR"]


def test_index_command_traced(tmp_path, keys, fake_langfuse, index_backend, monkeypatch):
    from ragpipe.graph.builder import run_pipeline
    from ragpipe.indexing import stores

    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": []})
    cfg = index_cfg(tmp_path, 3)
    run_pipeline(cfg, ["ingest", "chunk"])
    path = tmp_path / "i.yaml"
    path.write_text(f"output_dir: '{cfg.output_dir}'\nobservability: {{}}\n"
                    "embedding: {provider: huggingface, model: test/fake}\n"
                    "vector_store: {provider: pinecone}\n")
    result = runner.invoke(app, ["index", "-c", str(path)])
    assert result.exit_code == 0, result.output
    [handler] = fake_langfuse.handlers
    assert "embed_index" in handler.chains
    assert handler.roots[0]["run_id"] in result.output
    assert fake_langfuse.clients[0].flushes == 1
