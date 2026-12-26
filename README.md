# ragpipe

A RAG pipeline that keeps a vector index in step with local files and web pages, answers
questions from it with Gemini and cited passages, and measures how good the search and the
answers are.

```mermaid
flowchart LR
    subgraph update["Update (ragpipe run, or the demo page's button)"]
        files[Local files] --> merge[merge and de-duplicate]
        web[Web pages] --> merge
        merge --> chunk[chunk] --> validate[validate] --> approve[approve large deletions]
        approve --> embed[embed changed chunks locally]
    end
    embed --> index[(Pinecone or Chroma)]
    subgraph query["Question (ragpipe ask, or the demo page)"]
        question[Question] --> search[dense or hybrid search] --> rerank[rerank, optional] --> generate[Gemini answer with citations]
    end
    index --> search
    search --> evaluate[ragpipe eval]
    generate --> evaluate
    generate -.-> langfuse[Langfuse traces]
    evaluate --> reports[(reports in output_dir/eval)]
```

LangChain does the work inside each stage; LangGraph runs the stages (files and web in
parallel, then the chosen chunker, then validation) and checkpoints each run so a failed run
can be resumed.

**Results, screenshots and the video** will be added here after the first full run. Every
number will come from a saved report.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,tokens]'   # 'tokens' is needed for length_fn: tokens
```

## Use

Put PDF, DOCX, Markdown, TXT or HTML files in `corpus/`, then:

```bash
.venv/bin/ragpipe run   -c configs/simple.yaml          # ingest + crawl + chunk
.venv/bin/ragpipe ingest -c configs/simple.yaml         # files only
.venv/bin/ragpipe crawl  -c configs/simple.yaml         # web only (set crawling.seeds or sitemaps)
.venv/bin/ragpipe chunk  -c configs/small_to_big.yaml   # re-chunk without re-reading sources
.venv/bin/ragpipe index  -c configs/legalbench.yaml     # sync chunks.jsonl to the index (see Indexing)
.venv/bin/ragpipe search "What data is collected?" -c configs/legalbench.yaml   # see Search
.venv/bin/ragpipe eval retrieval -c configs/legalbench.yaml   # see Retrieval evaluation
.venv/bin/ragpipe ask "What data is collected?" -c configs/legalbench.yaml   # see Answers
.venv/bin/ragpipe eval answers -c configs/legalbench.yaml   # see Answer evaluation
```

Options:

- `--strategy recursive|small_to_big` switches strategy (params reset to that strategy's defaults).
- `--set chunking.params.chunk_size=500` overrides any config value (repeatable).
- `--resume <run_id>` continues a failed or paused `run` from the last finished step. Every
  command prints its `run_id` first. A resumed run uses the config it was started with.

## Outputs (`data/`)

| File | Contents |
|---|---|
| `documents.files.jsonl`, `documents.web.jsonl` | cleaned documents per source |
| `documents.jsonl` | merged, de-duplicated documents |
| `chunks.jsonl` | chunks to embed (children for small_to_big) |
| `parents.jsonl` | small_to_big parents, linked by `parent_id` |
| `checkpoints.sqlite` | LangGraph run checkpoints |
| `record_manager.db` | what this folder has stored in the index |
| `chroma/` | the local index, with `vector_store.provider: chroma` |
| `eval/` | evaluation reports |

Exit codes: `0` ok (problems with single files or pages are printed as warnings), `1` chunk
validation failed, a whole source produced nothing (its previous output is kept), or the
index was not updated, `2` bad config, missing key or package, or nothing to chunk or index
yet, `3` another run is using the same `output_dir`.

## Indexing

With `embedding` and `vector_store` blocks in the config, `ragpipe run` ends by syncing the
chunks to a vector index, and `ragpipe index` does only that step: it reads the existing
`chunks.jsonl` and does not ingest, crawl or chunk. Chunks are embedded on your machine. Only
new or changed chunks are embedded, and vectors whose chunks are gone are deleted.
`configs/legalbench.yaml` and `configs/wikipedia.yaml` have these blocks, so `run` on them
needs the setup below; `ingest` and `chunk` do not.

```bash
.venv/bin/pip install -e '.[index]'    # add ,chroma for a local index without an account
```

```yaml
embedding:
  provider: huggingface
  model: Qwen/Qwen3-Embedding-0.6B
vector_store:
  provider: pinecone     # default; or chroma, stored in output_dir/chroma
  index: ragpipe
```

Put your Pinecone key in `.env` (gitignored) in the folder you run `ragpipe` from, or export it:

```
PINECONE_API_KEY=...
```

**Indexing uses your Pinecone account.** It creates the index if it is missing and writes to
it. So does the Pinecone test (`pytest -m network`), which creates an index named
`ragpipe-test-<random>` and deletes it again. ragpipe never writes to an index it did not
create.

On a small GPU, `--set embedding.batch_size=8` helps. If the GPU runs out of memory anyway,
embedding continues on the CPU.

**Namespaces.** Each chunking strategy has its own namespace, `recursive` or `small_to_big`,
taken from the chunks. Set `namespace_from_strategy: false` and `namespace` to choose one.
Output folders can share a namespace: each deletes only its own vectors.

**Titles in chunks.** Many questions name a document that the matching small chunk does not
name. This setting starts the text of each searched chunk with the document's title:

```yaml
chunking:
  strategy: small_to_big
  title_in_chunks: true   # default: false
```

The title is made readable first (`DBT%20Mutual%20NDA` becomes `DBT Mutual NDA`), and no LLM is
used. It is added to what is embedded and searched, by keyword search too. The passages sent to
Gemini, the titles shown, `chunks.jsonl` and positions do not change. A chunk whose title has no
letter or digit gets no title, and `title_missing: true` in its metadata.

- **Reindex when you change it, either way.** Run `ragpipe index` with the same config and
  options; `ragpipe chunk` is not needed. Every chunk is embedded again. Configs that share a
  namespace, as `configs/legalbench.yaml` and `configs/wikipedia.yaml` do, must all be changed
  and reindexed.
- `search`, `ask`, `eval` and the demo page stop, before anything is sent to Gemini, when a
  chunk they find was not indexed with the current setting: an old or a partly updated index. If
  an indexing run was interrupted, run it again. Only the chunks a search finds are checked, so
  a search can pass while others are still old.
- It works with `small_to_big` only, because a `recursive` chunk is also the passage sent to
  Gemini. With a config that has it on, `--strategy recursive` also needs
  `--set chunking.title_in_chunks=false`.

**Large deletions.** If the index would lose more than half of this folder's chunks, a run in
a terminal pauses and asks; the default is no. A yes counts only for the numbers shown. With
no answer (Ctrl+C or end of input) nothing is deleted and the run stays paused: answer it
with `ragpipe run -c CONFIG --resume <run_id>`, or run the command again. A run without a
terminal never waits: it fails and leaves the index unchanged. For unattended runs where a
large deletion is expected, set `vector_store.allow_shrink: true`. Zero chunks are always
refused.

**Copying or moving an output folder.** `record_manager.db` remembers which folder it belongs
to. A moved folder takes over: its next run stores the vectors again and deletes the old
ones. A copy is refused while the original still has its records, because indexing it would
delete the original's vectors. To index the copy, delete `record_manager.db` in the copy and
run again; that run only adds vectors. With Chroma, delete the copied `chroma` folder too, or
the copy's index keeps the original's entries beside its own.

## Search

`ragpipe search QUESTION -c CONFIG` prints the passages in the index that best match the
question, each with its title, source, score (higher is better) and a short preview. It needs
the same blocks, packages and key as indexing, and takes `--set` and `--strategy` too; the
strategy picks the namespace. It only reads the index: run `ragpipe index` first. (With
Chroma, its own library still updates internal bookkeeping in `output_dir/chroma`.)

```yaml
retrieval:           # optional; these are the defaults
  k: 20              # chunks searched
  max_sources: 5     # passages shown
  filter: {}         # metadata every chunk must match, e.g. {source_type: txt}
  mode: dense        # or hybrid
  rerank: null       # off; {} turns it on with the defaults below
  # rerank:
  #   model: cross-encoder/ms-marco-MiniLM-L6-v2
  #   device: cpu    # or cuda, or auto (CUDA when available)
  #   batch_size: 32
```

With `small_to_big`, the matching children are replaced by their parent, scored by its best
child. The dense search covers the whole namespace, including what other output folders
stored in it. `search` is not traced (`ask` is).

### Hybrid search and reranking

`--search dense|hybrid` and `--rerank` / `--no-rerank` override the config, on `search` and
on `eval retrieval`. Leaving them out keeps the config's value.

- **`dense`** finds chunks with a similar meaning.
- **`hybrid`** also runs a BM25 keyword search, which helps with exact names and terms such as
  "CopAcc", and merges the two rankings with reciprocal rank fusion. A keyword match shares
  at least one word or number with the question. The keyword index is built in memory from
  `chunks.jsonl` (and `parents.jsonl`) in `output_dir`, so unlike dense search it covers only
  that folder's chunks. Those files must hold the chunking strategy being searched, or the
  command stops with exit code 2. Run `ragpipe index` after `ragpipe chunk`, so that both
  searches see the same chunks. It needs `rank-bm25`, from the `index` extra.
- **Reranking** reads the question together with each candidate chunk and reorders them. It
  scores the small matching chunk, before children are replaced by their parent, and
  `max_sources` is applied afterwards. It works with either mode. The model is downloaded on
  first use. Text over the model's length limit is cut off, with one warning. If the GPU runs
  out of memory, reranking continues on the CPU.

With `hybrid`, the dense and keyword searches each return up to `k` chunks, and fusion keeps
the best `k` of them. The reranker therefore sees at most `k` candidates (20 by default) in
both modes.

The first line of `search` output says which score is shown. Only similarities are
similarities; do not compare the other two with them.

| Setup | Score shown |
|---|---|
| dense, no reranking | cosine similarity |
| hybrid, no reranking | reciprocal rank fusion: the sum of `1 / (60 + rank)` over both rankings |
| either, with reranking | the reranker's own score, which can be negative |

## Answers

`ragpipe ask QUESTION -c CONFIG` searches as `search` does, sends the passages to Gemini and
prints an answer with numbered citations. It takes `--set`, `--strategy`,
`--search dense|hybrid` and `--rerank` / `--no-rerank`.

**The question and the retrieved passages are sent to Google**, with each passage's title and
either its web address or, for a local file, its file name without the folders. The command
still prints the full path. Do not use it on documents that may not leave your machine.

1. Install the extra: `.venv/bin/pip install -e '.[index,rag]'`.
2. Create a key in [Google AI Studio](https://aistudio.google.com) and add it to `.env` as
   `GOOGLE_API_KEY=...`. Only this variable is read.
3. Pick a current Flash-class model from the
   [model list](https://ai.google.dev/gemini-api/docs/models) and add an `llm` block to your
   config. There is no default model, and the configs in this repo have no `llm` block.

```yaml
llm:
  model: <a-gemini-model-name>   # required
  temperature: 0.1               # these are the defaults
  max_output_tokens: 4096
  thinking_level: null           # or low, medium or high; null sends no thinking setting
  max_retries: 5                 # after a 429, a 5xx or a network error, waiting 1, 2, 4... s
  daily_request_cap: 300
```

Or add it for one run: `--set llm.model=<a-gemini-model-name>`.

```bash
.venv/bin/ragpipe ask "What data is collected?" -c configs/legalbench.yaml \
    --set llm.model=<a-gemini-model-name>
```

**Citations.** `[n]` in the answer is the n-th passage given to the model, and the list below
the answer shows the cited ones in the order first cited. A number that was not given is
removed from the answer. An answer with no valid citation is followed by a note saying so. A
citation shows which passage the model named, not that the passage supports the claim.

**No answer.** The reply `not in the sources` means the passages do not hold the answer. If the
search finds no passages, nothing is sent. If Gemini fails, blocks the prompt or the answer,
or sends an empty, cut-off or malformed response, the command prints why and exits 1. Some
models count their thinking towards `max_output_tokens`; raise it if answers are cut off, or
set a lower `thinking_level`. Not every model accepts `thinking_level`; leave it out if yours
refuses it.

**Daily cap.** Every request sent counts towards `daily_request_cap`, retries and failed
requests included. The day runs from 00:00 to 00:00 UTC, which is not when Google's own
quotas reset. Requests are listed in `{output_dir}/usage.jsonl` with the time, model and
token counts (`null` when unknown), and nothing else. The cap is per output folder, so
configs with different `output_dir`s count separately, and deleting the file resets it. It
limits requests, not money.

The answer is printed once complete, not streamed, so that the citations can be checked
first. With an `observability` block, the search, reranking and Gemini call appear in one
Langfuse trace. Agents cannot ask questions.

## Retrieval evaluation

`ragpipe eval retrieval -c CONFIG` searches the index with labelled questions and scores the
passages it returns. No LLM is used. It needs what search needs, plus an `evaluation` block
and the LegalBench-RAG data in `corpus/`:

```yaml
evaluation:
  benchmarks:
    - ./corpus/legalbenchrag/data/benchmarks/privacy_qa.json
    - ./corpus/legalbenchrag/data/benchmarks/contractnli.json
  corpus_root: ./corpus/legalbenchrag/data/corpus
  seed: 7            # optional; picks the questions for --limit
```

`configs/legalbench.yaml` has this block, for 1,171 questions. Ingest, chunk and index first
(`ragpipe run -c configs/legalbench.yaml`). The command takes `--set` and `--strategy`, as
`search` does, and `--limit N`, which scores a sample of N questions taken from the
benchmarks in turn. The same N and seed give the same questions, so two chunking strategies
can be compared on them. To evaluate the other strategy, index it first, into its own folder
so that the `small_to_big` chunks stay intact:

```bash
.venv/bin/ragpipe run -c configs/legalbench.yaml --strategy recursive \
    --set chunking.params.chunk_size=400 --set output_dir=./data/legalbench_recursive
```

Evaluate it with the same three options (`--strategy` and both `--set`), so that the report
records the chunking that was really indexed.

Each labelled passage is found again in the cleaned text of `documents.jsonl`, and a file
left out as a duplicate is scored against the copy that was kept. A question with a passage
that cannot be found is skipped, never scored as zero; the command prints how many were
skipped and why.

Scores are between 0 and 1, averaged over questions, overall and for each benchmark:

| Score | Meaning |
|---|---|
| `recall` | share of the labelled characters that are in the retrieved passages |
| `precision` | share of the retrieved characters that are labelled |
| `hit` | share of questions where any retrieved passage overlaps a labelled one |
| `mrr` | 1 divided by the rank of the first passage that overlaps a labelled one, or 0 |

Overlapping passages are merged first, so no character counts twice. `retrieval.k` and
`retrieval.max_sources` change how much is retrieved, and with it recall and precision, so
compare runs that use the same values.

To compare search setups, run the same questions with `--search dense|hybrid` and
`--rerank` / `--no-rerank`. The report records `search_mode`, `reranker` (the model, or null)
and `median_seconds_per_question`, which leaves out model loading and the waits between
network retries.

Reports go to `{output_dir}/eval/retrieval-<timestamp>.json`, with every question's scores,
the skipped questions and the settings used. The chunking settings are the config's, so do
not change them between indexing and evaluating. If the search fails partway (after retries
for network errors), or the index does not match `documents.jsonl`, the command stops and
writes no report. Agents cannot run evaluation.

Measured results will be added here after the first full run.

## Answer evaluation

`ragpipe eval answers -c CONFIG` answers labelled questions as `ask` does, and grades each
answer with code checks and a second Gemini call, the judge. It needs what `ask` and
`eval retrieval` need. It costs Gemini requests and runs only when you start it: indexing and
index updates never evaluate, and agents cannot.

```bash
.venv/bin/pip install -e '.[index,rag,observability]'
MODEL=<a-gemini-model-name>
.venv/bin/ragpipe eval answers -c configs/legalbench.yaml --set llm.model=$MODEL --limit 3
.venv/bin/ragpipe eval answers -c configs/legalbench.yaml --set llm.model=$MODEL \
    --search dense --no-rerank --name dense
.venv/bin/ragpipe eval answers -c configs/legalbench.yaml --set llm.model=$MODEL \
    --search hybrid --rerank --name hybrid-rerank
```

It takes `--set`, `--strategy`, `--search` and `--rerank` / `--no-rerank` as `ask` does, plus:

| Option | Meaning |
|---|---|
| `--limit N` | evaluate N questions instead of `evaluation.answer_sample` (50) |
| `--name RUN` | name the run; without it each run gets a new name. Reusing a name puts both runs into one Langfuse experiment |
| `--min-faithful X` | exit 1 if the average `faithful` is below X (0 to 1) |
| `--min-correct X` | exit 1 if the average `correctness` is below X (0 to 2) |

The questions are a fixed sample, taken from the benchmarks in turn and picked by
`evaluation.seed`, so runs with the same sample size and seed ask the same questions. No
question is asked twice. The sample is not the one `eval retrieval --limit` takes.

| Score | From | Meaning |
|---|---|---|
| `recall`, `precision`, `hit`, `mrr` | code | as in retrieval evaluation, for the passages this answer got |
| `cited` | code | the answer has at least one valid citation |
| `citation_hits_gold` | code | a cited passage overlaps a labelled one |
| `refused` | code | the answer was `not in the sources` |
| `faithful` | judge | every claim is supported by the retrieved passages |
| `correctness` | judge | 0 wrong, 1 partly, 2 fully matches the labelled passages |

A **refusal is not judged**: every question has a labelled answer, so it scores
`correctness` 0. It makes no claims, so `faithful` has no value for it and it is left out of
that average. Every average is shown with the number of questions it covers, and is `null` in
the report when that is none. A threshold with nothing to compare fails.

**Failed questions** (Gemini or the index unreachable, a blocked or cut-off reply, a verdict
that is malformed twice) are listed with the reason, left out of every average, never scored
0, and make the command exit 1. Read an average together with its count.

**Daily cap.** A question takes two requests, the answer and the verdict (a refusal only the
first), and both count towards `llm.daily_request_cap`, retries too. A run is refused before
it starts (exit 2) if two requests per question are more than remain today. If the cap is reached anyway (because of retries), or
three questions in a row get no reply from Gemini or the index, or you press Ctrl+C, the run
stops, saves what was finished and exits 1. Two questions are answered at once, but searched
one at a time.

**The judge** is `evaluation.judge_model`, or `llm.model` when that is not set. `llm`'s other
settings, `thinking_level` included, apply to it too. It gets the question, the answer, the
passages and the labelled text, and nothing about the search setup. Its limits: it is also
Gemini and may be lenient towards Gemini's answers; it can be wrong or be swayed by the text
it grades; it judges correctness only against the labelled passages, which may not be the
only right answer. Compare runs with each other rather than reading a score as absolute.

**Results.** Every run writes `{output_dir}/eval/answers-<timestamp>.json` with each
question's answer, passages, labelled text, scores, verdict with its reason, error and
Langfuse trace id (or `null`), and the run's settings and git commit. It holds document text
and local paths, and no keys.

**In Langfuse.** With an `observability` block and keys, the run is also an experiment:
the questions go into the dataset `ragpipe-legalbench` (the same item ids every time), each
question has one trace with its scores, and the run has the averages. Open the dataset's
experiments, or the address the command prints, and select two runs to compare them. The free
plan shows 30 days; the local report stays. With `capture_content: false`, no dataset is
uploaded and the judge's reasons are not sent. If Langfuse cannot be reached, the run goes on
without it.

## Reviewing the judge

`ragpipe eval review REPORT` shows you answers the judge graded, asks for your own `faithful`
(y/n) and `correctness` (0/1/2) with an optional note, and reports how often the two of you
agree. `REPORT` is an `answers-*.json` file from `eval answers`. It needs a terminal (else
exit 2), no config, and makes no Gemini call.

```bash
.venv/bin/ragpipe eval review data/legalbench/eval/answers-<timestamp>.json -n 10
```

You see the question, the answer, its passages (the cited ones first) and the labelled text.
The judge's verdict, reason and scores are never shown for an item; you see only the overall
agreement, after your reviews are saved. Refused and failed answers have no verdict and are
left out.

**Sample.** `-n` (default 10) is the size of the sample, answers already reviewed included: the
first n of an order fixed by the run's `evaluation.seed`, from each benchmark in turn. After 4
of 10, running again asks the other 6; after all 10, `-n 20` asks 10 more. A review cannot be
changed or counted twice; to start over, delete the reviews file.

**Saved** beside the report, `answers-x.json` in `answers-x.reviews.jsonl`, each one before the
next is shown, so Ctrl+C, Ctrl+D or closing the terminal loses none. A half-written last line
is removed on the next run. Reviews belong to the exact report: if the file holds reviews of a
report with other content, an unknown item or a damaged line, the command exits 2 and leaves
it as it is. Keys from your environment are masked in notes.

**Agreement** is the share of all saved reviews where the judge gave the same value, shown with
`n`. Few reviews are only a rough signal. Below 80%, revise the judge prompt and evaluate again
before trusting its scores.

**Langfuse.** The command takes the `observability` settings from the report, which records
those of its run. If the run was traced, each item with a trace id gets the scores
`human_faithful` and `human_correctness` there when you finish or stop. It needs the
`observability` extra and the keys, from `.env` or the environment. The note goes with them
only if that run had `capture_content: true`; reports made before this setting was recorded
send scores without notes, in the `development` environment. If Langfuse cannot be reached you
get one warning and keep your reviews. Run the command again to send them: every run sends all
saved scores, with fixed ids and times, so none is duplicated.

## Tracing with Langfuse (optional)

Command-line runs, and questions asked on the demo page, can be traced in [Langfuse](https://langfuse.com), one step per graph node.

1. Create a free project at <https://cloud.langfuse.com>.
2. Add its three variables to `.env` (gitignored) in the folder you run `ragpipe` from, or
   export them. Exported variables win over `.env`.

   ```
   LANGFUSE_PUBLIC_KEY=...
   LANGFUSE_SECRET_KEY=...
   LANGFUSE_BASE_URL=...   # the region URL shown with the keys
   ```

3. Install the extra and add the block to your config:

   ```bash
   .venv/bin/pip install -e '.[observability]'
   ```

   ```yaml
   observability:
     environment: development   # default
     capture_content: true      # default
   ```

**What is sent:** each step's inputs and outputs (config, file paths, counts, warnings, and
for model calls the question, retrieved text and answer), the `run_id`, the model, token
counts, timings, scores and error messages. With `capture_content: false`, text in inputs,
outputs, step metadata and error messages is replaced by `[masked]`; use this before
indexing private documents. The values of `LANGFUSE_SECRET_KEY`, `PINECONE_API_KEY` and
`GOOGLE_API_KEY` are removed from traces either way.

Tracing never fails a run: with missing keys or Langfuse unreachable you get one warning.
Agent calls (below) are never traced. Without the block, `langfuse` is not loaded.

## Updating the index

Nothing runs automatically: there is no cron job, scheduler or timer. The index changes only
when you start a run:

```bash
.venv/bin/ragpipe run -c configs/wikipedia.yaml    # ingest, crawl, chunk and index
.venv/bin/ragpipe index -c configs/wikipedia.yaml  # only index the chunks already there
```

If an update would shrink a namespace by more than half, a run in a terminal asks you first
and any other run is refused. To accept it without being asked, give the number of chunks
that should be left:

```bash
.venv/bin/ragpipe index -c configs/wikipedia.yaml --approve-count 39
```

If there are no longer exactly 39 chunks, a large deletion is refused.

`run` and `index` record their last run in `run_status.json` in the output folder (for
example `data/wikipedia/run_status.json`): the `run_id`, start and finish times, exit code,
counts, warnings and errors. A run with no finish time is still going, or was interrupted if
its process is gone. A run that stops before it takes the output folder, for example on a
bad config, a missing key or a busy folder (exit code 3), leaves the file as it was. Other
commands and the agent never write it.

The demo page's Update tab (see Demo page) starts the same run in the background. Its output
goes to `data/logs/run-<UTC time>.log` under the folder you start the page from.

## Demo page

A local page with four tabs: **Ask** (a cited answer; each citation opens the exact passage
and its source), **Compare** (one question under dense, dense+rerank, hybrid and
hybrid+rerank; no Gemini), **Results** (the measured scores) and **Update** (update the index
with one click).

Install and open it:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[tokens,index,rag,observability,demo]'
.venv/bin/ragpipe run -c configs/legalbench.yaml      # once, to build the index
.venv/bin/ragpipe demo -c configs/legalbench.yaml --update-config configs/wikipedia.yaml
```

Then open <http://127.0.0.1:8501>. Keys go in `.env` as for the other commands. Stop the page
with Ctrl+C.

- It serves on `127.0.0.1` only, with Streamlit's usage statistics off. `--port N` picks
  another port.
- `-c` is the config that answers questions. `--set`, `--strategy`, `--search` and
  `--rerank` / `--no-rerank` work as for `ask`.
- `--update-config PATH` (repeatable) names the configs the Update tab can run; without it,
  the `-c` one. An update runs the file as it is: `--set` and `--strategy` do not apply to it.
- Anything missing (a key, a model name, a package, the index, a report) is a message on
  the page with what to do.
- `configs/legalbench.yaml` searches only `txt` sources (`retrieval.filter`), so the
  Wikipedia pages that `configs/wikipedia.yaml` adds do not appear in its answers. Add
  `--set 'retrieval.filter={}'` to search them too.

**Ask** sends one Gemini request each time you press the button (more only if one is retried),
and never otherwise. It counts towards the daily cap and is traced as `ask` is.

Type the model in the **Gemini model** field; Google's
[model list](https://ai.google.dev/gemini-api/docs/models) has the names, with or without
`models/` in front. The field starts with `llm.model` from the config or from
`--set llm.model=<a-gemini-model-name>`, and is empty when there is neither. What you type
answers the next question, is kept for that browser session only, and does not change the
config. Without an `llm` block the other `llm` settings have their defaults, a cap of 300
requests a day included; to change one, set it in an `llm` block or with `--set`, together
with `llm.model`.

**Example answers.** This asks about 5 questions from the evaluation benchmarks for real, one
Gemini request each, and saves them in `docs/demo/saved_answers.json`; the page then shows
them without calling Gemini. The file holds questions, passages (with local files named
without their folders) and answers. It is replaced only if every question was answered.

```bash
.venv/bin/ragpipe demo -c configs/legalbench.yaml --set llm.model=<a-gemini-model-name> \
    --save-examples
```

If your retrieval reports of dense search and of another setup show a question that only the
other one finds, it is the first example. Without an `evaluation` block, give the questions
with `--question` (repeatable).

**Results** reads the `eval/` folder of each config's output folder and of the folders beside
it, so `data/legalbench` also finds `data/legalbench_recursive`. It shows the newest report of
each setup (chunking, search mode, reranker, `k`, filter and models) and marks those that
cover other questions as not comparable.

**Update** runs `ragpipe run` in the background. It goes on if you close the browser or stop
the page, and the page finds it again. If it would delete more than half of the chunks, it
is refused and the page shows both counts; your approval covers that exact count only. The
log is in `data/logs/`.

## Chunking strategies

- `recursive` (simple): `RecursiveCharacterTextSplitter`; `chunk_size`, `chunk_overlap`,
  optional `separators` (a list, or `markdown`).
- `small_to_big` (advanced): documents split into parents, parents split into children;
  search the children, hand the parent to the LLM. `title_in_chunks: true` puts the document's
  title before each searched child (see Indexing).

## Crawler notes

Static HTML only (no JavaScript rendering). Respects robots.txt, stays inside
`allowed_domains` (defaults to the seed/sitemap hosts), waits `delay_s` between requests
to a host, retries 5xx errors. Sitemaps must be plain XML (`.gz` is not supported).

A crawl skips unchanged pages. `crawl_cache.json` in the output folder holds each page's
`ETag`, `Last-Modified` and links. When the site answers `304 Not Modified`, the stored
document is kept as it is and the cached links are still followed. Delete
`crawl_cache.json` to force a full refetch.

What happens to a page's stored document:

- Transport error, 5xx, or a 4xx such as `403` or `429`: kept, its cached links are still
  followed, and the error is reported.
- `404`, `410`, a redirect, or a page that is no longer linked or allowed: dropped.
- No page answered at all, with errors: the run reports `crawl_failed`, and
  `documents.web.jsonl` and the cache are left as they were.
- A sitemap that cannot be read: the URLs it listed last time are visited.

## Tests

```bash
.venv/bin/pytest            # offline suite
.venv/bin/pytest -m network # downloads models; with PINECONE_API_KEY, uses your Pinecone account
```

## Agent (A2A): let other agents call the pipeline

The pipeline is also an agent, `ingestion_agent`. A calling agent fills in the same YAML
config you would put in a file and sends it as the text of its message; the agent runs
the pipeline (no LLM involved) and replies with JSON.

Payload (YAML or JSON; a ```` ```yaml ```` fence is fine):

```yaml
ingestion: {paths: [./corpus/legalbenchrag/data/corpus/privacy_qa]}
chunking: {strategy: small_to_big, length_fn: tokens}
output_dir: ./data/legalbench
stages: [ingest, chunk]   # optional, default: ingest, crawl, chunk
resume: <run_id>          # optional: continue a failed run
```

Reply:

```json
{"status": "ok | failed | error", "run_id": "...", "counts": {"documents": 101, "chunks": 1224, "parents": 278},
 "paths": {"documents": "...", "chunks": "...", "parents": "..."}, "errors": [{"stage": "...", "message": "..."}], "message": "..."}
```

`failed` means the pipeline ran but a source produced nothing or chunk validation failed;
`error` means the request was rejected (bad YAML/config, forbidden path, unknown `resume`).

**Limits for agent callers**, because other agents choose the config:

- `ingestion.paths` must be inside `RAGPIPE_ALLOWED_ROOTS` (default `./corpus`; several roots
  separated by `:`). Symlinks that lead outside a folder are skipped.
- `output_dir` must be a subfolder of `RAGPIPE_DATA_ROOT` (default `./data`), e.g. `./data/my-run`.
  Two calls on the same `output_dir` at once: the second gets `error: ... busy`.
- Agents run `ingest`, `crawl` and `chunk` only. They cannot index, even with `embedding` and
  `vector_store` blocks in the payload, and cannot resume a run that includes indexing.
- Crawling is off for agents until you set `RAGPIPE_ALLOWED_HOSTS` (e.g. `docs.example.com,example.org`);
  seeds, sitemaps and `allowed_domains` must be within those hosts, and `respect_robots` stays on.
- `resume` re-checks the stored run's config against the same limits. A run_id works like a
  password for that run: share it only with the agent that should continue it.

**Call it in-process (Python):**

```python
from langchain_core.messages import HumanMessage
from ragpipe.agent.graph import graph
out = graph.invoke({"messages": [HumanMessage(content=open("configs/legalbench.yaml").read())]})
print(out["messages"][-1].content)
```

**Call it over A2A** (LangGraph Agent Server):

```bash
.venv/bin/langgraph dev --no-browser          # serves http://127.0.0.1:2024
.venv/bin/python examples/call_ingestion_agent.py configs/legalbench.yaml
```

- Endpoint: `POST http://127.0.0.1:2024/a2a/<assistant_uuid>` (JSON-RPC `message/send`). The server
  creates one assistant per graph; A2A needs its UUID, which `call_agent` looks up for you from
  the graph name (`POST /assistants/search` with `{"graph_id": "ingestion_agent"}`).
- Agent card: `GET http://127.0.0.1:2024/.well-known/agent-card.json?assistant_id=<assistant_uuid>`.
- From your own agent: `ragpipe.agent.client.call_agent(build_payload(config_dict))`.
- A2A `contextId` must be a UUID (omit it on the first call).
- To turn A2A off, add `"http": {"disable_a2a": true}` to `langgraph.json`.
