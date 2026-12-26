# Build plan: titles in small chunks, version 1

**Goal:** `chunking.title_in_chunks: true` puts the clean document title at the start of each searched chunk, and search stops if the index does not match the setting.
**Brief:** `docs/superpowers/specs/2026-12-26-titles-in-chunks-design.md`
**Rules:** branch `feat/titles-in-chunks`; full offline suite passes before each commit; files staged by name; no LLM, no new packages, parents unchanged.

## Task 1: Clean titles
- [x] Add `clean_title(title: str) -> str` in the new file `src/ragpipe/indexing/titles.py`.
- [x] Tests (`tests/test_titles.py`): the three examples in the brief; `TCP/IP` and `100% organic` stay whole; URL with a trailing `/`; empty; only symbols gives `""`; over 200 characters cuts at a word end.
- [x] Commit: `feat: clean document titles for search`

## Task 2: Setting and indexing
- [ ] `config.py`: add `ChunkingConfig.title_in_chunks: bool = False`. Refuse it with `recursive`; the error names `--set chunking.title_in_chunks=false` as the way out.
- [ ] `indexing/prepare.py`: `prepare_chunks(chunks, parents, title_in_chunks=False)` writes title, blank line, chunk text, and sets `title_in_chunks: true`. With no readable title it adds no text and sets `title_missing: true` as well.
- [ ] `indexing/pipeline.py` and `KeywordIndex.from_dir` in `query/keyword.py` pass the setting on, so dense and keyword search use the same text.
- [ ] Tests: setting off gives output identical to today; parent text and positions do not change; `chunks.jsonl` is not modified; the size limit counts the title; keyword search finds a word that is only in the title; turning it on replaces every old vector; two documents with the same clean title both stay searchable.
- [ ] Commit: `feat: index small chunks with their document title`

## Task 3: Stop on an old index
- [ ] `query/retrieve.py`: `Searcher.search` checks the chunks the vector store returns, before keyword results are merged. A mismatch raises `IndexingError` with the brief's message. All searches use this method: `search`, `ask`, `eval` and the demo page.
- [ ] Tests: old index; partly updated index; setting off with a titled index; matching index; no results is not an error; `ask` does not call Gemini; the demo page shows the message.
- [ ] Commit: `feat: stop search when the index and title setting differ`

## Task 4: README
- [ ] README: the setting, when to reindex, and the `recursive` limit. Commit: `docs: explain titles in chunks`
- [ ] Stop here. The owner reviews the branch first.

## Task 5: Prove it (the owner runs this; it needs a key and a GPU)
- [ ] Create `data/legalbench_titles_v1` with copies of the documents, chunks and parents files, without the index records.
- [ ] `T="--set chunking.title_in_chunks=true --set output_dir=./data/legalbench_titles_v1 --set vector_store.namespace_from_strategy=false --set vector_store.namespace=titles_v1"`
- [ ] `.venv/bin/ragpipe index -c configs/legalbench.yaml --set embedding.batch_size=8 $T`
- [ ] `.venv/bin/ragpipe eval retrieval -c configs/legalbench.yaml --search dense --no-rerank $T`
- [ ] Pass: recall at least 90%. Below 93%, find the cause before merging.

## Task 6: Turn it on
- [ ] After a pass, set `title_in_chunks: true` in `configs/legalbench.yaml` and `configs/wikipedia.yaml`, and add the scores to the README. Commit: `feat: turn on titles in the project configs`
- [ ] After the merge, run `ragpipe index` for both configs, because they share a namespace. Until both finish, search may stop with the reindex message. To undo: set it to `false` and reindex both.

## Most likely to surprise a user
- `--strategy recursive` with these two configs is refused until titles are set to off (tested in Task 2).
- An interrupted reindex leaves old and new chunks together. Search stops if it finds an old one, and running the index again finishes the job (tested in Task 3).
- The check sees only the chunks that a search returns, so it can miss an old chunk that was not returned.
- Two documents can get the same clean title. Both stay searchable (tested in Task 2).
