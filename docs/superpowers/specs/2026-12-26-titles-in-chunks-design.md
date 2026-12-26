# Titles in small chunks: version 1

Status: approved, 2026-12-26.

## 1. Problem
Many questions name a document ("Consider Kenway's Non-Disclosure Agreement"), but most small chunks do not contain that name, so search picks a similar clause from the wrong document. Search finds the right text for only 64.1% of the 1,171 benchmark questions. In a test with the title at the start of each small chunk, this rose to 95.0%. That test used a folder prepared by hand. This feature makes it part of the product.

## 2. Behaviour
**Setting.** `chunking.title_in_chunks: true | false` in the YAML file.
- The default is `false`, so existing indexes keep working.
- `configs/legalbench.yaml` and `configs/wikipedia.yaml` will set it to `true` later (plan Task 6). Both use the same Pinecone namespace, so both must be reindexed.
- It works with `small_to_big` only. With `recursive`, the config is refused with a clear error, because a recursive chunk is also the passage sent to Gemini.

**Placement.** The text that is embedded and searched becomes: clean title, blank line, chunk text.
- Parents do not change, so Gemini receives no extra tokens.
- The title is added when chunks are prepared for the index (`prepare_chunks`), not in `chunks.jsonl`. Positions and chunk checks stay valid, keyword search gets the title too, and turning the setting on needs `ragpipe index` but not `ragpipe chunk`.

**Cleaning.** Simple code, no LLM, same result every time:
1. Decode web codes such as `%20`.
2. If the title is a URL or contained `%2F`, keep only the part after the last `/`.
3. Change `_` and `-` to spaces. Change `+` to a space only if the original title had no spaces.
4. Join repeated spaces. Cut at a word end after 200 characters (the longest title today has 139).

Examples:
- `DBT%20Mutual%20NDA` becomes `DBT Mutual NDA`
- `12032018_NDA_The%20Munt_EN` becomes `12032018 NDA The Munt EN`
- `helpjuice_production%2Fuploads%2Fupload%2Fimage%2F2329%2Fdirect%2F1526996160411-FullStory+Mutual+Non-Disclosure+Agreement+2018` becomes `1526996160411 FullStory Mutual Non Disclosure Agreement 2018`

The `title` shown to users and sent to Gemini does not change.

## 3. Edge cases
**No readable title.** If no letter or digit is left after cleaning, the chunk text gets no title and its metadata gets `title_missing: true`. The words "no title" never go into the text. A file named `scan_0042.pdf` keeps the title `scan 0042`.

**Old index.** Each chunk indexed with the setting on gets `title_in_chunks: true` in its metadata. Every search checks the chunks it found. If one does not match the setting, search stops before anything is sent to Gemini. This covers `search`, `ask`, `eval` and the demo page, and an index that is only partly updated. It also stops when the setting is off but the index has titles. The message is:

> This index was built without titles, but `chunking.title_in_chunks` is on. Run `ragpipe index` with the same config and options, then search again.

For the opposite case, the message says "with titles" and "is off".

## 4. Out of scope
LLM-made titles, a configure page, 512-token parents, the reranker, and sending fewer than 5 parents.

## 5. Proof
Search evaluation on all 1,171 questions: dense search, no reranker, 5 parents of 1,024 tokens. Without titles / in the title test / to pass:
- Recall: 61.5% / 93.8% / at least 90%
- Hit rate: 64.1% / 95.0% / report
- Precision: 1.5% / 2.2% / report
- Maximum parent tokens per question: about 5,120 / about 5,120 / no increase

If recall is below 93%, find the cause before merging. The benchmark questions name their document, so expect a smaller gain for questions that do not.

Offline tests, written first:
- Cleaning gives the results above, keeps `TCP/IP` and `100% organic` whole, and handles an empty title and one over 200 characters.
- With the setting on, the title is in the searched text for dense and keyword search. Parent text, positions and `chunks.jsonl` do not change.
- With the setting off, the prepared chunks are identical to today's, so nothing is embedded again.
- A chunk with no readable title has the tag and no added text.
- Search stops with the right message for an old index, a partly updated index and the opposite case, and Gemini is not called.
- `title_in_chunks: true` with `recursive` is refused.

## 6. Approaches considered
- Title in each small chunk (chosen): measured at 95.0% hit rate; adds no Gemini tokens.
- Title in the parent only: search does not read parents, so it would not help, and it costs tokens.
- LLM writes or standardizes titles: costs requests, can invent a wrong name, and no current document needs it.

## 7. Delivery
- New branch `feat/titles-in-chunks`, tests first, following CLAUDE.md.
- The builder has no keys or GPU. The owner runs the real indexing and evaluation.
- Evaluate in a separate output folder and namespace first, so the current index stays usable. Reindex the two real configs only after the pass mark is met.
- The owner reviews the code first.
