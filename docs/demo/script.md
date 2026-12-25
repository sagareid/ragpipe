# Demo video: a 2-minute outline

Start the page first, so that no time goes on loading:

```bash
.venv/bin/ragpipe demo -c configs/legalbench.yaml --update-config configs/wikipedia.yaml \
    --set llm.model=<a-gemini-model-name>
```

Before recording: run `ragpipe demo --save-examples` with the same `-c` and `--set`, have at
least one retrieval report and one answers report, and ask one question so the models are
loaded. Keep `.env`, keys and your email address off the screen, the Langfuse account menu
included. A passage's source is a full local path, which can hold your user name.

| Time | Show | Say |
|---|---|---|
| 0:00 to 0:15 | the README's top | The problem: answers about contracts and privacy policies that can be checked, and an index that stays current without paying to embed everything again. |
| 0:15 to 0:40 | **Update** tab: press "Update now" | One click loads, crawls, chunks and indexes. Only changed chunks are embedded; point at added, skipped and deleted. A large deletion would ask first. |
| 0:40 to 1:10 | **Ask** tab: one question, open a citation | The answer cites numbered passages; each opens the exact text and its source. Say what a refusal looks like. |
| 1:10 to 1:30 | **Compare** tab | The same question with dense and hybrid search, with and without reranking. Scores of different setups are not comparable. |
| 1:30 to 1:45 | the Langfuse trace of that question | Search, reranking and the Gemini call in one trace, with tokens and time. |
| 1:45 to 2:00 | **Results** tab | The measured scores, each with how many questions it covers. Say only what the reports show. |

If the update takes longer than the slot, cut to its finished result.
