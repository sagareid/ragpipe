# ragpipe

RAG pipeline built with LangChain and LangGraph. Phase 1 (load, crawl, chunk, A2A agent) is built.
The plan for the rest is `docs/superpowers/plans/2026-12-24-indexing-and-evaluation.md`; its spec is
`docs/superpowers/specs/2026-12-13-rag-pipeline-design.md`.

## Setup and tests

    python3 -m venv .venv                       # Python 3.12 or newer
    .venv/bin/pip install -e '.[dev,tokens]'    # tasks add more extras
    .venv/bin/pytest -q                         # offline suite, must pass before every commit

## Rules

- Follow the plan in its build order: Tasks 0-5, 8-13, 6, 7, 14. Read its Global Constraints and Review Focus first.
- Work test-first and commit after each task, using the commit message the plan gives.
- Commit messages and PR descriptions never mention Claude: no co-author line, no "Generated with" line.
- Stage files by name, never with `git add -A`. Never commit to `master`; use a branch and a PR.
- Never open, print or commit `.env` or any key.
- If the superpowers skills the plan names are not installed, follow the plan's steps directly.

## Cloud sessions

- `corpus/`, `data/` and `.env` are gitignored, so they are missing in a cloud clone. There is no GPU to rely on.
- Skip steps that need keys, model downloads, the corpus or a GPU. Never invent their results or numbers.
- List every skipped step, with its exact command, in the PR description under "Run locally".
- Leave skipped steps unticked in the plan.
