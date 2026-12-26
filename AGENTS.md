# Agent guide

Shared instructions for any coding agent (Devin, Claude Code, others). Read
`PROGRESS.md` first: it is the handoff document and holds the current state.

## Commands

```bash
python -m ucl_predictor.pipeline      # full rebuild, a few minutes
python -m ucl_predictor.models.train  # walk-forward only; does not score the test season
pytest -q
ruff check .
streamlit run dashboard/app.py
```

Use Python 3.12 with `requirements-lock.txt`. `PYTHONUTF8=1` avoids console
encoding errors with club names on Windows.

## Rules that protect the results

- Do not tune, select or debug models using 2025-26 results. Development uses
  walk-forward folds up to 2024-25. Read `docs/protocol.md` before evaluating.
- New model inputs go in `BASE_FEATURES` or `DOMESTIC_FEATURES` in
  `features/build.py`. Never replace that allowlist with an exclusion list.
- Read a fixture's features before applying any result from the same date.
- Do not edit `reports/metrics/v1_archive/`.
- Numbers in documents must come from `reports/metrics/`. After a rebuild that
  changes them, update README, the technical report and PROGRESS.md.
- The dashboard shows only stored out-of-sample predictions for past matches.
- Add new club spellings to `data/teams.py`; no fuzzy matching.
- Report null and negative results as they are.

## Working here

- Update `PROGRESS.md` with each milestone: done, open, blockers, commands.
- Commit after tests pass. Do not push, publish or buy anything without the
  owner's approval.
- Raw data, processed data and models are not committed; the pipeline rebuilds them.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
