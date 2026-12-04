# Remote branches

State of `origin` on 2026-12-03, for the owner to decide what to keep. Nothing
was deleted. Authors are the git author names of the commits not on `main`.

| branch | tip | merged? | pull request | commits not on `main` | commit authors |
|---|---|---|---|---|---|
| `main` | `ead0921` | default branch | n/a | 0 | see below |
| `fix/phase3-readout-rounding` | `063efe7` | **no** | [#2](https://github.com/skape007-ult/toy-models-superposition/pull/2), open | 1 | Claude (1) |
| `fix/site-check` | `e58f493` | **no** | [#1](https://github.com/skape007-ult/toy-models-superposition/pull/1), open | 1 | skape007-ult (1) |

`main` has 10 commits, with git author names Sahil Paliwal (8), Sahil (1) and
skape007-ult (1).

The branch that adds this file, `docs/readme-sync`, is not in the table.

## Notes for the decision

- **`fix/site-check`** corrects the test count (8) and the plateau feature count
  (38 / 19 / 162) in the README. `docs/readme-sync` makes both corrections too,
  with the one exceptional plateau point stated, so merging both will conflict.
- **`fix/phase3-readout-rounding`** changes `scripts/export_docs.py` and
  regenerates `docs/data.js`. `docs/readme-sync` does not touch either file.
  The problem it addresses is real: on the live site, 7 of the 40 Phase 3 slider
  positions show a last digit that differs from rounding `results/phase3.json`
  directly.
- The "(#1)" in the title of `ead0921` does not refer to today's pull request #1,
  and its source branch `exp/followup` is not on the remote.
