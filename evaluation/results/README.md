# Committed reference results

A small set of result files that the code and tests **read**, not just output they wrote:

| File | Read by |
|---|---|
| `comparison.json` | model comparison; the recorded offline numbers for each candidate model |
| `cold_start/selection.json` | which cold-start variant was selected, and on what evidence |
| `m2/baselines/m1-prod-e204089.json` | the retrain gate's baseline: a new model must not regress against it |
| `m2/retrain_gate_2026-10-25.json` | a recorded gate decision, used as a regression fixture |
| `m3/e1.json`, `m3/e2.json` | analysed outcomes of the first two online experiments |
| `m4/safety/audit_before_20261201.json` | the pre-filter safety audit the before/after is measured against |
| `m4/youth_incident/quality_impact.json` | model quality either side of the compliance fix |

Everything else this directory held was coursework evidence and is not part of this copy.
