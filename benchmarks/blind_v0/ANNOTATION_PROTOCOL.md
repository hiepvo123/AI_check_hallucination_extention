# Blind evaluation v0: annotation protocol

Status: **provisional**. The claims and labels in `blind_v0.jsonl` were drafted from the
statute and textbook text directly (field `provenance`), not from the perturbation
templates of VN-HalluBench-150. They have not yet been checked by a second person.

## Before reporting any number as "blind"
1. A second annotator, who has not seen the system outputs or the gold labels, labels every
   claim as `CONFIRMED_TRUE`, `CONFIRMED_FALSE` or `INSUFFICIENT_EVIDENCE` using only the
   cited provision (`provenance`). Put the labels in `annotator2.csv` (`id,label`).
2. Compute Cohen's kappa: `python scripts/blind_kappa.py`. Report kappa and resolve
   disagreements by discussion, recording each change.
3. Do not edit rules, thresholds or code after `python scripts/run_blind_eval.py --freeze`.
   The runner refuses to run if any frozen file or the dataset changed.
4. Run once: `python scripts/run_blind_eval.py`. Report the result even if it is worse than
   the development benchmark.

## Known limits of v0
- 39 claims (20 law, 19 mathematics); intervals are wide.
- News is not included, because a fair news test needs dated live retrieval.
- Evidence is the supplied provision (same protocol as Suites A and C), so this tests
  verification, not retrieval.
- The claims were drafted by the same project (with an AI assistant), so independence from
  the system design is partial. A second author for claims would be stronger.
