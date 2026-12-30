# Blind evaluation v1: annotation protocol

Status: **provisional**. The 52 claims (24 law, 28 mathematics) in `blind_v1.jsonl` were drafted directly from statutory provisions (Labor Code 2019, Civil Code 2015) and GDPT 2018 Mathematics textbooks (`provenance`) **after** the generic quantity and equation consistency guard (`consistency_guard.py`) was finalized, and evaluated once under a SHA-256 frozen code/dataset manifest (`frozen_manifest.json`).

## Before reporting as dual-annotated blind benchmark
1. Have a second annotator independently label each claim in `annotator2.csv` (`id,label`) using only the cited provision (`provenance`), without viewing system outputs.
2. Compute inter-annotator agreement (`Cohen's kappa`) using `python scripts/blind_kappa.py` (pointing to `blind_v1`) and resolve any disagreements.
3. Do not modify `consistency_guard.py`, verifier modules, or `blind_v1.jsonl` after `python scripts/run_blind_eval.py --set v1 --freeze`.
