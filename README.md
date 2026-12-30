# Domain-Decomposed Multi-Source Verification (DD-MSV) for LLM Hallucination Detection

> **Bachelor's Thesis — School of Computer Science & Engineering, International University (VNU-HCM)**  
> **Author:** Vo Hoang Hiep (`ITCSIU22261`) | **Advisor:** Dr. Tran Thanh Tung  
> **Architecture:** Privacy-Preserving Client–Edge Verification (Manifest V3 Chrome Extension + Local FastAPI/SQLite + Deterministic Statutory & Temporal Guards + SymPy Computer Algebra + Split Conformal Risk Control).

---

## 1. Overview

Large language models (LLMs) frequently generate fluent Vietnamese answers containing subtle numerical distortions, omitted statutory scope conditions, outdated prices, or sign-inverted mathematical formulas. **DD-MSV** verifies Vietnamese claims locally on consumer CPUs ($\approx 390\text{ MB}$ RAM, zero GPU, zero commercial LLM API dependency) by decomposing compound answers into atomic propositions and routing each proposition to an epistemically specialized verifier:

1. **Multi-Source News & Statutory Law Verifier (`NewsVerifier` / `LawVerifier` — TSCV):**
   - Institutional source-tier priors ($C_1\text{–}C_3$ aligned with JTI CWA 17493 & ISO 24392) updated via Empirical Bayes shrinkage ($k_{\text{sh}} = 10$), customizable through auditable user/community trust profiles.
   - Broder trigram shingle containment ($\ge 0.65$) + canonical newsroom grouping to collapse syndicated reprints.
   - Volatility-aware temporal staleness pruning ($T_{\text{stale}} = 24\text{ h}$), exponential decay, retail rounding tolerance ($\varepsilon_{\text{round}} = 0.15\%$), and gated Contextual Distortion Severity Index (**CDSI**).
   - Subject-aligned statutory fine brackets, *Lex Posterior* supersession checking, and a *QuanTemp*-inspired generic unit-quantity & SymPy equation consistency guard (**`DD-MSV-CG`**).
2. **Curriculum-Grounded Mathematical Verifier (`TextbookVerifier` — CGV):**
   - Backed by **2,829 indexed passages** from official Grade 10–12 *GDPT 2018* Mathematics textbooks in embedded SQLite.
   - 5-layer cascade combining live **SymPy CAS** algebraic/calculus proofs (derivatives, definite integrals, limits, rational asymptotes, extrema counts), symbolic ratio equivalence, curriculum knowledge-graph constants, Hán-Việt mathematical minimal-pair rules, and an asymmetric fallback safety gate ($\theta_{\text{fact}} = 0.85$) preventing out-of-scope STEM false alarms.
3. **Split Conformal Calibration, Minimum-Edit Span Repair & `.domainpack` Hub:**
   - Distribution-free split conformal prediction ($\alpha = 0.05$) producing calibrated singleton commitments (`CONFIRMED_TRUE`, `CONFIRMED_FALSE`), conflict flags (`CONTESTED`), or safe abstentions (`INSUFFICIENT_EVIDENCE`).
   - Evidence-grounded minimum-edit inline span repair and zero-retraining SHA-256-verified `.domainpack` knowledge bundles.

---

## 2. Headline Empirical Results

| Evaluation Suite / Setting | Scope & Size | Plain NLI (`B1`) | Proposed `DD-MSV` / `DD-MSV-CG` |
| :--- | :---: | :---: | :---: |
| **Combined Multi-Domain (`Suites A + C`)** | Law, News, Math, Compound ($N = 180$) | 45.56% `[38.45, 52.85]` | **95.00%** `[90.77, 97.35]` ($p = 7.22 \times 10^{-24}$) |
| **Live SQLite Curriculum & OOS (`Suite B`)** | Math 10–12 + OOS STEM ($N = 50$) | 45.00% (90% OOS false alarm) | **97.50% in-scope / 0.00% OOS false alarm** |
| **Grand Total (`Suites A + B + C`)** | Held-out multi-protocol ($N = 230$) | 43.91% (`101/230`) | **95.65%** (`220/230`; `1.30%` binary error rate) |
| **Frozen Out-of-Template Validation (`blind_v1`)** | Unlisted Statutes & Math ($N = 52$, SHA-256 frozen) | 63.46% `[48.96, 76.38]` | **88.46%** `[76.56, 95.65]` (`DD-MSV-CG`, $p = 9.77 \times 10^{-4}$) |

---

## 3. Repository Structure

```text
├── 1_Frontend_Extension/           # Manifest V3 Chrome Extension (inline claim capture & trust-tier UI)
├── 2_Local_Edge_Node/              # Local FastAPI Verification Server (localhost:8000) & Web Dashboard
│   ├── local_agent.py              # FastAPI entry point
│   ├── verify_v2_router.py         # Verification, trust-profile, and Domain Hub HTTP endpoints
│   ├── dashboard_html.py           # Local interactive audit & collaborative team dashboard
│   ├── local_database.db           # Embedded SQLite KB (2,829 GDPT 2018 Math passages + 684 atomic facts)
│   ├── datasets/                   # Primary benchmarks: VN-HalluBench-150 & VN-MixedCompound-30
│   ├── nlp_engine/                 # Core verification modules (decomposer, TSCV, Law, CGV/SymPy, Conformal, Guard)
│   └── tests/                      # 98 offline unit & regression tests
├── benchmarks/                     # Freeze-then-score out-of-template benchmarks (blind_v0 & blind_v1 + SHA-256 manifests)
├── configs/                        # Hyperparameters, C1-C3 source registries, and trust-profile presets
├── domain_packs/                   # SHA-256 signed zero-retraining knowledge packs (.domainpack)
├── scripts/                        # Reproducible experiment runners, statistical CI scripts, and 300-DPI figure generators
├── seed_data/                      # Corpus ingestion and SQLite seeding scripts (raw PDFs excluded from Git)
├── report/                         # JSON experiment outputs and compiled LaTeX thesis source (report/latex/main.pdf)
├── docs/                           # Supplementary domain case-study notes
├── client_config.txt               # Safe configuration template (place real API keys in untracked client_config.local.txt)
├── requirements.txt                # Python dependencies
└── start_backend.bat               # One-click Windows launcher for the local verification server
```

---

## 4. Quickstart & Reproducibility

### 4.1 Installation
```bash
pip install -r requirements.txt
```
*(Optional for live web search)* Create `client_config.local.txt` (git-ignored) and add `TAVILY_API_KEY=...` or `GOOGLE_CSE_API_KEY=...`. All benchmark evaluations and unit tests run **100% offline** without API keys.

### 4.2 Start the Local Verification Server & Load Extension
```bash
python 2_Local_Edge_Node/local_agent.py
```
- Local Dashboard: `http://localhost:8000/dashboard`
- Chrome Extension: Open `chrome://extensions` $\to$ enable **Developer mode** $\to$ **Load unpacked** $\to$ select `1_Frontend_Extension/`.

### 4.3 Reproduce All Thesis Tests, Tables & Figures Offline
```bash
# 1. Run full unit and regression suite (98 passed)
python -X utf8 -m pytest -q

# 2. Reproduce oracle accuracy (171/180) and exact span localization (3/16)
python -X utf8 scripts/evaluate_oracle.py --score-only

# 3. Reproduce 95% Wilson confidence intervals (Table 5.5)
python -X utf8 scripts/compute_confidence_intervals.py

# 4. Verify SHA-256 manifests and score frozen out-of-template sets (Table 5.14)
python -X utf8 scripts/run_blind_eval.py --set v0 --score-only
python -X utf8 scripts/run_blind_eval.py --set v1 --score-only

# 5. Regenerate all 300-DPI figures in report/latex/figures/
python -X utf8 scripts/generate_chapter4_figures.py
```
