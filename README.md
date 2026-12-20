# CrystalAgent | Paper Reproducibility Release

CrystalAgent is an auditable crystal-property inference system that selects a
frozen graph-neural-network configuration from the crystal system and requested
property. The released runtime covers formation energy and band gap using
MEGNet, M3GNet, ALIGNN, CGCNN, CHGNet, SevenNet and MACE adapters.

Original source code and documentation are licensed under the [MIT License](LICENSE).
See [DATA_SOURCES.md](DATA_SOURCES.md) for third-party data credits, licensing
information and external file checksums. Bulk Materials Project CIF files are
not redistributed in this repository.

This default `main` branch (tagged `v1.0.0`) is the **canonical reproducibility
entry point** for the manuscript (the former historical CIF branch
`archive/pre-clean-main-20261014` has been retired and is no longer a
reproduction entry point). It contains the archived predictions, derived
artifacts, complete split manifests, and offline analysis scripts needed to
regenerate all analytical figures (Figures 2–6), numerical data exports for
manually composed workflow illustrations (Figures 1 and 7–10), and supplementary
tables (Tables S1–S15b) **without re-running model inference or requiring raw
CIF files**, alongside the source code and small frozen artifacts for the
CrystalAgent runtime. Keep the packaged
input bytes unchanged; `PAPER_SHA256.txt` verifies every input file (`.gitattributes`
marks `data/** -text` so line endings stay byte-identical across Windows, macOS
and Linux). No model downloads, paid API calls, GPU or database credentials are
needed for the offline paper analysis.

## Quick start: reproduce all manuscript figures and tables

```bash
git clone --depth 1 --branch v1.0.0 https://github.com/LiZi-DUDU/CrystalAgent.git
cd CrystalAgent
```

## Run

Tested on Windows with CPython 3.12.1 and 3.12.7. **Use Python 3.12** in a clean environment (`scipy==1.18.0` requires Python >= 3.12, whereas `matplotlib==3.9.0` provides prebuilt wheels up to Python 3.12; Python <= 3.11 or >= 3.13 is not supported by the pinned wheel set). Example for Windows PowerShell (python.org installer with the `py` launcher):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-paper.txt
.\.venv\Scripts\python.exe -X utf8 scripts/reproduce_paper.py
```

If using Conda/Anaconda on Windows (where `py -3.12` may be unavailable), create a clean Python 3.12 environment instead:

```powershell
conda create -n crystalagent-paper python=3.12 -y
conda activate crystalagent-paper
python -m pip install -r requirements-paper.txt
python -X utf8 scripts/reproduce_paper.py
```

On Linux or macOS use `python3.12 -m venv .venv` and replace the executable in the last two commands with `.venv/bin/python`. The driver verifies input hashes, runs the analyses below and stops at the first error. Do not use Python optimization flags. The output directories are generated afresh on first use. Run from an unchanged extraction to avoid stale results. A pymatgen warning about the Pauling electronegativity of He can occur during composition parsing. Electronegativity is not a predictor here.

The dependency pins in `requirements-paper.txt` describe this **Python 3.12** offline analysis environment only. The live GPU inference runtime in the main CrystalAgent repository (`requirements.txt`) targets **Python 3.10 + CUDA 12.4** (`torch==2.2.1`, `dgl 2.5.0+cu124`, `numpy==1.26.4`); do not install `requirements.txt` into this Python 3.12 environment. Training and inference stacks also differ across checkpoints; see `data/revision/S2.csv` and `S8a.csv` for the recorded versions, and the supplement for exclusions. This is an offline analysis of frozen predictions. Repeating GPU inference, training, remote LLM calls, timing and qualitative adjudication is outside this workflow.

## Materials Project split manifests and structure provenance

All 154,373 study identifiers, crystal-system assignments and reference labels are committed directly in this canonical release (`main`, tag `v1.0.0`): `data/revision/fit_labels.json.gz` contains the 108,059 routing-construction records and `data/routing_table/figure4_eval.json.gz` contains the 46,314 evaluation records. The offline workflow regenerates the manuscript's analytical figures, summary tables and numerical figure exports from these archived artifacts without re-running model inference or requiring raw CIF files (Figures 1 and 7–10 use manual layout; structure visualization requires external CIFs).

To respect the [Materials Project terms](https://materialsproject.org/about/terms) and avoid hosting a third-party mirror of the full structure collection, the former historical CIF branch (`archive/pre-clean-main-20261014`) has been retired and is no longer a reproduction entry point; the 154,373 original CIF files are not redistributed in this repository. All 154,373 main-split identifiers were verified against the public Materials Project `v2026-09-28` summary metadata (`builder_meta.license` and `builder_meta.batch_id`; see [DATA_SOURCES.md](DATA_SOURCES.md)) to belong exclusively to the core `BY-C` (CC BY 4.0) dataset (zero `BY-NC` GNoME entries).

The original Materials Project retrieval date, database version and split seed were not recorded, and file timestamps cannot recover these fields. Because Materials Project periodically updates aggregated structures and property labels across database versions, **from-scratch model inference** on newly retrieved structures cannot guarantee exact byte-level identity with the frozen study snapshot. Use the committed archived artifacts and split manifests on `main` (tag `v1.0.0`) for exact offline replication of this paper; later seeds in the scripts govern separate revision analyses. For structure visualization or new studies, retrieve current structures directly from the Materials Project via `mp-api` or [AWS Open Data](https://docs.materialsproject.org/downloading-data/aws-opendata) and cite the original source.

## Figure and table map

Run each listed module as `python -X utf8 scripts/NAME.py`, substituting its name for NAME. Files below are under `results/paper/` unless a different location is given. Files ending in .gz are gzip compressed. Units are eV/atom for formation energy and eV for band gap.

| Item | Module or source | Expected output and scope |
|---|---|---|
| Figure 1 | paper_panels | graph.json exports the archived graph. Trace formula or CIF input, candidate confirmation, symmetry assignment, frozen routing, prediction and checks in order. The workflow illustration uses manual layout. |
| Figure 2, S1, S3a, S3b, S4, S5 | paper_panels | Figure2.pdf, S1.csv, S3a.csv, S3b.csv, S4.csv, S5.csv. S3b reads the construction matrix. Evaluation matrices use each model's finite predictions with a reference. S5 uses each strategy's own valid predictions. |
| Figure 3, S6f | paper_panels | Figure3.pdf, Figure3c.csv. Selected-minus-runner means and signed-error Pearson correlations are checked against individual records. Intervals, raw and Holm P values come from data/outputs/figure3_paired_bootstrap_source_updated.csv (14 rows). |
| Figure 4, S6a | reproduce_strategies | results/figure4/figure4.{pdf,svg,png}, mae.csv, weights.csv, agreement.csv, table_s6a.csv. Repeats 10,000 bootstrap draws with seed 20260815 and checks all five contrasts. |
| S6b–d | paper_panels and reproduce_strategies | S6b.csv gives complete-case optima. S6c.csv exports archived paired statistics from r1m4_bootstrap_results.json. S6d_calls.csv gives calls per structure. Use the overall rows of results/figure4/mae.csv for the associated errors. |
| S6e | reference_schemes | S6e.json. Refit both elemental tables using the 108,059 development labels and cached total energies. Use the released rounded shared table, full-precision separate fits and historical adapter references in references.json.gz. Direct-model development errors are supplied as group counts and means. |
| S7 | descriptors and paper_panels | S7.json recomputes descriptor means, sample SDs and unadjusted normal-approximation tests using descriptors.json.gz and sg_recompute.json. Group sizes 24,897 and 21,256 with 34 ties. descriptor_cv.json exports the archived classifier summary (gradient boosting AUC 0.686). |
| Figure 5 | paper_panels | Figure5.pdf. Recompute signed changes from 150 stored predictions in lattice.csv.gz, relative to scale 1. The archived source covers three prototypes and five scales. No additional DFT calculations. |
| Figure 6, S13, S14a–c | benchmarks then figure6 | S13.csv (including failed counts, non-overlapping split counts, and shared/outside split raw MAEs), S14ab.csv, S14c.csv, Figure6.csv, Figure6_wide.pdf and .svg. Recompute all ten study bars and check their values. Published context bars are transcribed from figure6.csv.gz. |
| Figures 7–10 | paper_panels | Figure7.json through Figure10.json give the values for the four manually composed illustrations. Use the candidate list for mp-5986 and the LiFePO4 and negative-gap case records. Figure10.json uses the archived AA case result. The external AA, AB and AC CIFs are omitted. For visualization or new inference, see [sources and checksums](DATA_SOURCES.md). These are workflow illustrations. |
| S2, S8a–b | data/revision/S2.csv, S8a.csv, S8b.csv | Static model, tool and runtime records. These are input documentation. |
| S9 | external_gap | S9.json. Frozen policy and 271 Alexandria predictions. Seed 20261207, 10,000 stratified draws. The development ID assignments are in development.json.gz. |
| S10, S11 | grouped | S10.json and S11.json. Reconstruct the grouped split, refit references, select strategies on 32,177 complete cases and evaluate 14,010. Resample composition groups 10,000 times. S11 counts intersections with archived overlap flags, in original and grouped order. |
| S12 | benchmarks | S12.csv. Reaggregate 50 tasks per interface from interface.csv.gz. The exact-report counts come from report_checks.json. The estimated charge uses the recorded zero cache hits and USD 0.15/0.60 per million input/output tokens. |
| S15a–b | retrieval | S15a.csv (coverage and candidate multiplicity summary, including equivalent-composition misses), queries.csv, selection_summary.csv and selection_detail.csv. For S15b use cohort MP index and scope all_returned. Lookup order and query frequencies come from retrieval.json.gz. |

The analytical charts reproduce numerical content. Font substitution and manual layouts can change appearance. For Figure 4 use the dedicated script above. The historical evaluate_system.py workflow is unsuitable for this comparison.

## Numeric checks

- Descriptive S5 routed MAEs are 0.10357024 on 46,286 structures and 0.37641937 on 46,294. For the paired comparison, retain only complete cases and use raw band gaps. The router, fixed and inverse-MAE ensemble give 0.1034, 0.1275, 0.0914 on 46,187 formation-energy cases and 0.3765, 0.4001, 0.4345 on 46,272 band-gap cases. The original band-gap comparison remains exploratory.
- S6e reductions relative to the corresponding fixed baseline are 15.13%, 18.86% and 18.85% for historical, shared and model-specific tables. S10 gives 17.19% under the separate grouped protocol. S11 uses source ID matches for MPtrj, MP 2018 and CGCNN. ALIGNN uses archived structural matches. Source membership alone cannot establish a checkpoint's exact training configurations.
- S9 raw MAEs in router, fixed, ensemble order are 0.1031479705, 0.1100837638 and 0.1732894356. After clipping they are 0.0908, 0.0833 and 0.1733. The raw paired interval against the fixed predictor includes zero.
- S12 yields 50 passes per interface, 41 predictions, 50 LLM calls, 8,072 input tokens and 1,526 output tokens in the LLM arm. S13 includes 9,941/9,947 and 9,882/9,888 valid predictions, with 2,569 negative gaps. The full.csv.gz file stores the reconstructed mapping and output records. No LLM was invoked for the full-set backend analysis.
- S14 uses all 1,000 assigned requests per method and property for coverage. In matched.csv.gz, raw is the initial score, review adds accepted estimates and uncertain adds four estimates only for the inclusive sensitivity analysis. Reviewed scoring uses 332 additional estimates from 338 reviewed responses. S14c uses the common valid sets of 345 and 326. Its coverage column is conditional on inclusion in those sets. Method identity was visible during AI-assisted review. No independent human adjudication was performed.
- S15a gives 11,092/20,481/8,297 zero/single/multiple matches among 39,870 distinct JARVIS strings. The local index contains 104,733 keys, including 20,941 with multiple candidates. S15b gives 1,305 of 1,306 formulas with at least one changed value. Each lookup uses up to 20 candidates in stored order. Compare four-decimal values with negative gaps clipped to zero.


---

## Reproduce Figure 4 and Table S6a only

To regenerate only Figure 4 and Table S6a from the frozen per-structure
predictions (CPU only, Python 3.12):

```bash
python -m pip install -r requirements-figure4.txt
python scripts/reproduce_strategies.py
```

For tables alone, install NumPy 2.2.6 and run
`python scripts/reproduce_strategies.py --no-plot`. Check for
`Verified both tasks, 14 routes and all 5 Table S6a rows`.

---

## Live inference runtime and API (optional, Python 3.10 + CUDA 12.4)

The live inference runtime (`requirements.txt`) targets **Python 3.10.20,
PyTorch 2.2.1, CUDA 12.4 and DGL 2.5.0+cu124**. Do **not** install
`requirements.txt` into the Python 3.12 offline analysis environment above.

```bash
# Linux / macOS (requires Python 3.10)
python3.10 -m venv .venv-runtime
source .venv-runtime/bin/activate
# Or with Conda (Windows / Linux / macOS):
# conda create -n crystalagent-runtime python=3.10 -y && conda activate crystalagent-runtime

python -m pip install --upgrade pip
# Install the DGL wheel matching your CUDA/CPU runtime first.
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in the shell or load it from `.env`. The key is used only
for natural-language request parsing and report generation; numerical values are
produced by the routed material-property models.

```bash
export DEEPSEEK_API_KEY=your_key
./start.sh
```

The service listens on port 8004 by default. A CIF can be submitted to
`POST /predict` with `user_input` and `structure_file` form fields.

To enable chemical-formula search in the web interface, place downloaded Materials
Project CIFs in `data/structures/` (named by MP ID) and build the index before
starting the service:

```bash
python scripts/build_formula_index.py
```

API clients can query `POST /search_cif` with `formula`, then submit `user_input`
and `selected_mp_id` to `POST /predict`.

### Deterministic checks

The knowledge graph and packaged runtime artifacts can be checked without an API
key or GPU:

```bash
python -m unittest discover -s tests -p 'test_*.py'
python scripts/build_knowledge_graph.py
```

### Optional router rebuild and legacy demonstration

1. Obtain structures directly from the Materials Project using the material IDs
   in `data/revision/fit_labels.json.gz` and `data/routing_table/figure4_eval.json.gz`,
   and place CIF files in `data/structures/`.
2. Recompute the routing table and knowledge graph:

   ```bash
   python scripts/build_routing_table.py
   python scripts/build_knowledge_graph.py
   ```

3. `scripts/evaluate_system.py` is a legacy live-inference demo using ALIGNN and
   equal weights over available predictions; it does not reproduce Section 3.2,
   Figure 4 or Table S6a. Use `scripts/reproduce_paper.py` or
   `scripts/reproduce_strategies.py` above for manuscript results.

## Security and released results

No API keys are committed. `.env`, rendered figures, manuscripts and bulk
structure collections are excluded. Curated paper-source results and revision
inputs are committed explicitly and documented in `data/PAPER_RESULTS.md` and
`DATA_SOURCES.md`.
