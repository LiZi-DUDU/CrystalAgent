# CrystalAgent

CrystalAgent is an auditable crystal-property inference system that selects a
frozen graph-neural-network configuration from the crystal system and requested
property. The released runtime covers formation energy and band gap using
MEGNet, M3GNet, ALIGNN, CGCNN, CHGNet, SevenNet and MACE adapters.

This branch is a source-focused reproducibility release. Manuscripts, rendered figures, logs and the full Materials Project structure snapshot
are intentionally excluded. Selected machine-readable prediction and statistical
results underlying the manuscript are included under `data/`; see
`data/PAPER_RESULTS.md` for the file-level manifest.

## Reproduce Figure 4 and Table S6a

Run the following in a fresh environment (tested with Python 3.12.1).
This CPU analysis starts from the released individual predictions. No model
downloads, CIF directory, credentials, GPU or API calls are required.

```bash
git clone --depth 1 --single-branch --branch reproducible-release https://github.com/LiZi-DUDU/CrystalAgent.git
cd CrystalAgent
python -m pip install -r requirements-figure4.txt
python scripts/reproduce_strategies.py
```

From an existing clean checkout of this branch, run only the last two commands.
For tables alone, install NumPy 2.2.6 and use
`python scripts/reproduce_strategies.py --no-plot`. Both modes run the full
10,000-resample analyses. Run before any optional routing-table rebuild.

| Property | Complete cases | CrystalAgent | Fixed single model | Inverse-MAE ensemble |
|---|---:|---:|---:|---:|
| Formation energy (eV/atom) | 46,187 | 0.1034 | 0.1275 (SevenNet) | 0.0914 |
| Band gap (eV, raw, exploratory) | 46,272 | 0.3765 | 0.4001 (CHGNet) | 0.4345 |

Check for `Verified both tasks, 14 routes and all 5 Table S6a rows`.
The script writes Figure 4 (PDF, SVG, PNG), `mae.csv`, `weights.csv`,
`agreement.csv` and `table_s6a.csv` under `results/figure4/`. Use
`--out PATH` to change this location. See [the analysis protocol](data/PAPER_RESULTS.md#figure-4-and-table-s6a)
for inputs, sample selection and validation. This is the original Materials
Project analysis in Section 3.2. The separate Alexandria run is outside its scope.

## Reproducibility scope

The repository includes the source code and the small frozen artifacts required
for inference: the routing matrix, knowledge graph, elemental reference table,
CGCNN checkpoints and CHGNet band-gap head. Public model packages download their
own released checkpoints on first use. Materials Project structures and the
LLM4Mat-Bench CSV must be obtained from their original providers under the
corresponding terms.

Original source code and documentation are licensed under the [MIT License](LICENSE);
third-party data credits and licensing terms are documented in [DATA_SOURCES.md](DATA_SOURCES.md).
The 154,373 Materials Project CIF files are not hosted on this repository; retrieve crystal
structures directly from the Materials Project (via `mp-api` or AWS Open Data) using the
retained `BY-C` (CC BY 4.0) material IDs in the manuscript release package (`fit_labels.json.gz`
and `figure4_eval.json.gz`).

The tested environment used Python 3.10.20, PyTorch 2.2.1, CUDA 12.4 and DGL
2.5.0+cu124. Exact package versions are listed in `requirements.txt`.

## Installation

```bash
git clone -b reproducible-release https://github.com/LiZi-DUDU/CrystalAgent.git
cd CrystalAgent
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the DGL wheel matching your CUDA/CPU runtime first.
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in the shell or load it from `.env`. The key is used only
for natural-language request parsing and report generation; numerical values are
produced by the routed material-property models.

## Run the API

```bash
export DEEPSEEK_API_KEY=your_key
./start.sh
```

The service listens on port 8004 by default. A CIF can be submitted to
`POST /predict` with `user_input` and `structure_file` form fields.

## Deterministic checks

The knowledge graph and packaged artifacts can be checked without an API key or
GPU:

```bash
python -m unittest discover -s tests -p 'test_*.py'
python scripts/build_knowledge_graph.py
```

To run model-level smoke tests after adding CIF files:

```bash
python scripts/smoke_crystalagent_core_models.py
```

## Optional router rebuild and legacy demonstration

1. Place the routing-construction and evaluation manifests at
   `data/routing_table/train_meta.json` and `eval_meta.json`.
2. Download the corresponding CIF files:

   ```bash
   python scripts/download_structures.py --api_key "$MP_API_KEY"
   ```

3. Recompute the routing table and knowledge graph:

   ```bash
   python scripts/build_routing_table.py
   python scripts/build_knowledge_graph.py
   ```

4. For an optional live-inference demonstration, run
   `python scripts/evaluate_system.py`. This legacy example uses ALIGNN as
   the single baseline and averages available predictions equally. Its output
   cannot reproduce Section 3.2, Figure 4 or Table S6a. Use the dedicated
   reproduction command above for those results.

Generated metadata, predictions and logs are ignored by Git.

## LLM4Mat-Bench seed-42 evaluation

Clone LLM4Mat-Bench into `LLM4Mat-Bench/`, add the required CIF files to
`data/structures/`, then run:

```bash
python scripts/benchmark_llm4mat.py --n 1000 --property band_gap --mode both --seed 42
python scripts/benchmark_llm4mat.py --n 1000 --property formation_energy --mode both --seed 42
```

The instrumented end-to-end runner is
`scripts/benchmark_crystalagent_e2e_seed42_v2.py`. ChemCrow and ChatMOF were
evaluated as adapted configurations, not as exact reproductions of their
original systems; their mutually incompatible environments are documented in
`requirements-chemcrow.txt` and `requirements-chatmof.txt`.

## Security and released results

No API keys are committed. `.env`, rendered figures, manuscripts and
large structures are excluded. Curated paper-source results are committed
explicitly and documented in `data/PAPER_RESULTS.md`.
