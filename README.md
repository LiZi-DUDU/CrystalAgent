# CrystalAgent

CrystalAgent is an auditable crystal-property inference system that selects a
frozen graph-neural-network configuration from the crystal system and requested
property. The released runtime covers formation energy and band gap using
MEGNet, M3GNet, ALIGNN, CGCNN, CHGNet, SevenNet and MACE adapters.

This branch is a source-focused reproducibility release. Manuscripts, plotting
code, rendered figures, logs and the full Materials Project structure snapshot
are intentionally excluded. Selected machine-readable prediction and statistical
results underlying the manuscript are included under `data/`; see
`data/PAPER_RESULTS.md` for the file-level manifest.

## Reproduce all manuscript figures and tables

All offline analysis inputs, complete 154,373-material split manifests
(`data/revision/fit_labels.json.gz` and `data/routing_table/figure4_eval.json.gz`),
input checksums (`PAPER_SHA256.txt`), and reproduction scripts are hosted on the
[`reproducible-release`](https://github.com/LiZi-DUDU/CrystalAgent/tree/reproducible-release)
branch (tagged `v1.0.0`). Use a fresh **Python 3.12** environment (required by
`scipy==1.18.0` and prebuilt `matplotlib==3.9.0` wheels). No GPU, API key or CIF
download is needed:

```bash
git clone --depth 1 --single-branch --branch reproducible-release https://github.com/LiZi-DUDU/CrystalAgent.git CrystalAgent-paper
cd CrystalAgent-paper
python -m pip install -r requirements-paper.txt
python -X utf8 scripts/reproduce_paper.py
```

The driver verifies all 41 input files against `PAPER_SHA256.txt` and regenerates
all manuscript figures and tables under `results/paper/` and `results/figure4/`.
For Figure 4 and Table S6a alone (router, fixed, ensemble MAEs: 0.1034, 0.1275,
0.0914 eV/atom on 46,187 formation-energy cases; 0.3765, 0.4001, 0.4345 eV on
46,272 raw band-gap cases, exploratory), run `python scripts/reproduce_strategies.py`.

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

## Installation (live inference runtime, Python 3.10 + CUDA 12.4)

The live inference stack (`requirements.txt`) targets **Python 3.10.20, PyTorch
2.2.1, CUDA 12.4 and DGL 2.5.0+cu124**. Use Python 3.10 (do not install
`requirements.txt` into the Python 3.12 offline analysis environment):

```bash
git clone https://github.com/LiZi-DUDU/CrystalAgent.git
cd CrystalAgent
# Linux / macOS:
python3.10 -m venv .venv
source .venv/bin/activate
# Or with Conda (Windows / Linux / macOS):
# conda create -n crystalagent python=3.10 -y && conda activate crystalagent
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

To enable chemical-formula search in the web interface, place the Materials
Project CIFs in `data/structures/` (named by MP ID) and build the index before
starting the service:

```bash
python scripts/build_formula_index.py
```

Enter the reduced formula (for example, `BaTiO3`), select a candidate,
and submit the natural-language prediction request. API clients can use
`POST /search_cif` with `formula`, then submit `user_input` and
`selected_mp_id` to `POST /predict`.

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

4. The optional live demo `python scripts/evaluate_system.py` uses ALIGNN
   and equal weights over available predictions. For Section 3.2, Figure 4
   and Table S6a, use the pinned paper analysis above in a clean checkout.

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

No API keys are committed. `.env`, figures, manuscripts, plotting scripts and
large structures are excluded. Curated paper-source results are committed
explicitly and documented in `data/PAPER_RESULTS.md`.
