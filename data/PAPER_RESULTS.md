# Manuscript source results

This manifest maps the committed machine-readable results to the analyses in
the CrystalAgent manuscript. It excludes rendered figures,
manuscript files and execution logs.

## Full offline paper reproduction

Run `python -X utf8 scripts/reproduce_paper.py` from the repository root (Python
3.12, `requirements-paper.txt`; see `../README.md`). The driver verifies all 41
input files against `../PAPER_SHA256.txt` and regenerates Figures 2–6, Figure
1/7–10 data exports, and Tables S1–S15b under `results/paper/` and
`results/figure4/`. All revision inputs live under `revision/`, including the
108,059 routing-construction split manifest (`revision/fit_labels.json.gz`).

## Figure 4 and Table S6a

Run [the CPU entry point](../scripts/reproduce_strategies.py) as described
in the [README](../README.md#reproduce-figure-4-and-table-s6a). It reimplements
the analysis using the frozen inputs from release `0a8bf16a6154e8bc24d517c8ebc7bdfad4569419`.
It does not retrain models or run inference.

- `routing_table/figure4_eval.json.gz` preserves the order and four fields
  (`id`, `crystal_system`, `formation_energy`, `band_gap`) of the 46,314 rows in
  the evaluation split (`eval_meta.json`). This compact copy removes any need
  for bulk CIF files during offline evaluation.
- Join by material ID in evaluation order. Use the four direct formation-energy
  files below. Convert SevenNet and MACE total energies to eV/atom by subtracting
  the sum of atom counts times shared elemental references and dividing by atom
  count. Use raw band gaps, including negative predictions. For each property
  require a finite label and finite predictions from every model (six or four).
- For each property and crystal system, the minimum construction MAE in
  `routing_table/mae_matrix.json` selects the route. The fixed baselines are
  SevenNet and CHGNet. As a check, each minimizes the system-count-weighted
  average of the archived construction MAEs. These matrix entries have finite
  precision. For the ensemble normalize `1 / max(MAE, 1e-6)` across the models
  in each system and weight the individual predictions **before** computing
  absolute errors. Overall MAEs average over structures.
- Figure 4c resamples within systems, preserving counts and counting ties for
  the minimum as agreement. Figure 4d and Table S6a resample pooled complete
  cases with identical indices for all strategies. Each procedure starts a
  fresh NumPy default_rng(20260815) per property and uses 10,000 replicates.
  Differences are first minus second, computed before rounding. CIs are the
  2.5th and 97.5th percentiles. The unadjusted two-sided empirical P is twice
  the smaller tail proportion at zero, capped at one. A zero tail count is
  displayed as <0.0002, a reporting convention rather than a probability bound.
- After calculation the script checks counts, frozen routes, MAEs and paired
  results against `routing_table/result.json`, and agreement against
  `outputs/r1m4_heldout_stability_results.json`. Numerical tolerances for MAEs,
  differences and CIs are 1e-12 absolute. A mismatch raises an error.
  The original band-gap head used evaluation loss for training decisions.
  These results are exploratory.

## Internal Materials Project evaluation

Files under `outputs/`:

- `r1m3_results.json`: corrected formation-energy descriptive results.
- `mae_matrix_corrected.json`: corrected per-system MAE matrix.
- `mu_corrected.json`: elemental reference energies used for universal-potential
  formation-energy conversion.
- `bg_eval_errors.json`: raw band-gap predictions and labels used in evaluation.
- `pred_megnet_eval.jsonl`, `pred_m3gnet_eval.jsonl`,
  `pred_alignn_eval.jsonl`, `pred_cgcnn_eval.jsonl`: direct-predictor
  formation-energy outputs on the evaluation split.
- `raw_sevennet_eval.jsonl`, `raw_mace_eval.jsonl`: universal-potential raw
  outputs on the evaluation split.
- `sg_recompute.json`: recomputed crystal-system-level evaluation data.
- `r1m4_bootstrap_results.json`: paired bootstrap comparisons and strategy
  statistics.
- `r1m4_pooled_strategy_results.json` and
  `r1m4_pooled_strategy_dist.npz`: pooled complete-case strategy comparisons and
  their bootstrap distributions.
- `r1m4_heldout_stability_results.json` and
  `r1m4_heldout_stability_dist.npz`: frozen-route agreement results and
  bootstrap distributions.
- `figure3_paired_bootstrap_source_updated.csv`: final source values for the
  paired winner-versus-runner-up analysis.
- `figure3c_formation_energy_error_correlations_source.csv`: final
  formation-energy absolute-error correlations.
- `r1m4_winner_pred_results.json`: structural-descriptor classifier and
  model-win analysis.
- `r1m4_perturbation_results.json`: lattice-scaling response analysis.
- `r1m4_audit_results.json`: auxiliary audit results.
- `../figures/update_result_sevennet_baseline.py`: statistical update script
  that recomputes the SevenNet fixed-single formation-energy comparisons. It
  is a historical maintenance script that changes result files. Skip it for reproduction.

The compact aggregate files in `routing_table/mae_matrix.json` and
`routing_table/result.json` are retained for runtime use and summary lookup.
The per-structure files above provide the source values required to inspect the
reported aggregate statistics.

## LLM4Mat-Bench evaluation

Files under `benchmark/` include:

- `llm4mat_published_numbers.json`: published reference values transcribed for
  the benchmark comparison.
- `llm4mat_band_gap_both_42.jsonl` and its summary: fixed seed-42 band-gap
  sample results.
- `llm4mat_formation_energy_both_42.jsonl` and its summary: fixed seed-42
  formation-energy sample results.
- `llm4mat_formation_energy_corrected_router_seed42.jsonl` and its summary:
  corrected frozen-router formation-energy results.
- `agentcmp_chemcrow_*_seed42.jsonl` and summaries: adapted ChemCrow comparison
  outputs.
- `agentcmp_chatmof_*_seed42.jsonl` and summaries: adapted ChatMOF comparison
  outputs.
- `crystalagent_e2e_kg_v2_1_seed42/manifest_*_seed42.json`: the two fixed
  1,000-structure sample manifests.
- `crystalagent_e2e_kg_v2_1_seed42/crystalagent_e2e_*_seed42.jsonl` and
  summaries: merged end-to-end CrystalAgent predictions and metrics.

ChemCrow and ChatMOF are adapted configurations rather than exact reproductions
of the original systems. Effective sample counts and failures are recorded in
the corresponding JSONL and summary files.

## Case studies

Files under `case_studies/` include the released execution traces used for the
manuscript examples:

- `case_study_summary.json`;
- `route_switch_lifepo4.json`;
- `external_mosi2n4.json`;
- `edge_negative_gap_prussian_blue.json`.

The external `MoSi2N4-AA.cif`, `MoSi2N4-AB.cif` and `MoSi2N4-AC.cif` files are
omitted because a redistribution license could not be verified; obtain them from
the original authors' Supplementary Information III (DOI 10.1002/pssr.202200007)
and see `../DATA_SOURCES.md` for SHA-256 checksums.

## Split manifests and structure provenance

This repository does not redistribute the 154,373 Materials Project CIF files.
The split contains 108,059 routing-construction structures and 46,314 evaluation
structures with no overlapping Materials Project identifiers (all verified as
Materials Project `BY-C` / CC BY 4.0 core entries). The complete split manifests
and reference labels are committed directly on the default `main` branch (tag `v1.0.0`)
(`revision/fit_labels.json.gz` and `routing_table/figure4_eval.json.gz`); obtain
crystal structures directly from the Materials Project via `mp-api` or AWS Open
Data (see `../DATA_SOURCES.md`).

The original Materials Project database version and the random seed used to
create the 70:30 split were not recorded. File modification times must not be
interpreted as a database release identifier or a verified API access date.
