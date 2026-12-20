# Runtime artifacts

This directory contains only the small frozen artifacts needed to execute the
reported router:

- `routing_table/mae_matrix.json`: routing-construction MAEs and frozen routes;
- `routing_table/result.json`: merged descriptive and strategy statistics;
- `knowledge_graph/sci_tool_kg.json` and `.pkl`: auditable graph and runtime graph;
- `reference/element_reference_energies.json`: shared elemental references used
  to convert SevenNet and MACE total energies to formation energies;
- `chgnet_finetune/model_108056.pt`: frozen supervised band-gap head.

Selected per-structure predictions, bootstrap source files, LLM4Mat-Bench
end-to-end results and case-study traces used by the manuscript are committed.
Their contents and scope are documented in `PAPER_RESULTS.md`. For Figure 4 and Table S6a, the ordered evaluation labels are bundled in
`routing_table/figure4_eval.json.gz`. See the [quick start](../README.md#reproduce-figure-4-and-table-s6a).

This repository does not host the 154,373 Materials Project CIF files. Put
externally downloaded CIF files in `data/structures/` if running live structure
inference (`download_structures.py` expects `train_meta.json` and `eval_meta.json`
in `data/routing_table/`). Complete split manifests (`fit_labels.json.gz` and
`figure4_eval.json.gz`, all verified as Materials Project `BY-C` / CC BY 4.0)
are provided in the standalone manuscript release package; see `../DATA_SOURCES.md`.
