# Runtime artifacts and paper analysis inputs

This directory contains the small frozen artifacts needed to execute the
reported router and the complete machine-readable inputs required to reproduce
all manuscript figures and tables offline:

- `routing_table/mae_matrix.json`: routing-construction MAEs and frozen routes;
- `routing_table/result.json`: merged descriptive and strategy statistics;
- `routing_table/figure4_eval.json.gz`: ordered evaluation split manifest and
  reference labels (46,314 Materials Project `BY-C` entries);
- `revision/fit_labels.json.gz`: routing-construction split manifest and
  reference labels (108,059 Materials Project `BY-C` entries);
- `revision/`: complete revision analysis inputs (Alexandria external band-gap
  evaluation, composition-grouped split, training-overlap audit, interface
  ablation, LLM4Mat-Bench matched/full evaluations, reference-energy schemes,
  descriptors, formula retrieval audit, and static documentation tables);
- `knowledge_graph/sci_tool_kg.json` and `.pkl`: auditable graph and runtime graph;
- `reference/element_reference_energies.json`: shared elemental references used
  to convert SevenNet and MACE total energies to formation energies;
- `chgnet_finetune/model_108056.pt`: frozen supervised band-gap head.

See `PAPER_RESULTS.md` for the per-file manifest, `../PAPER_SHA256.txt` for
input checksums, and `../DATA_SOURCES.md` for third-party credits and licenses.

This repository does not host the 154,373 Materials Project CIF files. Put
externally downloaded CIF files in `data/structures/` only if running live
structure inference from scratch.
