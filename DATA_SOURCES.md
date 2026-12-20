# CrystalAgent data attribution and provenance

This package contains analysis inputs and results for the CrystalAgent manuscript. Original code and documentation are licensed under the MIT License (see [LICENSE](LICENSE)); that software license does not relicense third-party materials. Please preserve the following credits, links and descriptions of changes.

## Materials Project

The [Materials Project](https://materialsproject.org/) at Lawrence Berkeley National Laboratory provided the original material identifiers, crystal structures and reference labels. See [Jain et al. (2013)](https://doi.org/10.1063/1.4812323), the [Materials Project terms](https://materialsproject.org/about/terms) and the [project's public guidance on CC BY 4.0 snapshots](https://matsci.org/t/is-it-ok-to-post-snapshots-of-materials-project-structures-on-e-g-figshare-i-e-for-manuscript-reproducibility/45437/2). The original retrieval date, database version and split seed were not recorded. The snapshot serves to reproduce this paper. For new studies, obtain current data from the Materials Project and cite the original source.

The analysis retains selected identifiers, labels, formula keys, structure metadata, derived descriptors, partition assignments and model outputs across the 154,373 study entries (108,059 routing-construction and 46,314 evaluation). See `data/routing_table/figure4_eval.json.gz`, `data/outputs/`, and `data/revision/`, including `fit_labels.json.gz`, `descriptors.json.gz`, `batio3.json.gz` (which retains lattice and site coordinates for the single BaTiO₃ case `mp-5986`), `retrieval.json.gz` and `groups.json.gz`. The bulk 154,373-CIF collection is not redistributed here or hosted by the project repository; obtain crystal structures directly from the Materials Project (via the API or [AWS Open Data](https://docs.materialsproject.org/downloading-data/aws-opendata)) using the retained material identifiers.

Core Materials Project data (`BY-C`) are made available under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), subject to the [Materials Project terms](https://materialsproject.org/about/terms) (see also the [AWS Open Data registry](https://registry.opendata.aws/materials-project/) and [access-controlled data documentation](https://docs.materialsproject.org/materials-project-data-lakehouse/access-controlled-data)). On 2026-12-20, all 154,373 identifiers in the main CrystalAgent split (`fit_labels.json.gz`, `figure4_eval.json.gz`, `descriptors.json.gz`, `retrieval.json.gz` and `overlap.json.gz`) were programmatically checked against `builder_meta.license` and `builder_meta.batch_id` in the public Materials Project AWS Open Data summary table (`s3://materialsproject-build/collections/summary/version=2026-09-28/`, 280,159 total rows: 163,211 `BY-C` and 116,948 `BY-NC` / `gnome_r2scan_statics`); all 154,373/154,373 main-split identifiers matched `BY-C` (CC BY 4.0) with 0 `BY-NC` (GNoME) entries. The former historical CIF branch (`archive/pre-clean-main-20261014`) has been retired and is no longer a reproduction entry point; the canonical reproducibility release is `main` (tag `v1.0.0`). Offline reproduction regenerates the analytical figures, summary tables and figure data exports from archived artifacts without re-running model inference or requiring raw CIFs; from-scratch inference on newly retrieved structures is subject to the unrecorded original Materials Project version. For enquiries regarding Materials Project terms, the registry lists materialsproject@lbl.gov.

## LLM4Mat-Bench

We used the Materials Project split of [Rubungo et al., LLM4Mat-Bench](https://doi.org/10.1088/2632-2153/add3bb). The [benchmark data notice](https://github.com/vertaix/LLM4Mat-Bench#data-license) refers to each original data provider's terms. We sampled matched inputs, reconstructed identifier–CIF pairs for a separate backend evaluation, and retained scores, reference values, identifiers and hashes in `matched.csv.gz` and `full.csv.gz`. No raw CIFs are included; fourteen identifiers in `full.csv.gz` from the external LLM4Mat-Bench split (`local_match=missing`, `mp_split=other`) carry `BY-NC` (`gnome_r2scan_statics`) metadata in later Materials Project `v2026-09-28` records, and only benchmark reference values, model outputs, identifiers and SHA-256 hashes are retained here. The context bars in `figure6.csv.gz` use published benchmark metrics. See Supplementary Methods S3 and S7.

## JARVIS-DFT

Kamal Choudhary, [JARVIS-DFT 3D dataset](https://doi.org/10.6084/m9.figshare.6815699.v8), Figshare file 29204826, `jdft_3d-8-18-2021.json.zip`. [DataCite license record](https://api.datacite.org/dois/10.6084/m9.figshare.6815699.v8). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Choudhary et al. (2020)](https://doi.org/10.1038/s41524-020-00440-1). We grouped 55,723 entries by exact formula string to obtain 39,870 queries and compared them with the local index. The frequency map is in `data/revision/retrieval.json.gz`.

## Alexandria

The [Alexandria Materials Database](https://alexandria.icams.rub.de/about.html) provides the [PBE OPTIMADE endpoint](https://alexandria.icams.rub.de/pbe/). See [Cavignac et al. (2026)](https://doi.org/10.1088/2515-7639/ae6620). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered 3D entries by composition and crystal system and retained 271 identifiers, compositions, crystal systems and PBE band gaps alongside our predictions in `data/revision/alexandria.json.gz`.

## Overlap audit

The lists in `data/revision/overlap.json.gz` are Materials Project identifiers for matches observed in this study. They are derived from MPtrj, MP 2018.6.1, the [CGCNN source ID list](https://github.com/txie-93/cgcnn/blob/master/data/material-data/mp-ids-46744.csv), and the documented ALIGNN training set as described in Table S11. No separate license for the underlying training archives is claimed here. The underlying full training archives and pretrained weights are not included. Identifier overlap does not establish an exact training-configuration match.

## External MoSi₂N₄ example

The case uses structures reported by Xi-Mei Li, Zheng-Zhe Lin, Li-Rong Cheng and Xi Chen, [Layered MoSi₂N₄ as Electrode Material of Zn–Air Battery](https://doi.org/10.1002/pssr.202200007). The [authors' Supplementary Information II](https://web.xidian.edu.cn/zzlin/files/64145386a407c.pdf) identifies the AA, AB and AC files in Supplementary III. We could not verify a redistribution license for these three CIFs and have omitted them. Obtain the original structure files from the authors' supplementary materials for independent structure visualization or new inference. The offline analysis exports the archived AA case results without reading those CIFs. SHA-256 identifiers of the files used in this study follow.

```text
44e75f9ab23e08db7890d0aae1528f2f68040fa55c75b0127076fb904187ffc3  MoSi2N4-AA.cif
f0dc8b0ad4f3f44915b0f9bb1cdac0926b4c3ac9d454343947be21a29b691fac  MoSi2N4-AB.cif
7447384cc606b339cecaa1714593f60d1b3edc4a8d530ee98634c542e8a91f33  MoSi2N4-AC.cif
```
