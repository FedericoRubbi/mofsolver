# Data and weights

Data are stored under `$MOFSOLVER_DATA` (default `data/`), in one directory per dataset:

```
data/
  weights/                      uMOF-MH.model, topology_midi_hmof.pt, linker_encoder_hmof.pt, ...
  candidates/hmof_test/         <method>__<stage>.jsonl.gz
  hmof/  release/hmof_100/      XtalNet archive, as downloaded
         records/               converted records (scripts/hmof/02_prepare.sh)
         cache/                 coarse rows, linker registries, conformers, embeddings, points, panels
         lattice/               reflections, linkers, lists, index caches, runs of the lattice stage
         runs/                  training and sampling
  fairmof/                      private, same layout
```

A record is `gzip(pickle(dict))` under a 4-byte big-endian key, with the fields `atom_type`, `atom_frac_pos`, `lattice_matrix` (rows a, b, c), `parameters`,
the pattern `x`, `y` (1,351 points, 3-30 degrees) and `filename`.

| Item | Source | Availability |
|---|---|---|
| hMOF-100: 73,332 / 5,479 / 9,081 structures | Zenodo 13629658 (authors of XtalNet) | public download |
| uMOF-MH | figshare 10.6084/m9.figshare.33311829, CC BY 4.0 | public download |
| Benchmark panel and selected cells, hMOF-100 | this work | `panels/` |
| Per-candidate results, hMOF-100 | this work | `results/scores`, `results/energy` |
| Per-candidate results, Fair-MOF (numerical values, anonymized targets) | this work | `results/scores`, `results/energy` |
| Rates of both datasets | this work | `results/tables` |
| Candidates of all methods, hMOF-100 | this work | release asset |
| Topology MiDi and Contrastive Linker Encoder, trained on hMOF-100 | this work | release asset |
| Lattice stage, hMOF-100 (Reflection Transformer, Lattice DDPM, Indexing MDLM, error model): models pretrained on hFair-MOF, fine-tuned on hMOF-100 | this work | release asset; selected cells in `panels/hmof_test_cells.json` |
| Fair-MOF: 58,222 / 7,265 / 7,245 structures; hFair-MOF: 1,855,075 | this work, from the CSD MOF subset | private |

`src/mofsolver/evaluation/metrics/structure/validity_thresholds.json` contains the quantiles reported in Appendix B of the thesis, measured on the Fair-MOF training structures.

## Fair-MOF

`MOFSOLVER_DATASET=fairmof` selects the dataset in every module. Two versions of the records are used. The final version, `fairmof/records`, is used by the
evaluation and the lattice stage. The version preceding the last de-duplication, `fairmof/records_before_last_dedup`, was used to train Topology MiDi and defines
the indices of its caches. The benchmark panel excludes every crystal contained in the training split of the latter.
