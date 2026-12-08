# Fair-MOF: differences from hMOF-100

Access to the private data is required. The construction of Fair-MOF and hFair-MOF is maintained in a separate repository.

**MOFSolver.** The programs are those run by `scripts/hmof/`, with `MOFSOLVER_DATASET=fairmof` and the following differences:

* bonds are not subjected to monovalent cleaning, and `mofsolver.cli.features.fix_smiles` is not applied;
* the lattice stage is pretrained (`mofsolver.cli.train.reflection_transformer --train-set hfairmof --epochs 75`, then `--train-set hfairmof31 --epochs 40`; diffusion models
  150,000 steps on the first round, 600,000 on the full corpus) and fine-tuned (600 epochs; 120,000 steps);
* the selected cell is expanded to the conventional cell of its Bravais lattice (`conv` in the output of `mofsolver.cli.predict.lattice.select_cells`);
* the edit time t* is 0.4.

**Ablation (joint and sequential generation).** `mofsolver.cli.train.sequential_model`, `mofsolver.cli.predict.structure.sample_connectivity --model sequential|joint`,
`mofsolver.cli.predict.structure.place --connectivity
reference|<npz> --init random|<npz> --mace-top 8` with `MOFSOLVER_POTENTIAL=mace-mp-0`, then `mofsolver.cli.report.ablation_table`.
