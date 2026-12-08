# Compared methods

The compared methods are not redistributed. Each directory contains the patch applied to a pinned upstream version, which is cloned into
`third_party/<name>/src` as shown below.

| Method | Upstream | Version | Changes |
|---|---|---|---|
| XtalNet (GPL-3) | github.com/dptech-corp/XtalNet | `abb0583` | `xtalnet.patch`: `data.pretrained` is read in the first stage (one line); batching and compatibility patches in `mofsolver.baselines.xtalnet.compatibility`, applied by `mofsolver.cli.baselines.xtalnet.run` |
| XRDSol (MIT) | github.com/ai4mat-zhu/XRDSol | `b2144df` | `xrdsol.patch`: the pattern enters the node features before message passing (`model/decoder=cspnet_cond`), nearest-neighbour graph, dataset class, atom-budget batches, training fixes |
| Xrd2MOF (MIT) | github.com/PKUsam2023/Xrd2Mof | `eed1254` | `xrd2mof.patch`: renamed pymatgen attribute, building-block space loaded once, names read by the two-linker route |
| deCIFer (MIT) | github.com/FrederikLizakJohansen/deCIFer | `5b22c01` | `decifer.patch`: attention maps not stored, independent repeated samples, augmentation on the GPU |
| PXRDGen (MIT) | Code Ocean capsule 7727770 | as downloaded | `PROJECT_ROOT` in `CL/main.py` and `xrd2struc/main.py` set to this directory; remaining changes in `mofsolver.baselines.pxrdgen.compatibility`, applied by `mofsolver.cli.baselines.pxrdgen.run` |

```bash
cd third_party
git clone https://github.com/dptech-corp/XtalNet xtalnet/src                 && git -C xtalnet/src checkout abb0583 && git -C xtalnet/src apply ../xtalnet.patch
git clone https://github.com/ai4mat-zhu/XRDSol xrdsol/src                    && git -C xrdsol/src checkout b2144df  && git -C xrdsol/src apply ../xrdsol.patch && cp xrdsol/hmof100.yaml xrdsol/src/conf/data/
git clone https://github.com/PKUsam2023/Xrd2Mof xrd2mof/src                  && git -C xrd2mof/src checkout eed1254 && git -C xrd2mof/src apply ../xrd2mof.patch
git clone https://github.com/FrederikLizakJohansen/deCIFer decifer/src       && git -C decifer/src checkout 5b22c01 && git -C decifer/src apply ../decifer.patch
# PXRDGen: unpack code/CL and code/xrd2struc of the capsule into pxrdgen/src and set PROJECT_ROOT
```

The steps for hMOF-100 are listed below; programs are named relative to `mofsolver.cli.baselines`. They require the records
(`scripts/hmof/02_prepare.sh`) and produce a candidate file for
`scripts/07_evaluate.sh hmof <method>`.

| Method | Steps |
|---|---|
| `xtalnet` | released hMOF-100 checkpoints: `mofsolver.cli.baselines.xtalnet.sample_released`, then `candidates_released`. Retraining (Fair-MOF): `scripts/baselines/xtalnet_train.sh`, `sample_panel`, `candidates_panel` |
| `xrdsol`, `xrdsol_true` | `xrdsol.prepare`, `xrdsol.panels`, `scripts/baselines/xrdsol_train.sh hmof100`, `xrdsol.sample`, `xrdsol.candidates` |
| `xrd2mof` | released weights: `xrd2mof.inputs`, `scripts/baselines/xrd2mof.sh bench_hmof_test`, `xrd2mof.candidates` |
| `decifer` | `decifer.export`, `scripts/baselines/decifer_prepare.sh hmof`, `decifer.fit_context`, `scripts/baselines/decifer_finetune.sh hmof 10`, released `bin/evaluate.py` with `--num-reps 10 --add-composition --condition --max-new-tokens 3076`, `decifer.candidates` |
| `pxrdgen` | `pxrdgen.prepare`, `scripts/baselines/pxrdgen.sh hmof` |

The wrappers were run on small inputs, except the training entry points (`xtalnet.run`, `pxrdgen.run`), `xrdsol.sample` and `xrd2mof.embed`; the fully connected edges of the patched XtalNet and PXRDGen equal those of the released code. The compared methods were neither retrained nor sampled in full with this repository.
