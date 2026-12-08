# sampling.py
"""Sampling of a pair of XtalNet models (CCSG generates, CPCP scores every draw by the cosine similarity of the
structure and pattern features) and the dump of the draws, rewritten after every batch so that an interrupted run
leaves a complete file. Locations: XN_CODE, XN_CKPTS, XN_DATA, XN_HPARAMS."""

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mofsolver import paths

XTALNET = Path(os.environ.get("XN_CODE", f"{paths.HOME}/third_party/xtalnet/src"))
CKPTS = Path(os.environ.get("XN_CKPTS", f"{paths.WEIGHTS}/xtalnet"))
DATA = Path(os.environ.get("XN_DATA", f"{paths.DATA}/hmof/release"))
HPARAMS = Path(os.environ.get("XN_HPARAMS", f"{paths.DATA}/baselines/runs/xtalnet/zeroshot"))  # hydra copies
TEST_LMDB = {"hmof_100": DATA / "hmof_100/test.lmdb", "hmof_400": DATA / "hmof_400/test.lmdb"}
# the elements of the hMOF-400 test split (hMOF-100 is a subset by size): H C N O F Cl V Cu Zn Br Zr; others, e.g.
# Cd or S in Fair-MOF, are outside the vocabulary of the released atom-type embedding
HMOF_ELEMENTS = frozenset({1, 6, 7, 8, 9, 17, 23, 29, 30, 35, 40})
TOLERANCES = {"stol": 0.9, "ltol": 0.3, "angle_tol": 10}
os.environ.setdefault("PROJECT_ROOT", str(XTALNET))
os.environ.setdefault("HYDRA_JOBS", f"{paths.DATA}/baselines/runs/xtalnet/hydra")
os.environ.setdefault("WABDB_DIR", f"{paths.DATA}/baselines/runs/xtalnet/wandb")
sys.path[:0] = [str(XTALNET), str(XTALNET / "scripts")]

# the released checkpoints hold a pickled omegaconf DictConfig, which torch >= 2.6 refuses by default; Lightning does
# not expose the argument
_strict_load = torch.load
torch.load = lambda *args, **kwargs: _strict_load(*args, **{**kwargs, "weights_only": False})


def load_pair(ccsg: Path, ccsg_hparams: Path, cpcp: Path, cpcp_hparams: Path) -> tuple:
    from eval_utils import load_model_ckpt

    models = [
        load_model_ckpt(hparams, str(path))[0].eval().to("cuda")
        for path, hparams in ((ccsg, ccsg_hparams), (cpcp, cpcp_hparams))
    ]
    print(
        f"[load] {ccsg.name}: {sum(p.numel() for p in models[0].parameters()) / 1e6:.1f} M params; "
        f"{cpcp.name}: {sum(p.numel() for p in models[1].parameters()) / 1e6:.1f} M",
        flush=True,
    )
    return tuple(models)


def draws(batch: object, ccsg: object, cpcp: object, k: int, step_lr: float, progress: str, started: float) -> tuple:
    """(draws [(frac [N_i, 3], lattice [3, 3])] and their scores, per structure of the batch)."""
    from eval_utils import lattices_to_params_shape

    atoms = batch.num_atoms.cpu().numpy()  # [B]
    offsets = np.concatenate([[0], np.cumsum(atoms)])  # [B + 1]
    pattern_features = cpcp.inference(batch)["pxrd_feat"]  # normalised  [B, 512]
    candidates, scores = [[] for _ in atoms], [[] for _ in atoms]
    for j in range(k):
        out, _ = ccsg.sample(batch, step_lr=step_lr)
        drawn = copy.deepcopy(batch)
        drawn.frac_coords = out["frac_coords"]
        drawn.lengths, drawn.angles = lattices_to_params_shape(out["lattices"])
        atom_features = cpcp.inference(drawn)["atom_feat"]  # [B, 512]
        similarity = torch.cosine_similarity(atom_features, pattern_features, dim=-1).cpu().numpy()  # [B]
        fractional, lattices = out["frac_coords"].cpu().numpy(), out["lattices"].cpu().numpy()  # [N, 3], [B, 3, 3]
        for i in range(len(atoms)):
            candidates[i].append(
                (fractional[offsets[i] : offsets[i + 1]].astype(np.float32), lattices[i].astype(np.float32))
            )
            scores[i].append(float(similarity[i]))
        print(f"  [{progress}] sample {j + 1}/{k}  {(time.time() - started) / 60:.1f} min", flush=True)
    return candidates, scores


def batch_records(batch: object, dataset: object, candidates: list, scores: list, with_target: bool) -> list[dict]:
    from xtalnet.common.data_utils import lattice_params_to_matrix_torch

    atoms = batch.num_atoms.cpu().numpy()  # [B]
    offsets = np.concatenate([[0], np.cumsum(atoms)])  # [B + 1]
    z, fractional = batch.atom_types.cpu().numpy(), batch.frac_coords.cpu().numpy()  # [N], [N, 3]
    lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles).cpu().numpy()  # [B, 3, 3]
    records = []
    for i in range(len(atoms)):
        stored = dataset.cached_data[int(batch.idx[i])]
        record = {"idx": int(batch.idx[i])} | ({"target": int(stored["id"])} if with_target else {})
        atoms_of = slice(offsets[i], offsets[i + 1])
        record |= {"filename": stored.get("filename"), "z": z[atoms_of].astype(np.int64)}
        record |= {"true": (fractional[atoms_of].astype(np.float32), lattices[i].astype(np.float32))}
        records.append(
            record | {"cands": candidates[i], "cpcp": scores[i], "rms": None, "rms_strict": None, "stratum": None}
        )
    return records


def save_dump(header: dict, extra: dict, records: list, started: float, partial: bool, destination: Path) -> None:
    """The dump: header (format, arm, checkpoints, data path, split), the number of records, extra fields (k first),
    the tolerances of the comparison, the sampling time and the records; replaced atomically."""
    blob = header | {"n": len(records)} | extra
    blob |= {
        "tolerances": TOLERANCES,
        "sampling_minutes": (time.time() - started) / 60,
        "partial": partial,
        "records": records,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(blob, temporary)
    os.replace(temporary, destination)
    print(
        f"wrote {destination} ({len(records)} structures x {extra['k']} candidates, {(time.time() - started) / 60:.1f} "
        f"min{', partial' if partial else ''})",
        flush=True,
    )


def sample_all(loader: object, dataset: object, models: tuple, settings: dict, total: int, save: object) -> None:
    """Every batch of the loader sampled, with the dump saved after each."""
    records, started, seen = [], time.time(), 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to("cuda")
            count = int(batch.num_atoms.shape[0])
            candidates, scores = draws(
                batch, *models, settings["k"], settings["step_lr"], f"{seen + count}/{total}", started
            )
            records += batch_records(batch, dataset, candidates, scores, settings["with_target"])
            seen += count
            save(records, started, seen < total)
    save(records, started, False)
