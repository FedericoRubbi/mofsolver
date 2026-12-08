# embed.py
"""Xrd2MOF step 1, the CLIP feature embedding of the prepared targets, on the CPU without the Trainer of Lightning 1.x:
the test pass of pretrained_model/cal_feature_embedding.py (released best_model_epoch=172.ckpt, seed 512). The label
of the prepared data (data/<label>/dataset.pt of third_party/xrd2mof/src) is read from X2M_LABEL.

    X2M_LABEL=bench_hmof_test python -m mofsolver.cli.baselines.xrd2mof.embed
"""

import os
import re
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from mofsolver import paths

SOURCE = Path(f"{paths.HOME}/third_party/xrd2mof/src")
MODEL = SOURCE / "pretrained_model"
CHECKPOINT = MODEL / "backupmodel/best_model_epoch=172.ckpt"
SEED = 512


def main() -> None:
    sys.path.insert(0, str(MODEL))
    from model.datamodel import CLIPDataModule
    from model.model import CLIPModule
    from pytorch_lightning import seed_everything

    seed_everything(SEED)
    label = os.environ["X2M_LABEL"]
    config = OmegaConf.load(MODEL / "conf/config.yaml")
    config.raw_path, config.device, config.num_workers = str(SOURCE), "cpu", 0
    config.feature_extract_data = str(SOURCE / f"data/{label}/dataset.pt")  # the test split of the data module
    out = SOURCE / f"data/feature_extract_{label}"
    out.mkdir(exist_ok=True)
    model = CLIPModule.load_from_checkpoint(str(CHECKPOINT), map_location="cpu", strict=True).eval()
    model.model.cfg.device = "cpu"
    data = CLIPDataModule(config)
    data.setup(stage="test")
    embeddings = []
    with torch.no_grad():
        for batch in data.test_dataloader():
            names, _, features = model.sample(batch)
            embeddings += [
                {"mof_id": re.sub(r"_\d+$", "", name), "feature_embedding": feature.cpu().numpy()}
                for name, feature in zip(names, features, strict=False)
            ]
    torch.save(embeddings, out / "dataset_emb.pt")
    print(len(embeddings), "embeddings")


if __name__ == "__main__":
    main()
