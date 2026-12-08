# embedding_writer.py
"""Frozen embeddings of every linker type, as Topology MiDi reads them (thesis, Section 'Topology MiDi')."""

from pathlib import Path

import numpy as np
import torch

from mofsolver.models.linker_encoder.training.linker_dataset import LinkerDataset

from .geometry_encoder import GeometryEncoder
from .graph_encoder import GraphEncoder
from .linker_features import DESCRIPTOR_DIM

GRAPH_DIM, GEOMETRY_DIM, GRAPH_ATOM_DIM, GEOMETRY_ATOM_DIM, MAX_CONFORMERS = 256, 256, 256, 128, 8
MAX_BATCH, PAIR_BUDGET = 64, 200_000
CANDIDATE_DIM = GRAPH_ATOM_DIM + GEOMETRY_ATOM_DIM


class EmbeddingWriter:
    """Per type, sorted by size: h2d [256] graph embedding, desc [22], g [8, 256] geometry embeddings of up to eight
    conformers, n_conf, K, and the candidate features [u_c ; mean over conformers of v_c] [384] stacked over all types
    (rows cand_offset .. cand_offset + K - 1)."""

    def __init__(self, graph_encoder: GraphEncoder, geometry_encoder: GeometryEncoder, device: str = "cuda") -> None:
        self.graph_encoder = graph_encoder.eval()
        self.geometry_encoder = geometry_encoder.eval()
        self.device = device

    @torch.no_grad()
    def write(self, dataset: LinkerDataset, path: str | Path) -> dict:
        ids = sorted(dataset.ids, key=lambda identity: dataset.n_heavy[identity])
        n_types = len(ids)
        graph = np.zeros((n_types, GRAPH_DIM), np.float16)
        descriptors = np.zeros((n_types, DESCRIPTOR_DIM), np.float32)
        geometry = np.zeros((n_types, MAX_CONFORMERS, GEOMETRY_DIM), np.float16)
        n_conformers, channels, offsets = (np.zeros(n_types, np.int64) for _ in range(3))
        candidate_features = []
        rng = np.random.default_rng(0)
        row, offset = 0, 0
        for chunk in dataset.sorted_chunks(ids, MAX_BATCH, 1, PAIR_BUDGET):
            batch = dataset.batch(chunk, rng, mode="conformer", device=self.device)
            graph_atoms, graph_embedding = self.graph_encoder(
                batch.categorical, batch.adjacency, batch.mask, batch.descriptors
            )
            for k, identity in enumerate(chunk):
                features = dataset.features(identity)
                n, candidates = len(features.atomic_numbers), features.candidate_rows
                graph[row] = graph_embedding[k].cpu().numpy()
                descriptors[row] = features.descriptors
                channels[row] = dataset.registry.types[identity]["K"]
                offsets[row] = offset
                geometry_atoms = np.zeros((n, GEOMETRY_ATOM_DIM), np.float32)
                conformers = dataset.conformers.coordinates(identity)
                if conformers is not None:
                    views = torch.from_numpy(np.asarray(conformers[:MAX_CONFORMERS], np.float32)).to(self.device)
                    views = views - views.mean(1, keepdim=True)  # [C, n, 3]
                    c = len(views)
                    atoms, embedding = self.geometry_encoder(
                        batch.atomic_numbers[k : k + 1, :n].expand(c, -1),
                        views,
                        batch.mask[k : k + 1, :n].expand(c, -1),
                        batch.candidates[k : k + 1, :n].expand(c, -1),
                    )
                    geometry[row, :c] = embedding.cpu().numpy()
                    n_conformers[row] = c
                    geometry_atoms = atoms.mean(0).cpu().numpy()  # [n, 128]
                graph_atoms_k = graph_atoms[k, :n].cpu().numpy()  # [n, 256]
                candidate_features.append(
                    np.concatenate([graph_atoms_k[candidates], geometry_atoms[candidates]], -1).astype(np.float16)
                    if len(candidates)
                    else np.zeros((0, CANDIDATE_DIM), np.float16)
                )
                offset += len(candidates)
                row += 1
        stacked = np.concatenate(candidate_features) if candidate_features else np.zeros((0, CANDIDATE_DIM), np.float16)
        np.savez(
            path,
            ids=np.asarray(ids),
            h2d=graph,
            desc=descriptors,
            g=geometry,
            n_conf=n_conformers,
            K=channels,
            cand_offset=offsets,
            cand=stacked,
        )
        return dict(types=n_types, with_conformers=int((n_conformers > 0).sum()), candidates=int(len(stacked)))
