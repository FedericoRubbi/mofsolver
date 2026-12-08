# build_embeddings.py
"""Frozen embeddings of every linker type of the registries.

python -m mofsolver.cli.features.build_embeddings --encoder encoder.pt --registries a.json,b.json \\
    --conformers conformers.npz
--out embeddings.npz
"""

import argparse
import json

import torch

from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.models.linker_encoder.checkpoint import EncoderCheckpoint
from mofsolver.models.linker_encoder.embedding_writer import EmbeddingWriter
from mofsolver.models.linker_encoder.geometry_encoder import GeometryEncoder
from mofsolver.models.linker_encoder.graph_encoder import GraphEncoder
from mofsolver.models.linker_encoder.training.linker_dataset import LinkerDataset


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--random", action="store_true", help="randomly initialised encoder (control)")
    parser.add_argument("--registries", required=True)
    parser.add_argument("--conformers", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    registry = LinkerRegistry.load_merged(args.registries.split(","))
    conformers = ConformerTable.load([path for path in args.conformers.split(",") if path])
    graph_encoder, geometry_encoder = GraphEncoder().to(args.device), GeometryEncoder().to(args.device)
    if not args.random:
        EncoderCheckpoint(graph_encoder, geometry_encoder).load(args.encoder, device=args.device)
    torch.manual_seed(0)
    writer = EmbeddingWriter(graph_encoder, geometry_encoder, device=args.device)
    print(json.dumps(writer.write(LinkerDataset(registry, {}, conformers), args.out)))


if __name__ == "__main__":
    main()
