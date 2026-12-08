# featurise.py
"""Features of the records for the lattice stage, in three stages: the reflections and linkers of every record (raw
shards), the table of linker conformers, and the assembled caches stick/ and lig/.

    python -m mofsolver.cli.features.featurise records --set hmof --split train|val|test
    python -m mofsolver.cli.features.featurise table --sets hmof
    python -m mofsolver.cli.features.featurise assemble
"""

import argparse
import os

from mofsolver.models.reflection_transformer.data.feature_assembly import assemble
from mofsolver.models.reflection_transformer.data.feature_shards import SHARD, SOURCES, write_shards
from mofsolver.models.reflection_transformer.data.linker_table_builder import SET_ORDER, build_table


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["records", "table", "assemble"])
    parser.add_argument("--set", choices=list(SOURCES))
    parser.add_argument("--split")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--sets", default="", help="table: comma-separated sets (default: all)")
    parser.add_argument("--shard-size", type=int, default=SHARD, help="records: records per raw shard")
    parser.add_argument("--max-shards", type=int, default=None, help="records: the first shards only (smoke tests)")
    arguments = parser.parse_args()
    if arguments.stage == "records":
        write_shards(arguments.set, arguments.split, arguments.workers, arguments.max_shards, arguments.shard_size)
    elif arguments.stage == "table":
        build_table(arguments.sets.split(",") if arguments.sets else list(SET_ORDER), arguments.workers)
    else:
        assemble()


if __name__ == "__main__":
    main()
