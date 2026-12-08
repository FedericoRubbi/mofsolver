# batch_budget.py
"""Batches per epoch of the Fair-MOF training split under edge-budget batching.

    python -m mofsolver.cli.baselines.batch_budget <budget> <batch>
"""

import sys

from mofsolver.baselines.training_set import training_atoms
from mofsolver.models.training.budget import BudgetBatchSampler

if __name__ == "__main__":
    print(len(BudgetBatchSampler(training_atoms(), int(sys.argv[2]), int(sys.argv[1]))))
