# precision.py
"""Mixed precision of the models trained and sampled on the GPU."""

import torch

BF16 = {"device_type": "cuda", "dtype": torch.bfloat16}  # torch.autocast arguments
