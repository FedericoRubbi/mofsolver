# __init__.py
"""Training helpers: schedules, moving averages, precision and batch samplers.

    budget                      Edge-budget batching for models on fully connected graphs
    exponential_moving_average  Exponential moving average of the weights of a model, kept in a frozen copy
    legacy_names                Parameter names of version 1.0.0 checkpoints mapped to the current ones by ordered ...
    precision                   Mixed precision of the models trained and sampled on the GPU
    size_bucket_sampler         Endless random batches of linker types of similar size under a budget on the number ...
    warmup_cosine_schedule      Learning rate with linear warm-up and cosine decay to a floor
"""
