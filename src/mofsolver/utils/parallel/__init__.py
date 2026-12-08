# __init__.py
"""Worker processes with time limits.

    bounded_workers   [function(x) for x in items] on forked processes with a time limit per call
    relaxation_pool   Restrained relaxation of many structures by several processes of the MACE environment on one ...
    time_limit        Wall-clock limit of a block of code in the main thread of a process (SIGALRM)
    time_limit_error  Raised when a TimeLimit expires
    worker_pool       Spawned worker processes whose results arrive within a time limit, so that a terminated or ...
"""
