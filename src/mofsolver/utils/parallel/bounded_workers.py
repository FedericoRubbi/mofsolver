# bounded_workers.py
"""[function(x) for x in items] on forked processes with a time limit per call. A call that exceeds it, or a worker
that dies, yields on_timeout(x) and the worker is replaced: RDKit's ETKDG may run for hours on a large fused SMILES and
does not return to Python, so that neither a signal nor a multiprocessing.Pool timeout can stop it."""

import multiprocessing
import time
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection, wait

POLL = 1.0  # s


def serve(connection: Connection, function: Callable) -> None:
    while (item := connection.recv()) is not None:
        connection.send(function(item))


class BoundedWorkers:
    def __init__(self, function: Callable, workers: int, limit: float, on_timeout: Callable) -> None:
        self.function, self.workers, self.limit, self.on_timeout = function, workers, limit, on_timeout
        self.context = multiprocessing.get_context("fork")

    def spawn(self) -> tuple[multiprocessing.Process, Connection]:
        mine, theirs = self.context.Pipe()
        process = self.context.Process(target=serve, args=(theirs, self.function), daemon=True)
        process.start()
        return process, mine

    def map(self, items: Sequence) -> tuple[list, int]:
        """(results in input order, number of calls stopped at the limit)."""
        out, todo, busy, stopped = [None] * len(items), list(range(len(items)))[::-1], {}, 0
        pool = [self.spawn() for _ in range(self.workers)]
        free = list(range(self.workers))
        while todo or busy:
            while todo and free:
                worker, item = free.pop(), todo.pop()
                pool[worker][1].send(items[item])
                busy[worker] = (item, time.time())
            ready = wait([pool[worker][1] for worker in busy], timeout=POLL)
            for worker in list(busy):
                item, started = busy[worker]
                if pool[worker][1] in ready:
                    try:
                        out[item] = pool[worker][1].recv()
                    except EOFError:  # the worker died
                        out[item] = self.on_timeout(items[item])
                        pool[worker][0].kill()
                        pool[worker] = self.spawn()
                elif time.time() - started > self.limit:
                    pool[worker][0].kill()
                    pool[worker][0].join()
                    pool[worker] = self.spawn()
                    out[item], stopped = self.on_timeout(items[item]), stopped + 1
                else:
                    continue
                del busy[worker]
                free.append(worker)
        for process, connection in pool:
            connection.send(None)
            process.join(timeout=5)
        return out, stopped
