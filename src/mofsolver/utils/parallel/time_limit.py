# time_limit.py
"""Wall-clock limit of a block of code in the main thread of a process (SIGALRM)."""

import signal
from types import FrameType, TracebackType

from .time_limit_error import TimeLimitError


class TimeLimit:
    """with TimeLimit(600): ...  raises TimeLimitError after 600 s; the previous handler is restored on exit. Code in
    C extensions that does not return to Python (some RDKit calls) is not interrupted."""

    def __init__(self, seconds: int) -> None:
        self.seconds = seconds

    def __enter__(self) -> "TimeLimit":
        self.previous = signal.signal(signal.SIGALRM, self._expire)
        signal.alarm(self.seconds)
        return self

    def __exit__(self, kind: type | None, value: BaseException | None, traceback: TracebackType | None) -> None:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, self.previous)

    @staticmethod
    def _expire(signum: int, frame: FrameType | None) -> None:
        raise TimeLimitError()
