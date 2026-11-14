"""Progress and timing of a run: a progress line on stderr every few minutes, a summary, and stats for the run info."""
import datetime
import sys
import time
from typing import Optional


class Progress:
    INTERVAL = 300   # seconds between progress lines

    def __init__(self, total: Optional[int] = None, already_done: int = 0, stream=sys.stderr):
        self.total, self.already_done, self.stream = total, already_done, stream
        self.done = 0   # in this session
        self.started = datetime.datetime.now()
        self._start = self._last = time.monotonic()

    def update(self, n: int = 1):
        self.done += n
        if time.monotonic() - self._last >= self.INTERVAL:
            self._last = time.monotonic()
            print(self.line(), file=self.stream, flush=True)

    def line(self) -> str:
        done = self.already_done + self.done
        text = f'{done}' + (f'/{self.total}' if self.total else '') + f' items, {self.rate():.2f} items/s'
        if self.total and self.rate() > 0 and done < self.total:
            text += f', ~{_duration((self.total - done) / self.rate())} to go'
        return text

    def summary(self, stopped=False) -> str:
        return (f'{"Stopped" if stopped else "Done"}: {self.done} items in {_duration(self.seconds())} '
                f'({self.rate():.2f} items/s)' + (f'; {self.already_done + self.done} in total' if self.already_done else ''))

    def stats(self) -> dict:
        return {'started': self.started.isoformat(timespec='seconds'),
                'finished': datetime.datetime.now().isoformat(timespec='seconds'),
                'items': self.done, 'seconds': round(self.seconds(), 1), 'items_per_second': round(self.rate(), 3)}

    def seconds(self) -> float:
        return time.monotonic() - self._start

    def rate(self) -> float:
        return self.done / self.seconds() if self.seconds() > 0 else 0.0


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    if days:
        return f'{days}d{hours:02d}h'
    if hours:
        return f'{hours}h{minutes:02d}m'
    return f'{minutes}m{seconds:02d}s'
