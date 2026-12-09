from dataclasses import dataclass, replace

import pandas as pd


PLAYBACK_INTERVALS = {1: 2.0, 5: 0.4, 20: 0.1}


@dataclass(frozen=True)
class ReplayState:
    cursor: int = 0
    speed: int = 1
    next_step_at: float | None = None

    @property
    def running(self) -> bool:
        return self.next_step_at is not None

    @property
    def interval(self) -> float:
        return PLAYBACK_INTERVALS[self.speed]

    def start(self, total: int, now: float) -> "ReplayState":
        if self.running or self.cursor + 1 >= total:
            return self
        return replace(self, next_step_at=now + self.interval)

    def pause(self) -> "ReplayState":
        return replace(self, next_step_at=None)

    def reset(self) -> "ReplayState":
        return replace(self, cursor=0, next_step_at=None)

    def seek(self, cursor: int, total: int) -> "ReplayState":
        return replace(self, cursor=max(0, min(cursor, total - 1)), next_step_at=None)

    def with_speed(self, speed: int, now: float) -> "ReplayState":
        if speed == self.speed:
            return self
        interval = PLAYBACK_INTERVALS[speed]
        deadline = now + interval if self.running else None
        return replace(self, speed=speed, next_step_at=deadline)

    def advance(self, total: int, now: float) -> "ReplayState":
        if self.next_step_at is None or now < self.next_step_at:
            return self
        if self.cursor + 1 >= total:
            return self.pause()
        cursor = self.cursor + 1
        # A delayed render advances one observation. It never skips to catch up.
        deadline = max(now, self.next_step_at + self.interval)
        return replace(self, cursor=cursor, next_step_at=deadline if cursor + 1 < total else None)


def visible_measurements(measurements: pd.DataFrame, state: ReplayState) -> pd.DataFrame:
    """Return the chronological prefix through the current observation."""
    return measurements.iloc[: state.cursor + 1].copy()
