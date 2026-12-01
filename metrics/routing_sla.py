"""Department-level Messaging routing speed target."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SPEED_TO_ANSWER_TARGET_SECONDS = 300


@dataclass(frozen=True)
class RoutingSLA:
    within: int = 0
    measurable: int = 0
    unmeasurable: int = 0
    available: bool = True

    @property
    def percentage(self):
        return self.within / self.measurable * 100 if self.measurable else None


def speed_to_answer_sla(work: pd.DataFrame) -> RoutingSLA:
    """Count human accepted Agent Work attempts within five minutes of request."""
    required = {"User: Full Name", "Accept Date", "Speed To Answer"}
    if work is None or not required.issubset(work.columns):
        return RoutingSLA(available=False)
    names = work["User: Full Name"].astype("string").str.strip().str.casefold()
    accepted = pd.to_datetime(work["Accept Date"], errors="coerce", format="mixed", dayfirst=True).notna()
    humans = names.notna() & names.ne("") & names.ne("automated process")
    speed = pd.to_numeric(work.loc[accepted & humans, "Speed To Answer"], errors="coerce")
    valid = speed.notna() & np.isfinite(speed) & (speed >= 0)
    return RoutingSLA(within=int((speed[valid] <= SPEED_TO_ANSWER_TARGET_SECONDS).sum()),
                      measurable=int(valid.sum()), unmeasurable=int((~valid).sum()))
