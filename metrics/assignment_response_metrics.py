"""Department response timing across individual human assignments."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AssignmentResponseSummary:
    accepted: int = 0
    within: int = 0
    timed: int = 0
    no_reply: int = 0
    unverified: int = 0

    @property
    def percentage(self):
        return self.within / self.timed * 100 if self.timed else None


def assignment_response_summary(work, verified):
    required = {"Agent Work ID", "Messaging Session Name", "User: Full Name", "Accept Date"}
    if work is None or not required.issubset(work.columns):
        return AssignmentResponseSummary()
    data = work.copy()
    names = data["User: Full Name"].astype("string").str.strip().str.casefold()
    data = data[data["Accept Date"].notna() & names.notna() & names.ne("") & names.ne("automated process")].copy()
    data["_id"] = data["Agent Work ID"].astype("string").str.strip().str[:15]
    data = data[data["_id"].notna() & data["_id"].ne("")].drop_duplicates("_id")
    accepted = len(data)
    cols = {"Agent Work ID", "Messaging Session Name", "Response Status", "First Response Seconds"}
    if verified is None or not cols.issubset(verified.columns):
        return AssignmentResponseSummary(accepted=accepted, unverified=accepted)
    v = verified.copy()
    v["_id"] = v["Agent Work ID"].astype("string").str.strip().str[:15]
    v = v.loc[~v["_id"].duplicated(keep=False)]
    joined = data.merge(v[["_id", "Messaging Session Name", "Response Status", "First Response Seconds"]],
                        on=["_id", "Messaging Session Name"], how="left")
    secs = pd.to_numeric(joined["First Response Seconds"], errors="coerce")
    timed = joined["Response Status"].eq("responded") & secs.notna() & np.isfinite(secs) & (secs >= 0)
    no_reply = joined["Response Status"].eq("no_recorded_reply")
    return AssignmentResponseSummary(accepted, int((timed & (secs <= 60)).sum()), int(timed.sum()),
                                     int(no_reply.sum()), int(accepted - timed.sum() - no_reply.sum()))
