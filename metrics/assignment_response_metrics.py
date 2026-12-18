"""Department response timing across individual human assignments."""
from dataclasses import dataclass

import pandas as pd
from assignment_response_common import classify_assignment_responses


@dataclass(frozen=True)
class AssignmentResponseSummary:
    accepted: int = 0
    within: int = 0
    timed: int = 0
    no_reply: int = 0
    unverified: int = 0
    native: int = 0
    verified: int = 0

    @property
    def percentage(self):
        return self.within / self.timed * 100 if self.timed else None


def assignment_response_summary(work, verified, metrics=None, full_work=None, legacy=None):
    """Use the same acceptance-date cohort and attribution as the Agent Dashboard."""
    data = classify_assignment_responses(work if full_work is None else full_work,
                                         metrics, verified, legacy)
    if full_work is not None:
        # Select using the original work IDs; full history is needed to detect transfers.
        ids = work["Agent Work ID"].astype("string").str.strip().str[:15]
        data = data.loc[data["Agent Work ID"].astype("string").str.strip().str[:15].isin(ids)]
    timed = data["Response Status"].eq("responded")
    no_reply = data["Response Status"].eq("no_recorded_reply")
    return AssignmentResponseSummary(
        len(data), int((timed & data["Response Seconds"].le(60)).sum()),
        int(timed.sum()), int(no_reply.sum()), int(data["Response Status"].eq("unassessed").sum()),
        int(data["Response Source"].eq("native").sum()),
        int(data["Response Source"].isin(["verified_assignment", "verified_session"]).sum()))
