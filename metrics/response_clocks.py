"""Email and Messaging response-clock diagnostics."""

import pandas as pd

from metrics.service_attainment import MESSAGING_RESPONSE_COL, business_hours_between


def email_elapsed_diagnostic(opened: pd.Series, completed: pd.Series, elapsed: pd.Series):
    """Fill missing elapsed hours and compare values using the business calendar."""
    derived = business_hours_between(opened, completed)
    fillable = elapsed.isna() & derived.notna() & (completed >= opened)
    filled = elapsed.where(~fillable, derived)
    disagrees = elapsed.notna() & derived.notna() & ((elapsed - derived).abs() > 0.5)
    return filled, disagrees


def messaging_first_response_times(sessions: pd.DataFrame) -> pd.Series:
    """Measurable seconds from agent acceptance to the first agent response."""
    if MESSAGING_RESPONSE_COL not in sessions.columns:
        return pd.Series(dtype="float64")
    values = pd.to_numeric(sessions[MESSAGING_RESPONSE_COL], errors="coerce")
    verified = sessions.get("Verified Response", pd.Series(False, index=sessions.index)).fillna(False).astype(bool)
    return values[(values > 0) | (verified & values.eq(0))]
