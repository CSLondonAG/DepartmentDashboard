"""Apply the optional manual Salesforce response-time export."""
import numpy as np
import pandas as pd


def apply_verified_responses(sessions, verified):
    out = sessions.copy()
    out["Verified Response"] = False
    field = "Service Rep Accept To First Response Time"
    required = {"Messaging Session Name", "Messaging Session ID", "First Response Seconds"}
    if verified is None or verified.empty or not required.issubset(verified.columns):
        return out
    if not {"Messaging Session Name", "Messaging Session ID"}.issubset(out.columns):
        return out
    v = verified.copy()
    v = v.loc[~v["Messaging Session Name"].duplicated(keep=False)]
    v["First Response Seconds"] = pd.to_numeric(v["First Response Seconds"], errors="coerce")
    v = v[v["First Response Seconds"].notna() & np.isfinite(v["First Response Seconds"]) & (v["First Response Seconds"] >= 0)]
    v = v.set_index("Messaging Session Name")
    names = out["Messaging Session Name"]
    ids = names.map(v["Messaging Session ID"]).astype("string").str[:15]
    values = names.map(v["First Response Seconds"])
    valid = ids.notna() & ids.eq(out["Messaging Session ID"].astype("string").str[:15]) & values.notna()
    if field not in out.columns:
        out[field] = np.nan
    else:
        out[field] = pd.to_numeric(out[field], errors="coerce").astype(float)
    out.loc[valid, field] = values[valid]
    out.loc[valid, "Verified Response"] = True
    return out
