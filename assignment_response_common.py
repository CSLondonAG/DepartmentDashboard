"""Common assignment-response attribution for both dashboards.

Native Salesforce timings are safe only for a session with one accepted
human assignment. Conversation-verified rows take precedence. Unknown
assignments never become no-reply events merely because an export is stale.
"""
import pandas as pd


def parse_messaging_datetimes(values):
    """Parse ISO year-first dates separately from UK day-first Salesforce dates."""
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return values
    text = values.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}(?:[ T]|$)", na=False)
    uk_dates = pd.to_datetime(text.where(~iso), format="mixed", dayfirst=True, errors="coerce")
    iso_dates = pd.to_datetime(text.where(iso), format="ISO8601", errors="coerce")
    return uk_dates.where(~iso, iso_dates)


def classify_assignment_responses(work, metrics=None, assignments=None, verified=None):
    columns = ["Messaging Session Name", "Accept Date", "User: Full Name",
               "Agent Work ID", "Response Status", "Response Seconds", "Response Source"]
    required = {"Messaging Session Name", "Accept Date", "User: Full Name"}
    if work is None or not required.issubset(work.columns):
        return pd.DataFrame(columns=columns)
    data = work.copy()
    data["Accept Date"] = parse_messaging_datetimes(data["Accept Date"])
    data["Messaging Session Name"] = data["Messaging Session Name"].astype("string").str.strip()
    data["User: Full Name"] = data["User: Full Name"].astype("string").str.strip()
    names = data["User: Full Name"].str.casefold()
    data = data.loc[data["Accept Date"].notna() & names.notna() & names.ne("")
                    & names.ne("automated process") & data["Messaging Session Name"].notna()
                    & data["Messaging Session Name"].ne("")].copy()
    if "Agent Work ID" not in data:
        data["Agent Work ID"] = pd.NA
    data["_id"] = data["Agent Work ID"].astype("string").str.strip().str[:15]
    data["Response Status"] = "unassessed"
    data["Response Seconds"] = float("nan")
    data["Response Source"] = "unassessed"
    if data.empty:
        return data[columns]
    counts = data.groupby("Messaging Session Name")["Accept Date"].transform("size")
    valid_id = data["_id"].notna() & data["_id"].ne("") & ~data["_id"].duplicated(keep=False)

    def match_export(export, legacy=False):
        required_export = {"Agent Work ID", "Messaging Session Name", "First Response Seconds"}
        if not legacy:
            required_export.add("Response Status")
        if export is None or not required_export.issubset(export.columns):
            return pd.Series(False, index=data.index), pd.Series(False, index=data.index)
        d = export.copy()
        d["_id"] = d["Agent Work ID"].astype("string").str.strip().str[:15]
        d = d.loc[d["_id"].notna() & d["_id"].ne("")]
        present = data["_id"].isin(d["_id"])
        d = d.loc[~d["_id"].duplicated(keep=False)].set_index("_id")
        matched = valid_id & data["_id"].map(d["Messaging Session Name"].astype("string").str.strip()).eq(data["Messaging Session Name"]).fillna(False)
        seconds = pd.to_numeric(data["_id"].map(d["First Response Seconds"]), errors="coerce")
        valid_seconds = seconds.ge(0) & seconds.lt(float("inf"))
        if legacy:
            matched &= data["Response Source"].eq("unassessed")
            replied = matched & valid_seconds
            no_reply = pd.Series(False, index=data.index)
        else:
            status = data["_id"].map(d["Response Status"])
            replied = matched & status.eq("responded") & valid_seconds
            no_reply = matched & status.eq("no_recorded_reply")
        data.loc[replied, "Response Status"] = "responded"
        data.loc[replied, "Response Seconds"] = seconds.loc[replied]
        data.loc[no_reply, "Response Status"] = "no_recorded_reply"
        data.loc[replied | no_reply, "Response Source"] = "verified_session" if legacy else "verified_assignment"
        return present, replied | no_reply

    present, _ = match_export(assignments)
    # Legacy verified rows identify the exact responding assignment, not other
    # assignments in the session. Never let legacy data override an assignment row.
    if verified is not None and "Agent Work ID" in verified.columns:
        legacy = verified.loc[~verified["Agent Work ID"].astype("string").str.strip().str[:15].isin(data.loc[present, "_id"])]
        match_export(legacy, legacy=True)

    metric_cols = {"Messaging Session Name", "Messaging Session Metric Type", "Messaging Session Metric Value"}
    if metrics is not None and metric_cols.issubset(metrics.columns):
        native = metrics.loc[metrics["Messaging Session Metric Type"].astype("string").str.strip().eq(
            "Service Rep Accept To First Response Time")].copy()
        native["Messaging Session Name"] = native["Messaging Session Name"].astype("string").str.strip()
        native["seconds"] = pd.to_numeric(native["Messaging Session Metric Value"], errors="coerce")
        # Conflicting duplicate metric values are not safe to attribute.
        grouped = native.groupby("Messaging Session Name")["seconds"]
        values = grouped.first().where(grouped.nunique().eq(1))
        seconds = data["Messaging Session Name"].map(values)
        use_native = (counts.eq(1) & ~present & data["Response Source"].eq("unassessed")
                      & seconds.gt(0) & seconds.lt(float("inf")))
        data.loc[use_native, "Response Status"] = "responded"
        data.loc[use_native, "Response Seconds"] = seconds.loc[use_native]
        data.loc[use_native, "Response Source"] = "native"
    return data[columns]
