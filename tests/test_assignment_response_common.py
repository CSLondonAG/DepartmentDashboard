from datetime import date
import pandas as pd
from assignment_response_common import classify_assignment_responses


def test_native_and_verified_partition():
    work = pd.DataFrame([
        {"Agent Work ID": "A", "Messaging Session Name": "S1", "User: Full Name": "A", "Accept Date": "2026-12-07 10:00"},
        {"Agent Work ID": "B", "Messaging Session Name": "S2", "User: Full Name": "A", "Accept Date": "2026-12-07 10:00"},
        {"Agent Work ID": "C", "Messaging Session Name": "S2", "User: Full Name": "B", "Accept Date": "2026-12-07 11:00"},
        {"Agent Work ID": "D", "Messaging Session Name": "S3", "User: Full Name": "B", "Accept Date": "2026-12-07 10:00"},
        {"Agent Work ID": "E", "Messaging Session Name": "S4", "User: Full Name": "A", "Accept Date": "2026-12-06 10:00"},
        {"Agent Work ID": "F", "Messaging Session Name": "S4", "User: Full Name": "A", "Accept Date": "2026-12-07 10:00"},
    ])
    metrics = pd.DataFrame({"Messaging Session Name": ["S1", "S2", "S3", "S4"],
                            "Messaging Session Metric Type": ["Service Rep Accept To First Response Time"] * 4,
                            "Messaging Session Metric Value": [20, 80, 0, 40]})
    verified = pd.DataFrame({"Agent Work ID": ["B", "C"], "Messaging Session Name": ["S2", "S2"],
                             "Response Status": ["no_recorded_reply", "responded"], "First Response Seconds": [None, 30]})
    rows = classify_assignment_responses(work, metrics, verified)
    assert rows["Response Status"].tolist() == ["responded", "no_recorded_reply", "responded", "unassessed", "unassessed", "unassessed"]
    assert rows["Response Source"].tolist() == ["native", "verified_assignment", "verified_assignment", "unassessed", "unassessed", "unassessed"]
    assert rows["Response Seconds"].dropna().tolist() == [20, 30]
    # Full-history assignment counts prevent misleading native fallback across date boundaries.
    week = rows[rows["Accept Date"].dt.date >= date(2026, 12, 7)]
    assert len(week) == 5
    assert week["Response Status"].eq("unassessed").sum() == 2
    stale = classify_assignment_responses(work, metrics, verified.iloc[:0])
    assert stale["Response Status"].eq("no_recorded_reply").sum() == 0
    assert stale["Response Source"].eq("native").sum() == 1
    duplicate = classify_assignment_responses(work, metrics, pd.concat([verified, verified]))
    assert duplicate["Response Status"].eq("no_recorded_reply").sum() == 0


def test_iso_and_uk_dates_keep_the_same_calendar_day():
    work = pd.DataFrame({
        "Agent Work ID": ["A", "B", "C", "D"],
        "Messaging Session Name": ["S1", "S2", "S3", "S4"],
        "User: Full Name": ["Agent"] * 4,
        "Accept Date": ["2026-12-07 10:00", "07/12/2026 10:00",
                        "2026-07-12 10:00", "invalid"],
    })
    classified = classify_assignment_responses(work)
    assert classified["Accept Date"].dt.date.tolist() == [
        date(2026, 12, 7), date(2026, 12, 7), date(2026, 7, 12)]
