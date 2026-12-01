import pandas as pd
import pytest


def test_five_minute_target_counts_only_measurable_human_acceptances():
    from metrics.routing_sla import speed_to_answer_sla

    work = pd.DataFrame({
        "User: Full Name": ["Alice", "Bob", "Carl", "Dina", "Automated Process", "Eva", "Frank"],
        "Accept Date": pd.to_datetime(["2026-11-10 09:00"] * 5 + [None, "2026-11-10 09:00"]),
        "Speed To Answer": [0, 300, 301, None, 10, 10, -1],
    })
    result = speed_to_answer_sla(work)
    assert (result.within, result.measurable, result.unmeasurable) == (2, 3, 2)
    assert result.percentage == pytest.approx(200 / 3)


def test_missing_required_routing_data_is_unavailable():
    from metrics.routing_sla import speed_to_answer_sla

    result = speed_to_answer_sla(pd.DataFrame({"Speed To Answer": [30]}))
    assert result.percentage is None and not result.available
