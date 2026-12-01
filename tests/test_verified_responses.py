import pandas as pd


def test_verified_session_overrides_bad_source_metric_but_not_another_session():
    from metrics.verified_responses import apply_verified_responses
    sessions = pd.DataFrame({"Messaging Session Name": ["S1", "S2"], "Messaging Session ID": ["0Mw123", "0Mw456"],
                             "Service Rep Accept To First Response Time": [0, 15]})
    verified = pd.DataFrame({"Messaging Session Name": ["S1"], "Messaging Session ID": ["0Mw123"],
                             "First Response Seconds": [44.068]})
    out = apply_verified_responses(sessions, verified)
    assert out["Service Rep Accept To First Response Time"].tolist() == [44.068, 15]
    assert out["Verified Response"].tolist() == [True, False]


def test_duplicate_or_mismatched_verified_session_is_ignored():
    from metrics.verified_responses import apply_verified_responses
    sessions = pd.DataFrame({"Messaging Session Name": ["S1"], "Messaging Session ID": ["0Mw123"],
                             "Service Rep Accept To First Response Time": [0]})
    verified = pd.DataFrame({"Messaging Session Name": ["S1", "S1"], "Messaging Session ID": ["0Mw123", "0Mw123"],
                             "First Response Seconds": [30, 40]})
    out = apply_verified_responses(sessions, verified)
    assert out["Verified Response"].tolist() == [False]
    assert out["Service Rep Accept To First Response Time"].tolist() == [0]
