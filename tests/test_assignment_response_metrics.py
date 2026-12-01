import pandas as pd


def test_department_counts_assignment_responses_and_discloses_coverage():
    from metrics.assignment_response_metrics import assignment_response_summary
    work = pd.DataFrame({"Agent Work ID": ["A", "B", "C", "D"], "Messaging Session Name": ["S", "S", "S", "T"],
                         "User: Full Name": ["John", "Nomsa", "Nomsa", "Agent"],
                         "Accept Date": pd.to_datetime(["2026-11-30"] * 4)})
    verified = pd.DataFrame({"Agent Work ID": ["A", "B", "C"], "Messaging Session Name": ["S", "S", "S"],
                             "Response Status": ["no_recorded_reply", "responded", "responded"],
                             "First Response Seconds": [None, 30, 75]})
    s = assignment_response_summary(work, verified)
    assert (s.accepted, s.within, s.timed, s.no_reply, s.unverified) == (4, 1, 2, 1, 1)
    assert s.percentage == 50


def test_duplicate_verified_assignment_is_not_counted():
    from metrics.assignment_response_metrics import assignment_response_summary
    work = pd.DataFrame({"Agent Work ID": ["A"], "Messaging Session Name": ["S"],
                         "User: Full Name": ["John"], "Accept Date": pd.to_datetime(["2026-11-30"])})
    verified = pd.DataFrame({"Agent Work ID": ["A", "A"], "Messaging Session Name": ["S", "S"],
                             "Response Status": ["responded", "responded"], "First Response Seconds": [30, 75]})
    s = assignment_response_summary(work, verified)
    assert s.timed == 0 and s.unverified == 1 and s.percentage is None
