from scripts.export_messaging_response_times import derive_response


def test_matches_first_agent_reply_to_exact_accepted_assignment():
    assignments = [{"Id": "0Bz123", "UserId": "005abcdef123456AAA", "AcceptDateTime": "2026-11-25T08:40:07.000+0000", "CloseDateTime": "2026-11-25T08:47:56.000+0000"}]
    events = [{"serverReceivedTimestamp": 1795596051068, "sender": {"role": "Agent", "subject": "005abcdef123456"}}]
    row = derive_response(assignments, events)
    assert row["First Response Seconds"] == 44.068
    assert row["Agent Work ID"] == "0Bz123"


def test_wrong_agent_or_outside_assignment_is_not_inferred():
    assignments = [{"Id": "0Bz123", "UserId": "005abcdef123456AAA", "AcceptDateTime": "2026-11-25T08:40:07.000+0000", "CloseDateTime": "2026-11-25T08:47:56.000+0000"}]
    events = [{"serverReceivedTimestamp": 1795596051068, "sender": {"role": "Agent", "subject": "005different000"}}]
    assert derive_response(assignments, events) is None


def test_transcript_query_starts_at_oldest_and_requests_extended_history():
    from scripts.export_messaging_response_times import transcript_path
    path = transcript_path("example-uuid")
    assert "queryDirection=FromStart" in path
    assert "recordLimit=1000" in path


def test_batch_resumes_and_stops_without_marking_failed_session():
    from scripts.export_messaging_response_times import run_batch
    calls = []
    state = {"processed": {}, "request_times": []}
    def verify(item):
        calls.append(item[0])
        if item[0] == "B":
            return item[0], None, "HTTPError"
        return item[0], {"Messaging Session Name": item[0]}, None
    saves = []
    error = run_batch({"A": "1", "B": "2", "C": "3"}, verify, state,
                      lambda: saves.append(dict(state["processed"])), limit=3,
                      pause=lambda: None)
    assert error == ("B", "HTTPError")
    assert calls == ["A", "B"]
    assert list(state["processed"]) == ["A"]
    assert len(saves) >= 2
    calls.clear()
    run_batch({"A": "1", "B": "2", "C": "3"},
              lambda item: (calls.append(item[0]) or (item[0], None, None)),
              state, lambda: None, limit=3, pause=lambda: None)
    assert calls == ["B", "C"]


def test_old_checkpoint_request_history_does_not_limit_batch():
    from scripts.export_messaging_response_times import run_batch
    state = {"processed": {}, "request_times": [999] * 300}
    calls = []
    error = run_batch({"A": "1"}, lambda item: (calls.append(item) or ("A", None, None)), state,
                      lambda: None, limit=50, pause=lambda: None)
    assert error is None and calls == [("A", "1")]


def test_all_batches_continue_sequentially_without_another_start():
    from scripts.export_messaging_response_times import run_all_batches
    sessions = {str(i): str(i) for i in range(6)}
    state = {"processed": {}}
    calls = []
    reports = []
    error = run_all_batches(sessions, lambda item: (calls.append(item[0]) or (item[0], None, None)),
                            state, lambda: None, batch_size=2, pause=lambda: None, report=reports.append)
    assert error is None and calls == ["0", "1", "2", "3", "4", "5"]
    assert len(state["processed"]) == 6
    assert len(reports) == 3


def test_all_batches_stop_immediately_on_error_and_keep_progress():
    from scripts.export_messaging_response_times import run_all_batches
    state = {"processed": {}}
    calls = []
    def verify(item):
        calls.append(item[0])
        return (item[0], None, "HTTPError" if item[0] == "2" else None)
    error = run_all_batches({str(i): str(i) for i in range(6)}, verify, state, lambda: None,
                            batch_size=2, pause=lambda: None, report=lambda _: None)
    assert error == ("2", "HTTPError") and calls == ["0", "1", "2"]
    assert set(state["processed"]) == {"0", "1"}


def test_transfer_flags_first_agent_without_reply_and_times_second_agent():
    from scripts.export_messaging_response_times import derive_assignment_responses
    from datetime import datetime, timezone
    def event(when, user):
        ts = datetime.fromisoformat(when).replace(tzinfo=timezone.utc)
        return {"serverReceivedTimestamp": int(ts.timestamp() * 1000),
                "sender": {"role": "Agent", "subject": user}}
    assignments = [
        {"Id": "0BzFIRST", "UserId": "005first", "AcceptDateTime": "2026-11-25T10:00:00+00:00", "CloseDateTime": "2026-11-25T10:02:00+00:00", "Status": "Closed"},
        {"Id": "0BzSECOND", "UserId": "005second", "AcceptDateTime": "2026-11-25T10:03:00+00:00", "CloseDateTime": "2026-11-25T10:10:00+00:00", "Status": "Closed"},
    ]
    rows = derive_assignment_responses(assignments, [event("2026-11-25T10:03:30", "005second")])
    assert [(r["Agent Work ID"], r["Response Status"], r["First Response Seconds"]) for r in rows] == [
        ("0BzFIRST", "no_recorded_reply", None), ("0BzSECOND", "responded", 30.0)]
    from scripts.export_messaging_response_times import derive_session_response
    response = derive_session_response(rows)
    assert response["Agent Work ID"] == "0BzSECOND"
    assert response["First Response Seconds"] == 30.0


def test_overlapping_assignments_for_same_agent_are_not_flagged_without_proof():
    from scripts.export_messaging_response_times import derive_assignment_responses
    assignments = [
        {"Id": "a", "UserId": "005first", "AcceptDateTime": "2026-11-25T10:00:00+00:00", "CloseDateTime": "2026-11-25T10:03:00+00:00", "Status": "Closed"},
        {"Id": "b", "UserId": "005first", "AcceptDateTime": "2026-11-25T10:02:00+00:00", "CloseDateTime": "2026-11-25T10:05:00+00:00", "Status": "Closed"},
    ]
    assert derive_assignment_responses(assignments, []) == []
