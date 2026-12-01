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
                      now=lambda: 1000, pause=lambda: None)
    assert error == ("B", "HTTPError")
    assert calls == ["A", "B"]
    assert list(state["processed"]) == ["A"]
    assert len(saves) >= 2
    calls.clear()
    run_batch({"A": "1", "B": "2", "C": "3"},
              lambda item: (calls.append(item[0]) or (item[0], None, None)),
              state, lambda: None, limit=3, now=lambda: 1001, pause=lambda: None)
    assert calls == ["B", "C"]


def test_batch_stops_at_hourly_budget():
    from scripts.export_messaging_response_times import run_batch
    state = {"processed": {}, "request_times": [999] * 300}
    calls = []
    error = run_batch({"A": "1"}, lambda item: calls.append(item), state,
                      lambda: None, limit=50, now=lambda: 1000, pause=lambda: None)
    assert error == (None, "local hourly limit") and calls == []
