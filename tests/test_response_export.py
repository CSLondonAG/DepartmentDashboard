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
