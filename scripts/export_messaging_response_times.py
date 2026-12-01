"""Export verified Messaging response times using a locally authenticated Salesforce CLI.

Only identifiers and timestamps are written; transcript text is never saved.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def transcript_path(identifier):
    return ("/services/data/v68.0/connect/conversation/" + urllib.parse.quote(identifier, safe="")
            + "/entries?queryDirection=FromStart&recordLimit=1000")


def run_batch(sessions, verify, state, save, limit, pause=lambda: time.sleep(2)):
    """Process a bounded sequential batch, checkpointing even before failed requests."""
    pending = [item for item in sorted(sessions.items()) if item[0] not in state["processed"]]
    for item in pending[:limit]:
        save()
        name, row, error = verify(item)
        if error:
            save()
            return name, error
        state["processed"][name] = row
        save()
        pause()
    return None


def run_all_batches(sessions, verify, state, save, batch_size, pause=lambda: time.sleep(2), report=print):
    """Run successive sequential batches until complete or until the first error."""
    while any(name not in state["processed"] for name in sessions):
        error = run_batch(sessions, verify, state, save, limit=batch_size, pause=pause)
        if error:
            return error
        done = sum(name in state["processed"] for name in sessions)
        report(f"Checked {done}/{len(sessions)} sessions. Progress saved.")
    return None


def derive_response(assignments, events):
    """Return a response only when the first accepted human assignment matches the sender."""
    accepted = [a for a in assignments if a.get("AcceptDateTime") and a.get("UserId")
                and (a.get("User") or {}).get("Name", "").strip().casefold() != "automated process"]
    if not accepted:
        return None
    accepted.sort(key=lambda a: _time(a["AcceptDateTime"]))
    first = accepted[0]
    start = _time(first["AcceptDateTime"])
    if len(accepted) > 1 and _time(accepted[1]["AcceptDateTime"]) == start:
        return None
    end = _time(first["CloseDateTime"]) if first.get("CloseDateTime") else None
    stamps = []
    for event in events:
        sender = event.get("sender") or {}
        if sender.get("role") != "Agent":
            continue
        value = event.get("serverReceivedTimestamp")
        if value is None:
            continue
        stamp = datetime.fromtimestamp(value / 1000, tz=timezone.utc)
        if stamp >= start:
            stamps.append((stamp, str(sender.get("subject", ""))[:15]))
    if not stamps:
        return None
    reply, sender_id = min(stamps)
    if sender_id != first["UserId"][:15] or (end is not None and reply > end):
        return None
    return {"Agent Work ID": first["Id"][:15], "Agent User ID": first["UserId"][:15],
            "Accepted At UTC": start.isoformat(), "First Response At UTC": reply.isoformat(),
            "First Response Seconds": round((reply - start).total_seconds(), 3)}


def derive_assignment_responses(assignments, events):
    """Time each closed human assignment separately; skip overlapping assignments for the same agent."""
    work = [a for a in assignments if a.get("AcceptDateTime") and a.get("CloseDateTime")
            and a.get("UserId") and a.get("Status", "").casefold() == "closed"
            and (a.get("User") or {}).get("Name", "").strip().casefold() != "automated process"]
    work.sort(key=lambda a: _time(a["AcceptDateTime"]))
    result = []
    for a in work:
        start, end = _time(a["AcceptDateTime"]), _time(a["CloseDateTime"])
        if end < start:
            continue
        user = a["UserId"][:15]
        if any(b is not a and b["UserId"][:15] == user
               and _time(b["AcceptDateTime"]) <= end and _time(b["CloseDateTime"]) >= start
               for b in work):
            continue
        messages = []
        for event in events:
            sender = event.get("sender") or {}
            ms = event.get("serverReceivedTimestamp")
            if sender.get("role") != "Agent" or str(sender.get("subject", ""))[:15] != user or ms is None:
                continue
            stamp = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
            if start <= stamp <= end:
                messages.append(stamp)
        reply = min(messages) if messages else None
        result.append({"Agent Work ID": a["Id"][:15], "Agent User ID": user,
                       "Accepted At UTC": start.isoformat(),
                       "First Response At UTC": reply.isoformat() if reply else "",
                       "First Response Seconds": round((reply - start).total_seconds(), 3) if reply else None,
                       "Response Status": "responded" if reply else "no_recorded_reply"})
    return result


def derive_session_response(assignment_rows):
    """Use the first recorded human reply and its own assignment's acceptance clock."""
    responses = [r for r in assignment_rows if r["Response Status"] == "responded"]
    if not responses:
        return None
    return min(responses, key=lambda row: _time(row["First Response At UTC"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", default="prod", help="Salesforce CLI org alias")
    parser.add_argument("--metrics", default="report_messaging_metrics.csv")
    parser.add_argument("--work", default="report_messaging_agent_work.csv")
    parser.add_argument("--output", help="Output CSV (defaults to a separate pilot file for --session)")
    parser.add_argument("--session", help="Optional single session name for a pilot")
    parser.add_argument("--confirm-outside-business-hours", action="store_true",
                        help="Confirm the team is outside its live operating hours before a batch")
    parser.add_argument("--batch-size", type=int, default=50, help="Sessions per progress report (1–50)")
    args = parser.parse_args()
    if not args.session and not args.confirm_outside_business_hours:
        parser.error("Confirm that the team is outside live operating hours with --confirm-outside-business-hours.")
    if not 1 <= args.batch_size <= 50:
        parser.error("--batch-size must be between 1 and 50.")
    output = Path(args.output or ("messaging_response_pilot.csv" if args.session else "report_messaging_verified_responses.csv"))
    checkpoint = output.with_name(output.name + ".assignment-v2.checkpoint.json")

    def sf_json(*arguments):
        command = ["sf.cmd" if sys.platform == "win32" else "sf", *arguments, "--target-org", args.org, "--json"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)["result"]

    token = sf_json("org", "auth", "show-access-token")["accessToken"]
    base = sf_json("org", "display")["instanceUrl"].rstrip("/")

    def get(path):
        request = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + token})
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.load(response)

    def query(soql):
        response = get("/services/data/v68.0/query/?q=" + urllib.parse.quote(soql))
        records = response["records"]
        while not response.get("done", True):
            response = get(response["nextRecordsUrl"])
            records.extend(response["records"])
        return records

    with open(args.metrics, encoding="utf-8-sig", newline="", errors="replace") as stream:
        metrics = list(csv.DictReader(stream))
    with open(args.work, encoding="utf-8-sig", newline="", errors="replace") as stream:
        work = list(csv.DictReader(stream))
    eligible = {r["Messaging Session Name"] for r in work
                if r.get("Status", "").strip().casefold() == "closed"
                and r.get("User: Full Name", "").strip().casefold() not in ("", "automated process")}
    counts = Counter(r.get("Messaging Session Name", "").strip() for r in work
                     if r.get("Accept Date", "").strip()
                     and r.get("User: Full Name", "").strip().casefold() not in ("", "automated process"))
    sessions = {}
    positive_response = set()
    message_counts = {}
    for row in metrics:
        name = row.get("Messaging Session Name", "").strip()
        if name in eligible and (not args.session or name == args.session):
            sessions[name] = row.get("Messaging Session ID", "").strip()
            kind = row.get("Messaging Session Metric Type", "").strip()
            try:
                value = float(row.get("Messaging Session Metric Value", ""))
            except (TypeError, ValueError):
                continue
            if kind == "Service Rep Accept To First Response Time" and value > 0:
                positive_response.add(name)
            if kind == "Agent Message Count":
                message_counts[name] = value
    if not args.session:
        sessions = {name: sid for name, sid in sessions.items()
                    if name not in positive_response or counts[name] > 1}
    if args.session and args.session not in sessions:
        raise SystemExit("Session not found in the supplied exports.")
    fingerprint = hashlib.sha256()
    for source in (args.metrics, args.work):
        fingerprint.update(Path(source).read_bytes())
    fingerprint.update((args.org + "\0" + base + "\0" + (args.session or "") + "\0assignment-v2").encode())
    signature = fingerprint.hexdigest()
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("fingerprint") != signature:
            raise SystemExit("Reports or org changed since the checkpoint. Move the old checkpoint aside before starting a new export.")
    else:
        state = {"fingerprint": signature, "processed": {}}

    def save():
        temporary = checkpoint.with_name(checkpoint.name + ".tmp")
        temporary.write_text(json.dumps(state), encoding="utf-8")
        temporary.replace(checkpoint)

    fields = ["Messaging Session Name", "Messaging Session ID", "Agent Work ID", "Agent User ID",
              "Accepted At UTC", "First Response At UTC", "First Response Seconds"]
    def verify(item):
        name, session_id = item
        if not session_id.isalnum():
            return name, None, "invalid session ID"
        try:
            session = query("SELECT Conversation.ConversationIdentifier FROM MessagingSession WHERE Id = '" + session_id + "'")
            assignments = query("SELECT Id, UserId, User.Name, AcceptDateTime, CloseDateTime, Status FROM AgentWork WHERE WorkItemId = '" + session_id + "' AND AcceptDateTime != NULL")
            identifier = session[0]["Conversation"]["ConversationIdentifier"]
            transcript = get(transcript_path(identifier))
            entries = transcript.get("conversationEntries", [])
            agent_count = sum((entry.get("sender") or {}).get("role") == "Agent" for entry in entries)
            expected_count = message_counts.get(name)
            if len(entries) >= 1000 or expected_count is None or agent_count < expected_count:
                return name, None, None
            details = derive_assignment_responses(assignments, entries)
            row = derive_session_response(details)
            if row:
                first_accept = min((_time(a["AcceptDateTime"]) for a in assignments
                                    if a.get("AcceptDateTime") and a.get("UserId")
                                    and (a.get("User") or {}).get("Name", "").strip().casefold() != "automated process"), default=None)
                first_event = min((datetime.fromtimestamp(e["serverReceivedTimestamp"] / 1000, tz=timezone.utc)
                                   for e in entries if (e.get("sender") or {}).get("role") == "Agent"
                                   and e.get("serverReceivedTimestamp") is not None
                                   and first_accept and datetime.fromtimestamp(e["serverReceivedTimestamp"] / 1000, tz=timezone.utc) >= first_accept), default=None)
                if first_event != _time(row["First Response At UTC"]):
                    row = None
            return name, {"session": ({"Messaging Session Name": name, "Messaging Session ID": session_id, **row} if row else None),
                          "assignments": [{"Messaging Session Name": name, "Messaging Session ID": session_id, **a} for a in details]}, None
        except Exception as exc:
            return name, None, type(exc).__name__

    error = run_all_batches(sessions, verify, state, save, batch_size=args.batch_size)
    if error:
        name, reason = error
        raise SystemExit(f"Stopped at {name or 'batch limit'}: {reason}. Progress is saved; retry later.")
    results = [row["session"] for row in state["processed"].values() if row and row["session"]]
    results.sort(key=lambda row: row["Messaging Session Name"])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: row.get(k, "") for k in fields} for row in results])
    assignment_output = output.with_name("report_messaging_assignment_responses.csv" if not args.session else output.stem + "_assignments.csv")
    assignment_fields = [*fields, "Response Status"]
    assignment_rows = [a for row in state["processed"].values() if row for a in row["assignments"]]
    with assignment_output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=assignment_fields)
        writer.writeheader()
        writer.writerows(assignment_rows)
    unresolved = len(sessions) - sum(row is not None for row in state["processed"].values())
    print(f"Wrote {len(results)} verified sessions to {output}; "
          f"{len(assignment_rows)} assignments to {assignment_output}; {unresolved} sessions could not be verified.")


if __name__ == "__main__":
    main()
