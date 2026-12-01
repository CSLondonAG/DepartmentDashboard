"""Export verified Messaging response times using a locally authenticated Salesforce CLI.

Only identifiers and timestamps are written; transcript text is never saved.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def transcript_path(identifier):
    return ("/services/data/v68.0/connect/conversation/" + urllib.parse.quote(identifier, safe="")
            + "/entries?queryDirection=FromStart&recordLimit=1000")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", default="prod", help="Salesforce CLI org alias")
    parser.add_argument("--metrics", default="report_messaging_metrics.csv")
    parser.add_argument("--work", default="report_messaging_agent_work.csv")
    parser.add_argument("--output", default="report_messaging_verified_responses.csv")
    parser.add_argument("--session", help="Optional single session name for a pilot")
    args = parser.parse_args()
    if not args.session:
        parser.error("Bulk transcript export is paused: Salesforce warns that the Connect API "
                     "can consume active conversation capacity. Use --session for individual checks.")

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
        sessions = {name: sid for name, sid in sessions.items() if name not in positive_response}
    if args.session and args.session not in sessions:
        raise SystemExit("Session not found in the supplied exports.")
    fields = ["Messaging Session Name", "Messaging Session ID", "Agent Work ID", "Agent User ID",
              "Accepted At UTC", "First Response At UTC", "First Response Seconds"]
    def verify(item):
        name, session_id = item
        if not session_id.isalnum():
            return name, None, "invalid session ID"
        try:
            session = query("SELECT Conversation.ConversationIdentifier FROM MessagingSession WHERE Id = '" + session_id + "'")
            assignments = query("SELECT Id, UserId, User.Name, AcceptDateTime, CloseDateTime FROM AgentWork WHERE WorkItemId = '" + session_id + "' AND AcceptDateTime != NULL")
            identifier = session[0]["Conversation"]["ConversationIdentifier"]
            transcript = get(transcript_path(identifier))
            entries = transcript.get("conversationEntries", [])
            agent_count = sum((entry.get("sender") or {}).get("role") == "Agent" for entry in entries)
            expected_count = message_counts.get(name)
            row = (derive_response(assignments, entries)
                   if len(entries) < 1000 and expected_count is not None and expected_count > 0 and agent_count >= expected_count
                   else None)
            return name, ({"Messaging Session Name": name, "Messaging Session ID": session_id, **row}
                          if row is not None else None), None
        except Exception as exc:
            return name, None, type(exc).__name__

    results = []
    failures = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(verify, item) for item in sorted(sessions.items())]
        for i, future in enumerate(as_completed(futures), 1):
            name, row, error = future.result()
            if error:
                failures.append(name)
                print(f"Could not verify {name}: {error}", file=sys.stderr)
            elif row is not None:
                results.append(row)
            if i % 50 == 0:
                print(f"Checked {i}/{len(sessions)} sessions; verified {len(results)}.", file=sys.stderr)
    results.sort(key=lambda row: row["Messaging Session Name"])
    output = Path(args.output)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    unresolved = len(sessions) - len(results) - len(failures)
    print(f"Wrote {len(results)} verified sessions to {output}; "
          f"{unresolved} could not be verified and {len(failures)} lookups failed.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
