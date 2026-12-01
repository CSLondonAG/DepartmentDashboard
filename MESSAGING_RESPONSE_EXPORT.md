# Manual Messaging response export

Salesforce warns that Connect API calls can consume active conversation capacity and that this API
is not intended for bulk extraction. Use the bounded batch mode only outside live operating hours;
the safeguards reduce request volume but do not guarantee that service cannot be affected.
Earlier versions requested only the newest 25 messages; do not upload files they generated.

The helper saves only IDs and timing data, never message text or access tokens.

1. Install Python 3 and the Salesforce CLI, then connect the CLI to the correct org. In this
   workspace the org alias is `prod`; if yours differs, substitute it below.
2. Put your latest exports in this folder as `report_messaging_agent_work.csv` and
   `report_messaging_metrics.csv`. Use reports covering the same period.
3. To verify one example from this folder, run:

   ```powershell
   python scripts/export_messaging_response_times.py --org prod --session MS-00000748 --output pilot.csv
   ```

4. Outside the team's live operating hours, to run the complete export, run:

   ```powershell
   python scripts/export_messaging_response_times.py --org prod --confirm-outside-business-hours
   ```

   The helper checks sessions one at a time with at least two seconds between checks, reports
   progress every 50 sessions, and continues automatically until complete. It stops on an API
   error; rerun the same command to resume from the checkpoint. It does not measure other apps'
   Salesforce usage or active-conversation capacity. Stop if operations report any impact.
5. Only when it says **Wrote ... verified sessions**, upload both
   `report_messaging_verified_responses.csv` and `report_messaging_assignment_responses.csv`
   together with the matching reports to the root of each dashboard repo. No complete output is
   written during an unfinished batch; older files may still exist, so do not upload them before
   completion. The assignment-level workflow uses a new checkpoint and requires a fresh run.

Progress is saved to a local `.checkpoint.json` file containing IDs and timing results, not
message text or tokens. Keep it between runs. If the input reports or org change, move the old
checkpoint aside and start a fresh export; do not combine different report snapshots.

The helper requires access to Salesforce AgentWork, MessagingSession, Conversation and the
Connect conversation entries API. It matches each agent message to an assignment by sender and
the assignment's own acceptance and close times. A session uses its earliest matched human reply
and that responding agent's acceptance; closed assignments with no recorded agent reply are
separately highlighted for review. Overlapping assignments for one agent, ambiguous matches and
incomplete transcripts remain unmeasurable. A failed lookup
is printed by session name, and the command exits with a nonzero status: resolve failures and
rerun before uploading. Connect transcripts may omit rich content; the helper refuses a match
when the returned agent message count is less than the Salesforce session metric.

Single-assignment sessions with an existing positive Salesforce response metric are not rechecked;
sessions with missing metrics and sessions with multiple assignments are checked. Missing data or
event types absent from the transcript API may still reduce coverage.
Assignment-level percentages use each timed human assignment accepted in the selected period.
The department dashboard also shows accepted, no-recorded-reply and unverified counts; untimed
assignments do not enter the percentage denominator. Session volume and complete service remain
separate session-level measures. The agent dashboard retains one session for volume but counts each
timed assignment for response performance, including repeat acceptances by the same agent.
The exporter requests conversation content from Salesforce but does not write message text to disk.
