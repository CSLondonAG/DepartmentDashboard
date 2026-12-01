# Manual Messaging response export

This supplements the two Salesforce Messaging reports. It obtains acceptance and agent-message
timestamps from Salesforce and saves only IDs and timing data, never message text or access tokens.

1. Install Python 3 and the Salesforce CLI, then connect the CLI to the correct org. In this
   workspace the org alias is `prod`; if yours differs, substitute it below.
2. Put your latest exports in this folder as `report_messaging_agent_work.csv` and
   `report_messaging_metrics.csv`. Use reports covering the same period.
3. From this folder, run:

   ```powershell
   python scripts/export_messaging_response_times.py --org prod
   ```

4. Upload `report_messaging_verified_responses.csv`, together with the two matching reports,
   to the root of **each** dashboard repository. Refresh the dashboards after upload.

For an initial one-session check, add `--session MS-00002680`. Do not upload a one-session
pilot in place of the full export. The full run checks sessions with an unusable Salesforce
acceptance-to-response metric and a human-closed assignment. It may take several minutes.

The helper requires access to Salesforce AgentWork, MessagingSession, Conversation and the
Connect conversation entries API. It matches the earliest human acceptance to the first agent
message only when the sender matches that assignment and the message falls within its accepted
interval. Ambiguous matches or incomplete transcript results remain unmeasurable. A failed lookup
is printed by session name, and the command exits with a nonzero status: resolve failures and
rerun before uploading. Connect transcripts may omit rich content; the helper refuses a match
when the returned agent message count is less than the Salesforce session metric.

Existing positive Salesforce response metrics are retained. This export cannot independently
verify them; missing data or event types absent from the transcript API may still reduce coverage.
The exporter requests conversation content from Salesforce but does not write message text to disk.
