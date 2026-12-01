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

4. Outside the team's live operating hours, to run one bounded batch, run:

   ```powershell
   python scripts/export_messaging_response_times.py --org prod --confirm-outside-business-hours
   ```

   Each run checks at most 50 sessions, one at a time, with at least two seconds between checks.
   Run the same command again to resume. The helper stops at its own 300-checks-per-hour local
   limit, or immediately on an API error. This is not a measurement of other apps' Salesforce
   usage or active-conversation capacity. Stop if operations report any impact.
5. Only when it says **Wrote ... verified sessions**, upload
   `report_messaging_verified_responses.csv` together with the matching reports to the root of
   each dashboard repo. No complete output is written during an unfinished batch; an older file
   with that name may still exist, so do not upload it before completion.

Progress is saved to a local `.checkpoint.json` file containing IDs and timing results, not
message text or tokens. Keep it between runs. If the input reports or org change, move the old
checkpoint aside and start a fresh export; do not combine different report snapshots.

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
