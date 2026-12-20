# Troubleshooting Sync Issues

When contacts, emails or calendar events are missing or out of date, a sync
problem is usually the cause. This guide walks through the common cases and how
to fix them.

## How sync works

Atlas syncs with connected services on a schedule, typically every few minutes,
and also in response to webhooks from those services when available. A small
delay between an action in the other tool and its appearance in Atlas is normal.
If data is more than fifteen minutes behind, treat it as a problem.

## Check the connection status

Open **Settings > Integrations** and look at the status badge next to each
service. A green badge means healthy, amber means degraded and red means the
connection needs attention. Click a red or amber integration to see the last
successful sync time and the last error.

## Reconnect an expired authorization

The most frequent cause of a stalled sync is an expired or revoked
authorization. This happens after a password change, an admin revoking access, or
a provider security event. Click **Reconnect** and complete the permission prompt
again. Historical data is preserved; only new syncing had stopped.

## Duplicate or missing records

If records are duplicated after a sync, check whether the same contact exists
under two email addresses, since Atlas matches on email. Merge the duplicates
from the contact's **More** menu. If records are missing, confirm they meet the
sync criteria, for example that an email has a matched contact, since unmatched
items are intentionally skipped.

## Force a manual sync

On any integration you can click **Sync now** to trigger an immediate run outside
the schedule. Use this after reconnecting or after fixing data on the other side.

## When to escalate

If a sync keeps failing after reconnecting and a manual run, note the integration
name, the last error message and the affected records, and contact support. Some
sync failures originate in the connected provider and need our team to inspect
the logs.
