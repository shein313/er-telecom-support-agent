# Integrations

Atlas CRM connects to the tools your team already uses. Integrations are managed
under **Settings > Integrations** and are available on the Growth plan and above.

## Email: Gmail and Outlook

Connecting your mailbox lets Atlas log emails to and from your contacts, suggest
new contacts and send tracked messages from a deal. During setup you grant Atlas
permission to read and send mail on your behalf. Only messages with a matched
contact are logged; the rest are ignored. You can disconnect at any time, which
stops all future syncing but keeps already-logged messages.

## Slack

The Slack integration posts deal and pipeline events to a channel you choose, for
example when a deal is marked Won. Install it from **Settings > Integrations >
Slack**, pick a workspace and a default channel, then choose which events to
post. Each pipeline can override the channel.

## Calendar

Connect Google Calendar or Outlook Calendar to see meetings on a contact's
timeline and to create events from a deal. Availability is read-only unless you
grant write access.

## Zapier

For tools without a native integration, use the Zapier connector. Atlas exposes
triggers such as *New contact* and *Deal stage changed*, and actions such as
*Create contact* and *Update deal*. You will need an Atlas API key to authorize
the Zap.

## QuickBooks

The QuickBooks integration links a Won deal to an invoice so finance and sales
stay in sync. Mapping between Atlas deal fields and QuickBooks line items is
configured once during setup.

## Troubleshooting a connection

If an integration stops working, the most common cause is an expired
authorization, which happens when a password changes or access is revoked in the
other tool. Open the integration and click **Reconnect**. If events still do not
appear, check that the relevant events are enabled and that the target channel or
account still exists. Persistent failures are worth sending to support with the
integration name and the time it stopped.
