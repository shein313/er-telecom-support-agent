# Webhooks

Webhooks let Atlas CRM notify your systems the moment something happens, instead
of polling the API. They are available on the Growth plan and above.

## Register a webhook

Go to **Settings > Webhooks > New webhook**, enter an HTTPS endpoint URL and
select the events you want to receive. You can register several webhooks with
different URLs and event selections, for example one for billing events and one
for deal events.

## Event catalog

Common events include:

- `contact.created`, `contact.updated`, `contact.deleted`
- `deal.created`, `deal.updated`, `deal.stage_changed`, `deal.won`, `deal.lost`
- `import.completed`
- `member.invited`, `member.removed`

Each delivery is a POST with a JSON body containing an `event` type, a
`created_at` timestamp and a `data` object with the affected record.

## Verifying signatures

Every webhook has a signing secret shown once when you create it. Atlas includes
an `X-Atlas-Signature` header, which is an HMAC-SHA256 of the raw request body
using that secret. Recompute the HMAC on your side and compare in constant time
before trusting a payload. Reject requests whose signature does not match.

## Retries and ordering

If your endpoint does not return a 2xx status within ten seconds, Atlas retries
with exponential backoff for up to 24 hours. Because retries and parallel events
can arrive out of order, treat the `created_at` timestamp as the source of truth
and make your handler idempotent using the event id.

## Testing

Use the **Send test event** button on a webhook to deliver a sample payload, and
watch the recent deliveries list, which shows the status code and response for
the last attempts. During development you can point a webhook at a tunneling
service to receive events on your local machine.

## When deliveries fail

If deliveries stop, check the recent deliveries list for the status code. A
repeated timeout or 5xx points to your endpoint; a 410 tells Atlas to stop and
disables the webhook. Re-enable it after fixing the endpoint.
