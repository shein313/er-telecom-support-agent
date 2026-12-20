# Atlas CRM API

The Atlas REST API lets you read and write contacts, deals and pipelines
programmatically. It is available on the Growth plan and above.

## Authentication

Generate an API key under **Settings > API keys**. Keys are scoped to your
workspace and inherit the permissions of the member who created them. Pass the
key as a bearer token:

```
curl https://api.atlascrm.example/v1/contacts \
  -H "Authorization: Bearer atlas_live_YOUR_KEY_HERE"
```

Never embed a key in client-side code. Rotate a key any time from the same page;
the old key stops working immediately.

## Base URL and versioning

All endpoints live under `https://api.atlascrm.example/v1`. The version is in the
path, so `/v1` will not change in a breaking way. New fields may be added to
responses without a version bump, so parse defensively.

## Core resources

- `GET /v1/contacts` and `POST /v1/contacts`
- `GET /v1/contacts/{id}`, `PATCH`, `DELETE`
- `GET /v1/deals`, `POST /v1/deals`, `PATCH /v1/deals/{id}`
- `GET /v1/pipelines`

List endpoints return up to 100 records per page. Use the `cursor` query
parameter with the `next_cursor` value from the previous response to paginate.

## Rate limits

The API allows 120 requests per minute per workspace. When you exceed the limit
you receive a `429` response with a `Retry-After` header in seconds. Back off and
retry; do not hammer the endpoint.

## Errors

Errors use standard HTTP status codes and a JSON body with `error.code` and
`error.message`. A `400` means a validation problem, `401` an auth problem, `404`
a missing resource and `5xx` a problem on our side. Log the `request_id` from the
response header when contacting support.

## Webhooks

To receive events instead of polling, register a webhook. See the Webhooks guide
for the event catalog and signature verification.
