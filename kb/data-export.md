# Exporting Your Data

You own your data in Atlas CRM and can export it at any time. This guide covers
one-off exports, full account exports and the format you receive.

## Export a view

The fastest way to get a slice of data is to export a filtered view. Open
**Contacts** or **Deals**, apply any filters, then click **Export > CSV**. The
export respects your current filters, sort order and visible columns, so you get
exactly what you see. Exports of a filtered view run immediately for up to 10,000
rows.

## Full workspace export

To export everything, go to **Settings > Data > Export workspace**. Atlas
assembles a ZIP archive containing separate CSV files for contacts, companies,
deals, activities and notes, plus a JSON file describing your custom fields and
pipelines. Large workspaces are processed in the background and you receive a
download link by email when the archive is ready. The link expires after 72
hours.

## What is included

Exports include all record fields you have permission to see, custom field
values, tags, owners and timestamps. Attachments are exported as a separate
folder in the ZIP with a manifest mapping files to records. Deleted records that
are still in the trash are not included.

## Field-level restrictions

If your role cannot see a hidden field, that field is omitted from your exports.
Owners and admins get the complete set. This keeps sensitive fields from leaking
through an export.

## Automating exports

For scheduled or programmatic exports, use the API to page through contacts and
deals and write your own snapshots, or connect a Zapier flow. The API returns the
same fields as a manual export, subject to the key's permissions.

## Data portability and deletion

An export is also the first step if you plan to leave Atlas. After exporting,
see the Cancellation guide for how closing the account affects your data and the
retention window before it is permanently removed.
