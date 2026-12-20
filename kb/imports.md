# Importing Data

You can bring contacts, companies and deals into Atlas CRM from a CSV file or
from another CRM. This guide covers file format, field mapping, deduplication
and how to fix a bad import.

## Prepare your CSV

Export your data as a UTF-8 encoded CSV with a header row. Each column becomes a
mappable field. Common columns are name, email, phone, company, title and any
custom fields you use. Dates should be in ISO format, for example 2026-03-14.
There is no hard row limit, but files over 50,000 rows are processed in the
background and you receive an email when they finish.

## Start an import

Go to **Contacts > Import** and drop your CSV. Atlas shows a preview of the first
rows and asks you to map each column to an Atlas field. Unmapped columns are
skipped. You can create a new custom field directly from the mapping screen if a
column has no matching field.

## Deduplication

Before writing rows, Atlas checks for duplicates using the email address as the
match key. When a match is found you choose the strategy for the whole import:

- **Skip** — keep the existing contact, ignore the incoming row.
- **Update** — overwrite existing fields with incoming values.
- **Merge** — fill only empty fields, keep existing values otherwise.

If your source has no email column, matching falls back to exact name plus
company.

## Importing from another CRM

For HubSpot and Salesforce, export contacts and deals to CSV from that tool and
import them here. Relationships between contacts and deals are preserved when
both files share a common id column that you map to **External ID**.

## Undo a bad import

Every import is grouped as a batch under **Settings > Import history**. If an
import went wrong, open the batch and click **Roll back** to remove exactly the
rows it created within 24 hours. After 24 hours, rows must be removed manually or
with the API.
