# Roles and Permissions

Atlas CRM controls what each member can see and do through roles. This guide
explains the built-in roles, custom roles and record-level visibility.

## Built-in roles

- **Owner** — full control, including billing and deleting the workspace. There
  is always exactly one owner; ownership can be transferred.
- **Admin** — manage members, pipelines, fields and integrations. Cannot change
  billing unless also the billing contact.
- **Member** — create and edit contacts and deals they can see. This is the
  default role for new invitees.
- **Read-only** — view records but make no changes. Useful for executives or
  auditors.

## Custom roles

On the Scale plan you can define custom roles under **Settings > Roles**. A
custom role is a set of permissions across modules, for example "can edit
contacts, view deals, no access to settings". Assign a custom role to a member
the same way you assign a built-in one.

## Record visibility

By default every member sees every contact and deal in the workspace. To
restrict this, enable **Team visibility** under **Settings > Security**. With it
on, members see only records owned by themselves or their team, while admins and
owners still see everything. Ownership is set on each record and can be
reassigned in bulk.

## Field-level permissions

Sensitive custom fields can be hidden from certain roles. Edit a field under
**Settings > Fields**, open **Visibility**, and pick which roles can read or edit
it. Hidden fields do not appear in exports for restricted roles.

## Changing someone's role

Open **Settings > Members**, click the member and choose a new role. Changes take
effect immediately. Downgrading a member never deletes their records; ownership
stays with them until reassigned. Only owners and admins can change roles, and no
one can raise another member above their own level.
