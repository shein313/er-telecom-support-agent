# Security

This guide summarizes how Atlas CRM protects your data and the controls you can
configure for your workspace.

## Encryption

All traffic to Atlas is encrypted in transit with TLS. Data at rest, including
database contents and file attachments, is encrypted using industry-standard
AES-256. API keys and integration tokens are stored encrypted and are never shown
again in full after creation.

## Authentication and SSO

Every member signs in with an email and password, and we strongly recommend
enabling two-factor authentication under **Settings > Security > 2FA**. On the
Scale plan you can enforce single sign-on through your identity provider using
SAML, which lets you centralize access and offboard members from one place.

## Access controls

Roles and permissions govern what each member can see and do; see the Permissions
guide. Team visibility and field-level permissions let you limit exposure of
sensitive records and fields. Every workspace on Scale includes an audit log that
records sign-ins, permission changes, exports and deletions.

## Data residency

New workspaces can choose a US or EU data region at signup. Your records stay in
the selected region. The region cannot be changed after creation without a
migration handled by our team.

## Sessions and devices

You can review active sessions and sign out other devices under **Settings >
Security > Sessions**. Signing out a session immediately invalidates it. If you
believe an account is compromised, rotate the member's password, revoke their API
keys and review the audit log.

## Reporting a vulnerability

If you discover a security issue, email our security team rather than posting it
publicly, and include steps to reproduce. We investigate all reports and will
keep you updated. For account-specific concerns such as suspicious activity,
contact support so a specialist can review the audit log with you.
