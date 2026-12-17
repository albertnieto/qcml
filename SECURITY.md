# Security policy

## Supported versions

Security fixes are made for the latest released version of qcml.

| Version | Supported |
| --- | --- |
| 0.2.x | Yes |
| < 0.2 | No |

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through GitHub:
[Security → Report a vulnerability](https://github.com/albertnieto/qcml/security/advisories/new).
If that is not possible, email **nietom.albert@gmail.com**.

Please include a description of the problem, the steps to reproduce it and
the versions affected. You should receive an answer within 7 days. We will
keep you informed while we work on a fix and credit you in the release notes
if you wish.

## Scope

qcml is a research library that runs locally. Parts of it read files you
point it to (CSV datasets, JSON checkpoints) and some optional helpers send
log messages to Slack when you configure a token. Treat datasets, checkpoints
and configuration from untrusted sources with the same care as code.
