# Security Policy

## Supported versions

Security fixes go to the latest released version of `honestsweep`.

## Reporting a vulnerability

Please do not report security problems in a public issue.

Use GitHub's private vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**. If that option is not available, open a public issue that asks
for a private contact channel and does not include any details of the problem.

Please include the affected version, a description of the issue, and steps to reproduce it.

## Scope notes

`honestsweep` stores trial results in a local ledger and uses `cloudpickle` to ship
functions to worker processes. Only run sweeps and load studies from sources you trust, since
unpickling untrusted data can execute arbitrary code.
