# Security Policy

## Supported versions
IssueLoc-Bench is currently in `0.x` and evolves quickly. Security fixes are applied on a best-effort basis to the latest main branch.

## Reporting a vulnerability
Please do not open public issues for suspected security vulnerabilities.

Send a private report to the maintainers with:

- a clear description,
- impact assessment,
- reproduction steps,
- affected files/commands.

We will acknowledge reports as soon as possible and coordinate remediation and disclosure timing with the reporter.

## Operational safety

- This project executes external tools and can run Docker-based workflows.
- Review environment variables and command templates before running on sensitive systems.
- Use isolated credentials and least-privilege tokens for API access.
