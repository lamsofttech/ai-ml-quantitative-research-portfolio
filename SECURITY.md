# Security policy

Do not commit API keys, access tokens, credentials, private datasets, or personally identifiable information. Use environment variables and provide a safe `.env.example` when configuration is required. Report a suspected vulnerability privately through GitHub Security Advisories rather than a public issue.

The Security workflow scans every Git-tracked file with pinned `detect-secrets` rules for known credential formats, private keys and secret keywords. Network verification is disabled so the scan never sends a candidate credential to an external service. `.secrets.baseline` is intentionally exception-free, and the workflow contract rejects new suppressions. Generic hex/base64 entropy detectors are disabled because reproducibility evidence intentionally contains many commit and SHA-256 hashes. Any candidate must be removed or documented without weakening the baseline; actual credential values must never be allowlisted.

