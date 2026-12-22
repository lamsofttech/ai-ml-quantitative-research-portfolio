# Security policy

Do not commit API keys, access tokens, credentials, private datasets, or personally identifiable information. Use environment variables and provide a safe `.env.example` when configuration is required. Report a suspected vulnerability privately through GitHub Security Advisories rather than a public issue.

The Security workflow scans every Git-tracked file with pinned `detect-secrets` rules for known credential formats, private keys and secret keywords. Network verification is disabled so the scan never sends a candidate credential to an external service. `.secrets.baseline` contains one reviewed false positive for the literal `HF_TOKEN` variable name in portfolio state documentation; actual credential values are never allowlisted. Generic hex/base64 entropy detectors are disabled because reproducibility evidence intentionally contains many commit and SHA-256 hashes. New baseline exceptions require explicit review and corresponding contract-test changes.

