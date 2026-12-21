# Validating the portfolio

CI checks that the numerical-methods and option-pricing projects remain usable as independent packages. It does not establish forecasting accuracy, trading profitability, or research novelty.

## Local checks (Python 3.12)
From the repository root, activate a fresh virtual environment, then run:

```bash
python -m pip install -e "projects/01-numerical-methods[dev]" -e "projects/02-monte-carlo-option-pricing[dev]" -r requirements-dev.txt
python -m pytest projects/01-numerical-methods/tests
python -m pytest projects/02-monte-carlo-option-pricing/tests
python -m ruff check projects/01-numerical-methods projects/02-monte-carlo-option-pricing scripts
python scripts/validate_catalog.py
python -O scripts/validate_catalog.py
python scripts/validate_workflow_contract.py
python -m unittest discover -s scripts/tests -v
```

The CI Python matrix installs each project separately on Python 3.10, 3.12 and 3.14. Its catalog job checks the five-project catalog and scripts. Its Docker matrix builds the root numerical demo and the project 02 Streamlit image without publishing images. `validate_workflow_contract.py` statically checks that main-branch push, pull-request and manual triggers, those matrix entries, blocking project test commands, provenance verification and Docker contexts remain configured. It also checks that Hugging Face publishing is limited to manual dispatch or main-branch changes to the three deployment paths, validates both active projects before upload, and exposes `HF_TOKEN` only to its blocking credential-check and upload steps. Passing these local checks on 3.12 does not execute the other Python versions, Docker builds or a Hugging Face upload.

## Security scope
The Security workflow runs Bandit 1.9.4 over production source, app code and scripts, failing on medium/high severity findings. It excludes test directories by scanning explicit production paths. A second blocking matrix runs pip-audit 2.9.0 with strict dependency collection against the base runtime dependencies of Projects 01 and 02 independently. The workflow-contract validator protects the weekly Monday schedule, pinned scanner versions, both project entries, strict audit command, production paths, test exclusion and non-bypassable gates with mutation tests. Local audits on 2026-12-21 reported no known vulnerabilities for either project.

These checks are bounded evidence, not a guarantee that dependencies remain safe. The audit resolves the versions allowed by each project's current ranges rather than checking a lockfile or SBOM, does not include optional app/development extras and depends on the vulnerability database available at execution time. Static workflow validation proves configuration presence, not that a hosted runner executed either scanner. Secret scanning is not implemented; Dependabot remains configured separately. The catalog validator uses explicit errors that remain active under python -O. Its regression suite verifies malformed metadata, duplicate IDs/paths, invalid category references, missing directories and command-line failures in normal and optimized execution. Catalog errors print a diagnostic and return exit code 2; successful validation returns 0. Test code in scripts/tests is explicitly excluded from the production Bandit scan.

To reproduce the security gate:
```bash
python -m pip install bandit==1.9.4
python -m bandit -r projects/01-numerical-methods/src projects/02-monte-carlo-option-pricing/src projects/01-numerical-methods/app.py projects/02-monte-carlo-option-pricing/app spaces/portfolio-hub scripts --exclude scripts/tests --severity-level medium
```

## Deployment evidence
A GitHub commit, successful Actions run, Hugging Face upload, successful Space build and working application are separate checks. A Space reporting RUNNING does not show that it contains the latest GitHub code. When package source changes, test it before updating the Space dependency commit pins.

The publish-workflow contract proves that the workflow references the repository secret safely and fails when the token is empty. Regression tests prove the publish entry point reports the missing-token blocker before importing the optional Hugging Face client, rejects a missing or malformed `GITHUB_SHA`, rejects each missing required Space file and rejects symbolic links in each required file position before constructing a client or attempting an upload. Rejecting symbolic links prevents an allowlisted filename from redirecting the publisher to content outside the reviewed Space source. Requiring a lowercase 40-character Git revision makes the upload commit message identify the exact validated GitHub source and prints a deterministic GitHub commit link for later reconciliation. Before upload, the publisher reads and validates the Space's current `main` revision and supplies it as `parent_commit`; Hugging Face rejects the commit if `main` changed concurrently, preventing a stale run from silently overwriting newer Space work. Missing or malformed parent revisions block before upload. With a fully mocked client, the tests also prove the publisher targets the intended Space using only `spaces/portfolio-hub/README.md`, `app.py` and `requirements.txt`. A success message requires a returned commit URL for that exact Space and a separate lowercase 40-character commit hash; the URL suffix and returned hash must agree. Successful output includes a compact JSON deployment receipt that reconciles the validated GitHub source, pre-upload Hugging Face parent, resulting Hugging Face commit and exact Space URL while explicitly marking Space build and runtime as unverified. In Actions, the publisher writes this receipt to the upload step output and the next blocking step renders it in the job summary with the same build/runtime caveat. Before writing, that step binds the receipt to the workflow's exact GitHub SHA and validates the complete version-1 schema: exact field set, repository identity, lowercase commit hashes, matching Hugging Face URL/hash, duplicate-free JSON and strictly typed stage flags that keep build/runtime false. Empty, malformed, extra-field, wrong-source and false-stage receipts fail without echoing rejected content. Shell-level regressions execute the real workflow command for failure and success paths. The contract compares the step's complete normalized command, including the schema validator and exact append to `GITHUB_STEP_SUMMARY`; an independent mutation that preserves every marker but disconnects the append must fail. Missing hashes, malformed or uppercase hashes, URL/hash mismatches, missing URLs, wrong hosts, wrong Spaces, malformed URL identifiers and query-bearing URLs become the same credential-safe failure and are never echoed. The mocked failure paths perform no network request. GitHub does not reveal a secret's value to this validator, so these checks cannot prove that `HF_TOKEN` exists, is valid or can write to the Space; a validated upload response, step output and job summary also do not prove that the Space built or runs that revision.

Focused Space-source regressions verify that malformed Neville number text still becomes a user-facing input error while unexpected internal exceptions propagate instead of being mislabeled as user mistakes. The tests compile only the two dependency-light functions from the version-controlled Space source, so they exercise the real input boundary without importing Gradio or launching the full app. Full-repository Ruff now passes; this focused check is not a full browser, Gradio-launch or deployed-runtime test.

On November 12, 2026, GitHub's publish job annotation said the account was locked due to a billing issue. No job steps ran. This prevents Actions-based validation and publishing; it does not establish whether HF_TOKEN exists or is valid. Repository owners must resolve that account issue outside this code change. Existing Space runtime metadata reported RUNNING at commit 40efb957fa2f67f3100d16421a1ffc583fd1ebeb; no upload was performed.

## 10-15 minute reading exercise
Read .github/workflows/ci.yml and the two project test directories. Find one mathematical property tested in each project, then explain how the CI matrix rechecks those properties on a new commit.
Question: Why can all local tests pass while the GitHub badge and Hugging Face deployment still fail?

## Catalog validation under optimization
Run `python scripts/validate_catalog.py --catalog path/to/catalog.yml` to validate another catalog against directories in this repository. Counts remain fixed at five projects and nine categories to preserve the current roadmap. `assert` is appropriate inside tests, but operational validation must use explicit error handling because Python can remove assertions with `-O`.

Read scripts/validate_catalog.py and scripts/tests/test_validate_catalog.py for 10-15 minutes. Trace one malformed catalog through the CLI to its error message and nonzero exit status. Question: Why is a normal-mode success test insufficient to prove that invalid data is rejected under optimization?
