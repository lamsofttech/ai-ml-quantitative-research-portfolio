"""Validate the repository's CI, security and deployment workflow contracts."""

import argparse
import json
import shlex
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PYTHON_VERSIONS = {"3.10", "3.12", "3.14"}
PROJECTS = {
    "projects/01-numerical-methods",
    "projects/02-monte-carlo-option-pricing",
}
DOCKER_CONTEXTS = {".", "projects/02-monte-carlo-option-pricing"}
BANDIT_PATHS = [
    "projects/01-numerical-methods/src",
    "projects/02-monte-carlo-option-pricing/src",
    "projects/01-numerical-methods/app.py",
    "projects/02-monte-carlo-option-pricing/app",
    "spaces/portfolio-hub",
    "scripts",
]
WEEKLY_SECURITY_CRON = "23 14 * * 1"
PIP_AUDIT_VERSION = "2.9.0"
PIP_AUDIT_INSTALL_COMMAND = f"python -m pip install pip-audit=={PIP_AUDIT_VERSION}"
PIP_AUDIT_COMMAND = (
    'python -m pip_audit --strict --progress-spinner off "${{ matrix.project }}"'
)
DETECT_SECRETS_VERSION = "1.5.0"
DETECT_SECRETS_INSTALL_COMMAND = (
    f"python -m pip install detect-secrets=={DETECT_SECRETS_VERSION}"
)
DETECT_SECRETS_SCAN_COMMAND = (
    "git ls-files -z | xargs -0 -r detect-secrets-hook "
    "--baseline .secrets.baseline --no-verify --"
)
REQUIRED_SECRET_DETECTORS = {
    "AWSKeyDetector",
    "GitHubTokenDetector",
    "KeywordDetector",
    "OpenAIDetector",
    "PrivateKeyDetector",
}
DISABLED_ENTROPY_DETECTORS = {
    "Base64HighEntropyString",
    "HexHighEntropyString",
}
REVIEWED_SECRET_FALSE_POSITIVE = {
    "type": "Secret Keyword",
    "filename": "portfolio/agent-state.json",
    "hashed_secret": "d8c98ed2d4316037dcfabe8a999fd41452c6faf9",  # pragma: allowlist secret
    "is_verified": False,
    "is_secret": False,
}
PUBLISH_PATHS = [
    "spaces/portfolio-hub/**",
    "scripts/publish_huggingface.py",
    ".github/workflows/publish-huggingface.yml",
]
EXPECTED_HF_ENV_VALUE = "${{ secrets.HF_TOKEN }}"
EXPECTED_RECEIPT_ENV_VALUE = "${{ steps.publish.outputs.deployment_receipt }}"
EXPECTED_GITHUB_SHA_VALUE = "${{ github.sha }}"
PUBLISH_INSTALL_COMMAND = (
    'python -m pip install -e "projects/01-numerical-methods[dev]" '
    '-e "projects/02-monte-carlo-option-pricing[dev]" "huggingface_hub>=0.36,<2"'
)
PUBLISH_VALIDATE_COMMAND = (
    "python -m pytest projects/01-numerical-methods/tests "
    "projects/02-monte-carlo-option-pricing/tests "
    "python -m compileall -q spaces/portfolio-hub scripts/publish_huggingface.py"
)
PUBLISH_CREDENTIAL_COMMAND = (
    'if [ -z "$HF_TOKEN" ]; then '
    'echo "::error::Add the HF_TOKEN repository Actions secret with write access to '
    'the portfolio Space." exit 1 fi'
)
PUBLISH_RECEIPT_SUMMARY_COMMAND = (
    'if [ -z "$DEPLOYMENT_RECEIPT" ]; then '
    'echo "::error::Deployment receipt output is missing." '
    "exit 1 "
    "fi "
    "if ! python scripts/publish_huggingface.py --validate-receipt; then "
    'echo "::error::Deployment receipt failed schema validation." '
    "exit 1 "
    "fi "
    "{ "
    "echo '## Hugging Face deployment receipt' "
    "echo "
    "echo '```json' "
    'echo "$DEPLOYMENT_RECEIPT" '
    "echo '```' "
    "echo "
    "echo 'Upload receipt only; Space build and runtime require separate verification.' "
    '} >> "$GITHUB_STEP_SUMMARY"'
)


class WorkflowContractError(ValueError):
    """A workflow no longer provides a required portfolio check."""


def _mapping(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise WorkflowContractError(f"{label} must be a mapping")
    return value


def _steps(job: dict, label: str) -> list[dict]:
    steps = job.get("steps")
    if not isinstance(steps, list) or not steps:
        raise WorkflowContractError(f"{label}.steps must be a non-empty list")
    if any(not isinstance(step, dict) for step in steps):
        raise WorkflowContractError(f"{label}.steps must contain mappings")
    return steps


def _require_command(steps: list[dict], expected: str, label: str, job: dict) -> dict:
    for step in steps:
        run = step.get("run")
        if isinstance(run, str) and " ".join(run.split()) == expected:
            _require_blocking_gate(job, step, label)
            return step
    raise WorkflowContractError(f"{label} must run: {expected}")


def _require_action(steps: list[dict], expected: str, label: str, job: dict) -> dict:
    for step in steps:
        if step.get("uses") == expected:
            _require_blocking_gate(job, step, label)
            return step
    raise WorkflowContractError(f"{label} must use {expected}")


def _require_read_only_permissions(workflow: dict, label: str) -> None:
    permissions = _mapping(workflow.get("permissions"), f"{label}.permissions")
    if permissions != {"contents": "read"}:
        raise WorkflowContractError(f"{label}.permissions must be contents: read")


def _require_triggers(workflow: dict, label: str, *, weekly_security: bool = False) -> None:
    # PyYAML follows YAML 1.1 and loads the unquoted key `on` as boolean True.
    triggers = _mapping(workflow.get("on", workflow.get(True)), f"{label}.on")
    expected_names = {"push", "pull_request", "workflow_dispatch"}
    if weekly_security:
        expected_names.add("schedule")
    if set(triggers) != expected_names:
        raise WorkflowContractError(
            f"{label} must trigger on main pushes, pull requests and manual dispatch"
            + (" plus the weekly Security schedule" if weekly_security else "")
        )
    push = _mapping(triggers.get("push"), f"{label}.on.push")
    if push != {"branches": ["main"]}:
        raise WorkflowContractError(f"{label} push trigger must cover only the main branch")
    for trigger in ("pull_request", "workflow_dispatch"):
        if triggers.get(trigger) not in (None, {}):
            raise WorkflowContractError(f"{label} {trigger} trigger must be unrestricted")
    if weekly_security and triggers.get("schedule") != [{"cron": WEEKLY_SECURITY_CRON}]:
        raise WorkflowContractError(
            f"{label} schedule must retain weekly cron {WEEKLY_SECURITY_CRON}"
        )


def _require_publish_triggers(workflow: dict) -> None:
    label = "Hugging Face publish workflow"
    triggers = _mapping(workflow.get("on", workflow.get(True)), f"{label}.on")
    if set(triggers) != {"push", "workflow_dispatch"}:
        raise WorkflowContractError(
            f"{label} must trigger only on scoped main pushes and manual dispatch"
        )
    push = _mapping(triggers.get("push"), f"{label}.on.push")
    if push.get("branches") != ["main"] or push.get("paths") != PUBLISH_PATHS:
        raise WorkflowContractError(
            f"{label} push trigger must cover only main and the three deployment paths"
        )
    if set(push) != {"branches", "paths"}:
        raise WorkflowContractError(f"{label} push trigger must not add other filters")
    if triggers.get("workflow_dispatch") not in (None, {}):
        raise WorkflowContractError(f"{label} workflow_dispatch trigger must be unrestricted")


def _named_step(steps: list[dict], name: str, label: str, job: dict) -> tuple[int, dict]:
    matches = [(index, step) for index, step in enumerate(steps) if step.get("name") == name]
    if len(matches) != 1:
        raise WorkflowContractError(f"{label} must contain exactly one step named {name!r}")
    index, step = matches[0]
    _require_blocking_gate(job, step, label)
    return index, step


def _reject_matrix_exclusions(matrix: dict, label: str) -> None:
    exclusions = matrix.get("exclude")
    if exclusions not in (None, []):
        raise WorkflowContractError(f"{label} must not exclude required combinations")


def _require_blocking_gate(job: dict, step: dict, label: str) -> None:
    if job.get("continue-on-error") not in (None, False):
        raise WorkflowContractError(f"{label} job must remain a blocking gate")
    if step.get("continue-on-error") not in (None, False):
        raise WorkflowContractError(f"{label} step must remain a blocking gate")
    if job.get("if") not in (None, True):
        raise WorkflowContractError(f"{label} job must not be conditionally disabled")
    if step.get("if") not in (None, True):
        raise WorkflowContractError(f"{label} step must not be conditionally disabled")


def validate_ci_workflow(workflow: object) -> None:
    """Raise WorkflowContractError when required CI coverage is missing."""
    workflow = _mapping(workflow, "CI workflow")
    _require_triggers(workflow, "CI workflow")
    _require_read_only_permissions(workflow, "CI workflow")
    jobs = _mapping(workflow.get("jobs"), "CI workflow.jobs")

    catalog = _mapping(jobs.get("catalog"), "CI workflow.jobs.catalog")
    catalog_steps = _steps(catalog, "CI workflow.jobs.catalog")
    checkout = _require_action(catalog_steps, "actions/checkout@v4", "catalog job", catalog)
    checkout_with = _mapping(checkout.get("with"), "catalog checkout.with")
    if checkout_with.get("fetch-depth") != 0:
        raise WorkflowContractError("catalog checkout must use fetch-depth: 0")
    setup = _require_action(catalog_steps, "actions/setup-python@v5", "catalog job", catalog)
    if _mapping(setup.get("with"), "catalog setup-python.with").get("python-version") != "3.12":
        raise WorkflowContractError("catalog job must use Python 3.12")
    for command in (
        "python -m pip install -r requirements-dev.txt",
        "python scripts/validate_catalog.py",
        "python -O scripts/validate_catalog.py",
        "python scripts/validate_case_study_links.py",
        "python scripts/validate_case_study_evidence.py",
        "python scripts/validate_evidence_provenance.py --verify-git-sources",
        "python scripts/validate_workflow_contract.py",
        "python -m unittest discover -s scripts/tests -v",
        "python -m ruff check scripts",
    ):
        _require_command(catalog_steps, command, "catalog job", catalog)

    python_job = _mapping(jobs.get("python"), "CI workflow.jobs.python")
    strategy = _mapping(python_job.get("strategy"), "python job.strategy")
    if strategy.get("fail-fast") is not False:
        raise WorkflowContractError("python job.strategy.fail-fast must be false")
    matrix = _mapping(strategy.get("matrix"), "python job.strategy.matrix")
    _reject_matrix_exclusions(matrix, "python matrix")
    if set(matrix.get("python-version", [])) != PYTHON_VERSIONS:
        raise WorkflowContractError("python matrix must cover Python 3.10, 3.12 and 3.14")
    if set(matrix.get("project", [])) != PROJECTS:
        raise WorkflowContractError("python matrix must cover Projects 01 and 02 independently")
    python_steps = _steps(python_job, "CI workflow.jobs.python")
    _require_action(python_steps, "actions/checkout@v4", "python job", python_job)
    python_setup = _require_action(
        python_steps, "actions/setup-python@v5", "python job", python_job
    )
    if _mapping(python_setup.get("with"), "python setup-python.with").get(
        "python-version"
    ) != "${{ matrix.python-version }}":
        raise WorkflowContractError("python job must install each matrix Python version")
    for command in (
        'python -m pip install -e "${{ matrix.project }}[dev]" -r requirements-dev.txt',
        'python -m ruff check "${{ matrix.project }}"',
        'python -m pytest "${{ matrix.project }}/tests"',
    ):
        _require_command(python_steps, command, "python job", python_job)

    docker_job = _mapping(jobs.get("docker"), "CI workflow.jobs.docker")
    docker_strategy = _mapping(docker_job.get("strategy"), "docker job.strategy")
    if docker_strategy.get("fail-fast") is not False:
        raise WorkflowContractError("docker job.strategy.fail-fast must be false")
    docker_matrix = _mapping(docker_strategy.get("matrix"), "docker job.strategy.matrix")
    _reject_matrix_exclusions(docker_matrix, "docker matrix")
    if set(docker_matrix.get("context", [])) != DOCKER_CONTEXTS:
        raise WorkflowContractError("docker matrix must cover the root and Project 02 contexts")
    docker_steps = _steps(docker_job, "CI workflow.jobs.docker")
    _require_action(docker_steps, "actions/checkout@v4", "docker job", docker_job)
    _require_command(
        docker_steps,
        'docker build --tag portfolio-validation:local "${{ matrix.context }}"',
        "docker job",
        docker_job,
    )


def validate_security_workflow(workflow: object) -> None:
    """Raise WorkflowContractError when required security coverage is missing."""
    workflow = _mapping(workflow, "Security workflow")
    _require_triggers(workflow, "Security workflow", weekly_security=True)
    _require_read_only_permissions(workflow, "Security workflow")
    jobs = _mapping(workflow.get("jobs"), "Security workflow.jobs")
    bandit = _mapping(jobs.get("bandit"), "Security workflow.jobs.bandit")
    steps = _steps(bandit, "Security workflow.jobs.bandit")
    _require_action(steps, "actions/checkout@v4", "bandit job", bandit)
    setup = _require_action(steps, "actions/setup-python@v5", "bandit job", bandit)
    if _mapping(setup.get("with"), "bandit setup-python.with").get("python-version") != "3.12":
        raise WorkflowContractError("bandit job must use Python 3.12")
    _require_command(steps, "python -m pip install bandit==1.9.4", "bandit job", bandit)
    scan_steps = [
        step
        for step in steps
        if isinstance(step.get("run"), str)
        and " ".join(step["run"].split()).startswith("python -m bandit ")
    ]
    if len(scan_steps) != 1:
        raise WorkflowContractError("bandit job must contain exactly one Bandit scan")
    scan_step = scan_steps[0]
    _require_blocking_gate(bandit, scan_step, "bandit scan")
    scan = " ".join(scan_step["run"].split())
    expected_scan = [
        "python",
        "-m",
        "bandit",
        "-r",
        *BANDIT_PATHS,
        "--exclude",
        "scripts/tests",
        "--severity-level",
        "medium",
    ]
    if shlex.split(scan) != expected_scan:
        raise WorkflowContractError(
            "bandit scan must cover production Projects 01/02, apps, Space and scripts; "
            "exclude scripts/tests; and fail at medium severity"
        )

    audit = _mapping(
        jobs.get("dependency-audit"), "Security workflow.jobs.dependency-audit"
    )
    if audit.get("runs-on") != "ubuntu-latest":
        raise WorkflowContractError("dependency-audit job must run on ubuntu-latest")
    audit_strategy = _mapping(audit.get("strategy"), "dependency-audit job.strategy")
    if audit_strategy.get("fail-fast") is not False:
        raise WorkflowContractError("dependency-audit job.strategy.fail-fast must be false")
    audit_matrix = _mapping(
        audit_strategy.get("matrix"), "dependency-audit job.strategy.matrix"
    )
    _reject_matrix_exclusions(audit_matrix, "dependency-audit matrix")
    if set(audit_matrix) != {"project"} or set(audit_matrix.get("project", [])) != PROJECTS:
        raise WorkflowContractError(
            "dependency-audit matrix must cover Projects 01 and 02 independently"
        )
    audit_steps = _steps(audit, "Security workflow.jobs.dependency-audit")
    _require_action(audit_steps, "actions/checkout@v4", "dependency-audit job", audit)
    audit_setup = _require_action(
        audit_steps, "actions/setup-python@v5", "dependency-audit job", audit
    )
    if _mapping(audit_setup.get("with"), "dependency-audit setup-python.with").get(
        "python-version"
    ) != "3.12":
        raise WorkflowContractError("dependency-audit job must use Python 3.12")
    _require_command(audit_steps, PIP_AUDIT_INSTALL_COMMAND, "dependency-audit job", audit)
    _require_command(audit_steps, PIP_AUDIT_COMMAND, "dependency-audit job", audit)

    secret_scan = _mapping(jobs.get("secret-scan"), "Security workflow.jobs.secret-scan")
    if secret_scan.get("runs-on") != "ubuntu-latest":
        raise WorkflowContractError("secret-scan job must run on ubuntu-latest")
    secret_steps = _steps(secret_scan, "Security workflow.jobs.secret-scan")
    _require_action(secret_steps, "actions/checkout@v4", "secret-scan job", secret_scan)
    secret_setup = _require_action(
        secret_steps, "actions/setup-python@v5", "secret-scan job", secret_scan
    )
    if _mapping(secret_setup.get("with"), "secret-scan setup-python.with").get(
        "python-version"
    ) != "3.12":
        raise WorkflowContractError("secret-scan job must use Python 3.12")
    _require_command(
        secret_steps, DETECT_SECRETS_INSTALL_COMMAND, "secret-scan job", secret_scan
    )
    _require_command(
        secret_steps, DETECT_SECRETS_SCAN_COMMAND, "secret-scan job", secret_scan
    )


def validate_secret_baseline(baseline: object) -> None:
    """Reject unreviewed secret-scan exceptions or weaker detector settings."""
    baseline = _mapping(baseline, "Secret baseline")
    if baseline.get("version") != DETECT_SECRETS_VERSION:
        raise WorkflowContractError(
            f"Secret baseline must use detect-secrets {DETECT_SECRETS_VERSION}"
        )
    plugins = baseline.get("plugins_used")
    if not isinstance(plugins, list) or any(not isinstance(item, dict) for item in plugins):
        raise WorkflowContractError("Secret baseline plugins_used must contain mappings")
    plugin_names = [item.get("name") for item in plugins]
    if len(plugin_names) != len(set(plugin_names)):
        raise WorkflowContractError("Secret baseline detector names must be unique")
    if not REQUIRED_SECRET_DETECTORS.issubset(plugin_names):
        raise WorkflowContractError(
            "Secret baseline must retain AWS, GitHub, keyword, OpenAI and private-key detectors"
        )
    if DISABLED_ENTROPY_DETECTORS.intersection(plugin_names):
        raise WorkflowContractError(
            "Secret baseline must keep generic entropy detectors disabled for hash-heavy evidence"
        )
    results = _mapping(baseline.get("results"), "Secret baseline.results")
    if set(results) != {"portfolio/agent-state.json"}:
        raise WorkflowContractError(
            "Secret baseline must contain only the reviewed agent-state documentation exception"
        )
    findings = results["portfolio/agent-state.json"]
    if not isinstance(findings, list) or len(findings) != 1:
        raise WorkflowContractError(
            "Secret baseline must contain exactly one reviewed false positive"
        )
    finding = _mapping(findings[0], "Secret baseline reviewed finding")
    for key, expected in REVIEWED_SECRET_FALSE_POSITIVE.items():
        if finding.get(key) != expected:
            raise WorkflowContractError(
                "Secret baseline exception must remain the reviewed HF_TOKEN documentation false positive"
            )
    if not isinstance(finding.get("line_number"), int) or finding["line_number"] < 1:
        raise WorkflowContractError("Secret baseline exception must retain a source line number")


def validate_publish_workflow(workflow: object) -> None:
    """Raise WorkflowContractError when safe Hugging Face publishing drifts."""
    label = "Hugging Face publish workflow"
    workflow = _mapping(workflow, label)
    _require_publish_triggers(workflow)
    _require_read_only_permissions(workflow, label)
    concurrency = _mapping(workflow.get("concurrency"), f"{label}.concurrency")
    if concurrency != {
        "group": "huggingface-portfolio-publish",
        "cancel-in-progress": False,
    }:
        raise WorkflowContractError(
            f"{label} must serialize deployments without cancelling one in progress"
        )
    if "HF_TOKEN" in _mapping(workflow.get("env", {}), f"{label}.env"):
        raise WorkflowContractError(f"{label} must not expose HF_TOKEN at workflow scope")

    jobs = _mapping(workflow.get("jobs"), f"{label}.jobs")
    if set(jobs) != {"publish"}:
        raise WorkflowContractError(f"{label} must contain exactly one publish job")
    publish = _mapping(jobs.get("publish"), f"{label}.jobs.publish")
    if "permissions" in publish:
        raise WorkflowContractError(
            f"{label} publish job must inherit read-only workflow permissions"
        )
    if publish.get("runs-on") != "ubuntu-latest":
        raise WorkflowContractError(f"{label} publish job must run on ubuntu-latest")
    if publish.get("timeout-minutes") != 20:
        raise WorkflowContractError(f"{label} publish job must retain its 20-minute timeout")
    if "HF_TOKEN" in _mapping(publish.get("env", {}), f"{label}.jobs.publish.env"):
        raise WorkflowContractError(f"{label} must not expose HF_TOKEN at job scope")

    steps = _steps(publish, f"{label}.jobs.publish")
    checkout = _require_action(steps, "actions/checkout@v4", "publish job", publish)
    setup = _require_action(steps, "actions/setup-python@v5", "publish job", publish)
    if _mapping(setup.get("with"), "publish setup-python.with").get(
        "python-version"
    ) != "3.11":
        raise WorkflowContractError(f"{label} publish job must use Python 3.11")

    credential_index, credential = _named_step(
        steps, "Check deployment credential", "publish credential check", publish
    )
    install_index, install = _named_step(
        steps, "Install project validation tools", "publish install", publish
    )
    validate_index, validate = _named_step(
        steps, "Validate project packages and Space syntax", "publish validation", publish
    )
    upload_index, upload = _named_step(
        steps, "Publish Space source", "publish upload", publish
    )
    receipt_index, receipt = _named_step(
        steps, "Record deployment receipt", "publish receipt summary", publish
    )
    if not (
        steps.index(checkout)
        < steps.index(setup)
        < credential_index
        < install_index
        < validate_index
        < upload_index
        < receipt_index
    ):
        raise WorkflowContractError(
            f"{label} must validate both projects before upload and record its receipt after upload"
        )

    if upload.get("id") != "publish":
        raise WorkflowContractError("publish upload must retain id: publish for receipt output")
    if _mapping(receipt.get("env"), "publish receipt summary.env") != {
        "DEPLOYMENT_RECEIPT": EXPECTED_RECEIPT_ENV_VALUE,
        "EXPECTED_GITHUB_SHA": EXPECTED_GITHUB_SHA_VALUE,
    }:
        raise WorkflowContractError(
            "publish receipt summary must receive only the upload receipt and workflow GitHub SHA"
        )

    for step, step_label in ((credential, "credential check"), (upload, "upload")):
        if _mapping(step.get("env"), f"publish {step_label}.env") != {
            "HF_TOKEN": EXPECTED_HF_ENV_VALUE
        }:
            raise WorkflowContractError(
                f"publish {step_label} must receive only HF_TOKEN from repository secrets"
            )
    token_steps = [
        step
        for step in steps
        if "HF_TOKEN" in _mapping(step.get("env", {}), "publish step.env")
    ]
    if token_steps != [credential, upload]:
        raise WorkflowContractError(
            f"{label} must expose HF_TOKEN only to the credential and upload steps"
        )

    expected_commands = (
        (credential, PUBLISH_CREDENTIAL_COMMAND, "publish credential check"),
        (install, PUBLISH_INSTALL_COMMAND, "publish install"),
        (validate, PUBLISH_VALIDATE_COMMAND, "publish validation"),
        (upload, "python scripts/publish_huggingface.py", "publish upload"),
        (receipt, PUBLISH_RECEIPT_SUMMARY_COMMAND, "publish receipt summary"),
    )
    for step, expected, step_label in expected_commands:
        command = step.get("run")
        if not isinstance(command, str) or " ".join(command.split()) != expected:
            raise WorkflowContractError(f"{step_label} must run: {expected}")

def _load_yaml(path: Path) -> object:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ci", type=Path, default=ROOT / ".github/workflows/ci.yml")
    parser.add_argument(
        "--security", type=Path, default=ROOT / ".github/workflows/security.yml"
    )
    parser.add_argument(
        "--publish",
        type=Path,
        default=ROOT / ".github/workflows/publish-huggingface.yml",
    )
    parser.add_argument(
        "--secret-baseline", type=Path, default=ROOT / ".secrets.baseline"
    )
    args = parser.parse_args()
    try:
        validate_ci_workflow(_load_yaml(args.ci))
        validate_security_workflow(_load_yaml(args.security))
        validate_secret_baseline(_load_json(args.secret_baseline))
        validate_publish_workflow(_load_yaml(args.publish))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as error:
        print(f"Workflow contract validation failed: {error}", file=sys.stderr)
        return 2
    print(
        "Workflow contract valid: CI/Security triggers, weekly Security schedule, "
        "3 Python versions, 2 projects, 2 Docker contexts, provenance, Bandit, "
        "dependency auditing, reviewed secret scanning and scoped Hugging Face publishing"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
