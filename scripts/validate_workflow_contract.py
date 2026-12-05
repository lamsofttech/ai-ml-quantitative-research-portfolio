"""Validate the repository's CI and security workflow contract."""

import argparse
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
    """Raise WorkflowContractError when required Bandit coverage is missing."""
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


def _load_yaml(path: Path) -> object:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ci", type=Path, default=ROOT / ".github/workflows/ci.yml")
    parser.add_argument(
        "--security", type=Path, default=ROOT / ".github/workflows/security.yml"
    )
    args = parser.parse_args()
    try:
        validate_ci_workflow(_load_yaml(args.ci))
        validate_security_workflow(_load_yaml(args.security))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as error:
        print(f"Workflow contract validation failed: {error}", file=sys.stderr)
        return 2
    print(
        "Workflow contract valid: main/PR/manual triggers, weekly Security schedule, "
        "3 Python versions, 2 projects, 2 Docker contexts, provenance and Bandit scope"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
