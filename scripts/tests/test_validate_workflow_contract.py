"""Mutation tests for the repository's CI, security and publish workflows."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = "a" * 40
HF_COMMIT_SHA = "b" * 40
HF_PARENT_SHA = "d" * 40
VALID_RECEIPT = json.dumps(
    {
        "github_source_sha": SOURCE_SHA,
        "hf_commit_sha": HF_COMMIT_SHA,
        "hf_commit_url": (
            "https://huggingface.co/spaces/nyakslamo/"
            "ai-ml-quantitative-research-portfolio/commit/" + HF_COMMIT_SHA
        ),
        "hf_parent_sha": HF_PARENT_SHA,
        "schema_version": 1,
        "space_repo_id": "nyakslamo/ai-ml-quantitative-research-portfolio",
        "stages": {
            "github_source_validated": True,
            "hf_upload_returned_commit": True,
            "runtime_verified": False,
            "space_build_verified": False,
        },
    },
    sort_keys=True,
    separators=(",", ":"),
)
SCRIPT = ROOT / "scripts" / "validate_workflow_contract.py"
SPEC = importlib.util.spec_from_file_location("validate_workflow_contract", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class WorkflowContractTests(unittest.TestCase):
    def setUp(self):
        self.ci = yaml.safe_load(
            (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        )
        self.security = yaml.safe_load(
            (ROOT / ".github/workflows/security.yml").read_text(encoding="utf-8")
        )
        self.secret_baseline = json.loads(
            (ROOT / ".secrets.baseline").read_text(encoding="utf-8")
        )
        self.publish = yaml.safe_load(
            (ROOT / ".github/workflows/publish-huggingface.yml").read_text(
                encoding="utf-8"
            )
        )

    def test_repository_workflows_are_valid(self):
        MODULE.validate_ci_workflow(self.ci)
        MODULE.validate_security_workflow(self.security)
        MODULE.validate_secret_baseline(self.secret_baseline)
        MODULE.validate_publish_workflow(self.publish)

    def test_publish_trigger_is_limited_to_main_and_deployment_paths(self):
        self.publish[True]["push"]["paths"].pop()
        with self.assertRaisesRegex(ValueError, "three deployment paths"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_workflow_rejects_pull_requests(self):
        self.publish[True]["pull_request"] = None
        with self.assertRaisesRegex(ValueError, "only on scoped main pushes"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_upload_requires_repository_secret_handoff(self):
        upload = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Publish Space source"
        )
        upload["env"]["HF_TOKEN"] = "plain-text-token"
        with self.assertRaisesRegex(ValueError, "from repository secrets"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_secret_is_not_exposed_at_job_scope(self):
        self.publish["jobs"]["publish"]["env"] = {
            "HF_TOKEN": "${{ secrets.HF_TOKEN }}"
        }
        with self.assertRaisesRegex(ValueError, "not expose HF_TOKEN at job scope"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_job_cannot_override_read_only_permissions(self):
        self.publish["jobs"]["publish"]["permissions"] = {"contents": "write"}
        with self.assertRaisesRegex(ValueError, "inherit read-only workflow permissions"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_credential_check_must_fail_when_token_is_missing(self):
        credential = self.publish["jobs"]["publish"]["steps"][2]
        credential["run"] = 'echo "credential check skipped"'
        with self.assertRaisesRegex(ValueError, "publish credential check must run"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_must_validate_projects_before_upload(self):
        steps = self.publish["jobs"]["publish"]["steps"]
        steps[4], steps[5] = steps[5], steps[4]
        with self.assertRaisesRegex(ValueError, "validate both projects before upload"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_upload_cannot_suppress_failures(self):
        upload = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Publish Space source"
        )
        upload["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "step must remain a blocking gate"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_receipt_must_use_upload_step_output(self):
        steps = self.publish["jobs"]["publish"]["steps"]
        upload = next(step for step in steps if step.get("name") == "Publish Space source")
        upload["id"] = "renamed"
        with self.assertRaisesRegex(ValueError, "id: publish"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_receipt_must_bind_workflow_source_sha(self):
        receipt = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Record deployment receipt"
        )
        receipt["env"]["EXPECTED_GITHUB_SHA"] = "${{ github.ref }}"
        with self.assertRaisesRegex(ValueError, "workflow GitHub SHA"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_receipt_must_reach_job_summary_with_stage_caveat(self):
        receipt = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Record deployment receipt"
        )
        receipt["run"] = 'echo "$DEPLOYMENT_RECEIPT"'
        with self.assertRaisesRegex(ValueError, "GITHUB_STEP_SUMMARY"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_receipt_summary_append_cannot_be_disconnected(self):
        receipt = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Record deployment receipt"
        )
        receipt["run"] = receipt["run"].replace(
            '} >> "$GITHUB_STEP_SUMMARY"',
            '} # "$GITHUB_STEP_SUMMARY"',
        )
        with self.assertRaisesRegex(ValueError, "publish receipt summary must run"):
            MODULE.validate_publish_workflow(self.publish)

    def test_publish_receipt_summary_rejects_missing_or_invalid_json(self):
        receipt = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Record deployment receipt"
        )
        cases = (
            ("", "Deployment receipt output is missing."),
            (
                '{"token":"test-token"',
                "Deployment receipt failed schema validation.",
            ),
            (
                '{"token":"test-token"}',
                "Deployment receipt failed schema validation.",
            ),
        )
        for value, expected_error in cases:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                summary = Path(directory) / "summary.md"
                env = os.environ.copy()
                env.update(
                    {
                        "DEPLOYMENT_RECEIPT": value,
                        "EXPECTED_GITHUB_SHA": SOURCE_SHA,
                        "GITHUB_STEP_SUMMARY": str(summary),
                    }
                )
                result = subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", receipt["run"]],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected_error, result.stdout)
                self.assertNotIn("test-token", result.stdout + result.stderr)
                self.assertFalse(summary.exists())

    def test_publish_receipt_summary_records_valid_json_and_stage_caveat(self):
        receipt = next(
            step
            for step in self.publish["jobs"]["publish"]["steps"]
            if step.get("name") == "Record deployment receipt"
        )
        value = VALID_RECEIPT
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.md"
            env = os.environ.copy()
            env.update(
                {
                    "DEPLOYMENT_RECEIPT": value,
                    "EXPECTED_GITHUB_SHA": SOURCE_SHA,
                    "GITHUB_STEP_SUMMARY": str(summary),
                }
            )
            result = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", receipt["run"]],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            content = summary.read_text(encoding="utf-8")
            self.assertIn(value, content)
            self.assertIn(
                "Space build and runtime require separate verification.", content
            )

    def test_publish_deployments_cannot_cancel_in_progress(self):
        self.publish["concurrency"]["cancel-in-progress"] = True
        with self.assertRaisesRegex(ValueError, "without cancelling one in progress"):
            MODULE.validate_publish_workflow(self.publish)

    def test_main_push_trigger_is_required(self):
        self.ci[True]["push"]["branches"] = ["develop"]
        with self.assertRaisesRegex(ValueError, "push trigger must cover only the main"):
            MODULE.validate_ci_workflow(self.ci)

    def test_pull_request_trigger_is_required(self):
        del self.ci[True]["pull_request"]
        with self.assertRaisesRegex(ValueError, "must trigger on main pushes"):
            MODULE.validate_ci_workflow(self.ci)

    def test_manual_dispatch_trigger_is_required(self):
        del self.ci[True]["workflow_dispatch"]
        with self.assertRaisesRegex(ValueError, "must trigger on main pushes"):
            MODULE.validate_ci_workflow(self.ci)

    def test_weekly_security_schedule_is_required(self):
        self.security[True]["schedule"] = [{"cron": "23 14 * * *"}]
        with self.assertRaisesRegex(ValueError, "schedule must retain weekly cron"):
            MODULE.validate_security_workflow(self.security)

    def test_missing_python_version_fails(self):
        self.ci["jobs"]["python"]["strategy"]["matrix"]["python-version"].pop()
        with self.assertRaisesRegex(ValueError, "Python 3.10, 3.12 and 3.14"):
            MODULE.validate_ci_workflow(self.ci)

    def test_missing_project_fails(self):
        self.ci["jobs"]["python"]["strategy"]["matrix"]["project"].pop()
        with self.assertRaisesRegex(ValueError, "Projects 01 and 02"):
            MODULE.validate_ci_workflow(self.ci)

    def test_python_matrix_exclusion_fails(self):
        self.ci["jobs"]["python"]["strategy"]["matrix"]["exclude"] = [
            {"python-version": "3.14"}
        ]
        with self.assertRaisesRegex(ValueError, "python matrix must not exclude"):
            MODULE.validate_ci_workflow(self.ci)

    def test_provenance_without_git_verification_fails(self):
        steps = self.ci["jobs"]["catalog"]["steps"]
        provenance = next(step for step in steps if "provenance.py" in step.get("run", ""))
        provenance["run"] = "python scripts/validate_evidence_provenance.py"
        with self.assertRaisesRegex(ValueError, "--verify-git-sources"):
            MODULE.validate_ci_workflow(self.ci)

    def test_python_test_step_cannot_suppress_failures(self):
        test = next(
            step for step in self.ci["jobs"]["python"]["steps"]
            if "pytest" in step.get("run", "")
        )
        test["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "step must remain a blocking gate"):
            MODULE.validate_ci_workflow(self.ci)

    def test_python_test_step_cannot_be_conditionally_disabled(self):
        test = next(
            step for step in self.ci["jobs"]["python"]["steps"]
            if "pytest" in step.get("run", "")
        )
        test["if"] = "${{ matrix.python-version != '3.14' }}"
        with self.assertRaisesRegex(ValueError, "step must not be conditionally disabled"):
            MODULE.validate_ci_workflow(self.ci)

    def test_python_job_cannot_suppress_failures(self):
        self.ci["jobs"]["python"]["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "job must remain a blocking gate"):
            MODULE.validate_ci_workflow(self.ci)

    def test_python_job_cannot_be_conditionally_disabled(self):
        self.ci["jobs"]["python"]["if"] = "${{ matrix.python-version != '3.14' }}"
        with self.assertRaisesRegex(ValueError, "job must not be conditionally disabled"):
            MODULE.validate_ci_workflow(self.ci)

    def test_missing_docker_context_fails(self):
        self.ci["jobs"]["docker"]["strategy"]["matrix"]["context"].pop()
        with self.assertRaisesRegex(ValueError, "root and Project 02"):
            MODULE.validate_ci_workflow(self.ci)

    def test_docker_matrix_exclusion_fails(self):
        self.ci["jobs"]["docker"]["strategy"]["matrix"]["exclude"] = [
            {"context": "projects/02-monte-carlo-option-pricing"}
        ]
        with self.assertRaisesRegex(ValueError, "docker matrix must not exclude"):
            MODULE.validate_ci_workflow(self.ci)

    def test_docker_publish_substitution_fails(self):
        steps = self.ci["jobs"]["docker"]["steps"]
        build = next(step for step in steps if step.get("run", "").startswith("docker build"))
        build["run"] = "docker push portfolio-validation:local"
        with self.assertRaisesRegex(ValueError, "docker build"):
            MODULE.validate_ci_workflow(self.ci)

    def test_missing_bandit_path_fails(self):
        security = copy.deepcopy(self.security)
        scan = next(
            step for step in security["jobs"]["bandit"]["steps"]
            if "python -m bandit" in step.get("run", "")
        )
        scan["run"] = scan["run"].replace("spaces/portfolio-hub ", "")
        with self.assertRaisesRegex(ValueError, "production Projects 01/02"):
            MODULE.validate_security_workflow(security)

    def test_security_checkout_must_use_immutable_commit(self):
        checkout = next(
            step
            for step in self.security["jobs"]["bandit"]["steps"]
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        checkout["uses"] = "actions/checkout@v4"
        with self.assertRaisesRegex(ValueError, "actions/checkout@[0-9a-f]{40}"):
            MODULE.validate_security_workflow(self.security)

    def test_security_setup_python_must_use_immutable_commit(self):
        setup = next(
            step
            for step in self.security["jobs"]["secret-scan"]["steps"]
            if str(step.get("uses", "")).startswith("actions/setup-python@")
        )
        setup["uses"] = "actions/setup-python@v5"
        with self.assertRaisesRegex(ValueError, "actions/setup-python@[0-9a-f]{40}"):
            MODULE.validate_security_workflow(self.security)

    def test_lower_bandit_threshold_fails(self):
        scan = next(
            step for step in self.security["jobs"]["bandit"]["steps"]
            if "python -m bandit" in step.get("run", "")
        )
        scan["run"] = scan["run"].replace("severity-level medium", "severity-level high")
        with self.assertRaisesRegex(ValueError, "medium severity"):
            MODULE.validate_security_workflow(self.security)

    def test_bandit_step_cannot_suppress_failures(self):
        scan = next(
            step for step in self.security["jobs"]["bandit"]["steps"]
            if "python -m bandit" in step.get("run", "")
        )
        scan["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "step must remain a blocking gate"):
            MODULE.validate_security_workflow(self.security)

    def test_bandit_job_cannot_suppress_failures(self):
        self.security["jobs"]["bandit"]["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "job must remain a blocking gate"):
            MODULE.validate_security_workflow(self.security)

    def test_bandit_step_cannot_be_conditionally_disabled(self):
        scan = next(
            step for step in self.security["jobs"]["bandit"]["steps"]
            if "python -m bandit" in step.get("run", "")
        )
        scan["if"] = "${{ false }}"
        with self.assertRaisesRegex(ValueError, "step must not be conditionally disabled"):
            MODULE.validate_security_workflow(self.security)

    def test_bandit_job_cannot_be_conditionally_disabled(self):
        self.security["jobs"]["bandit"]["if"] = "${{ false }}"
        with self.assertRaisesRegex(ValueError, "job must not be conditionally disabled"):
            MODULE.validate_security_workflow(self.security)

    def test_dependency_audit_matrix_cannot_omit_a_project(self):
        self.security["jobs"]["dependency-audit"]["strategy"]["matrix"][
            "project"
        ].pop()
        with self.assertRaisesRegex(ValueError, "Projects 01 and 02 independently"):
            MODULE.validate_security_workflow(self.security)

    def test_dependency_audit_must_pin_pip_audit(self):
        install = next(
            step
            for step in self.security["jobs"]["dependency-audit"]["steps"]
            if "pip install pip-audit" in step.get("run", "")
        )
        install["run"] = "python -m pip install pip-audit"
        with self.assertRaisesRegex(ValueError, "pip-audit==2.9.0"):
            MODULE.validate_security_workflow(self.security)

    def test_dependency_audit_must_resolve_strictly(self):
        audit = next(
            step
            for step in self.security["jobs"]["dependency-audit"]["steps"]
            if "python -m pip_audit" in step.get("run", "")
        )
        audit["run"] = audit["run"].replace("--strict ", "")
        with self.assertRaisesRegex(ValueError, "--strict"):
            MODULE.validate_security_workflow(self.security)

    def test_dependency_audit_cannot_suppress_failures(self):
        audit = next(
            step
            for step in self.security["jobs"]["dependency-audit"]["steps"]
            if "python -m pip_audit" in step.get("run", "")
        )
        audit["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "step must remain a blocking gate"):
            MODULE.validate_security_workflow(self.security)

    def test_secret_scan_must_pin_detect_secrets(self):
        install = next(
            step
            for step in self.security["jobs"]["secret-scan"]["steps"]
            if "pip install detect-secrets" in step.get("run", "")
        )
        install["run"] = "python -m pip install detect-secrets"
        with self.assertRaisesRegex(ValueError, "detect-secrets==1.5.0"):
            MODULE.validate_security_workflow(self.security)

    def test_secret_scan_must_cover_tracked_files(self):
        scan = next(
            step
            for step in self.security["jobs"]["secret-scan"]["steps"]
            if "detect-secrets-hook" in step.get("run", "")
        )
        scan["run"] = "detect-secrets-hook --baseline .secrets.baseline"
        with self.assertRaisesRegex(ValueError, "git ls-files -z"):
            MODULE.validate_security_workflow(self.security)

    def test_secret_scan_cannot_suppress_failures(self):
        scan = next(
            step
            for step in self.security["jobs"]["secret-scan"]["steps"]
            if "detect-secrets-hook" in step.get("run", "")
        )
        scan["continue-on-error"] = True
        with self.assertRaisesRegex(ValueError, "step must remain a blocking gate"):
            MODULE.validate_security_workflow(self.security)

    def test_secret_baseline_cannot_add_exceptions(self):
        self.secret_baseline["results"]["example.env"] = [
            {"type": "Secret Keyword", "is_secret": False, "line_number": 1}
        ]
        with self.assertRaisesRegex(ValueError, "remain exception-free"):
            MODULE.validate_secret_baseline(self.secret_baseline)

    def test_secret_baseline_must_retain_key_detectors(self):
        self.secret_baseline["plugins_used"] = [
            item
            for item in self.secret_baseline["plugins_used"]
            if item.get("name") != "GitHubTokenDetector"
        ]
        with self.assertRaisesRegex(ValueError, "retain AWS, GitHub"):
            MODULE.validate_secret_baseline(self.secret_baseline)

    def test_secret_baseline_cannot_enable_generic_entropy_detectors(self):
        self.secret_baseline["plugins_used"].append(
            {"name": "HexHighEntropyString", "limit": 3.0}
        )
        with self.assertRaisesRegex(ValueError, "generic entropy detectors disabled"):
            MODULE.validate_secret_baseline(self.secret_baseline)

    def test_cli_valid_in_normal_and_optimized_python(self):
        for flags in ([], ["-O"]):
            result = subprocess.run(
                [sys.executable, *flags, str(SCRIPT)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Workflow contract valid", result.stdout)

    def test_cli_rejects_malformed_workflow_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            ci_path = Path(directory) / "ci.yml"
            ci_path.write_text("jobs: [", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--ci", str(ci_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Workflow contract validation failed", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
