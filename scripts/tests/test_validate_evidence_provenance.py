"""Test evidence artifact integrity and provenance validation."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validate_evidence_provenance.py"
MANIFEST = ROOT / "portfolio" / "evidence-manifest.json"
SPEC = importlib.util.spec_from_file_location("validate_evidence_provenance", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def copy_fixture(destination: Path) -> Path:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    copied_manifest = destination / "portfolio" / "evidence-manifest.json"
    copied_manifest.parent.mkdir(parents=True)
    shutil.copyfile(MANIFEST, copied_manifest)
    for entry in manifest["artifacts"]:
        for key in ("artifact", "report"):
            source = ROOT / entry[key]
            target = destination / entry[key]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    for entry in manifest["case_studies"]:
        source = ROOT / entry["path"]
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return copied_manifest


class EvidenceProvenanceTests(unittest.TestCase):
    def test_repository_manifest_matches_all_artifacts(self):
        summary = MODULE.validate_evidence_manifest(verify_git_sources=True)
        self.assertEqual(summary["artifacts"], 5)
        self.assertEqual(summary["projects"], 2)
        self.assertEqual(summary["report_hashes"], 5)
        self.assertEqual(summary["case_study_hashes"], 2)
        self.assertEqual(summary["source_hashes"], 14)
        self.assertEqual(summary["historical_sources"], 14)
        self.assertEqual(summary["coverage_roots"], 2)
        self.assertEqual(summary["discovered_json"], 5)
        self.assertEqual(summary["excluded_json"], 0)

    def test_unregistered_json_result_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            unregistered = root / "projects/01-numerical-methods/results/extra.json"
            unregistered.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unregistered JSON result files"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_reviewed_exclusion_allows_non_evidence_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            unregistered = root / "projects/01-numerical-methods/results/extra.json"
            unregistered.write_text("{}", encoding="utf-8")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["coverage"]["exclusions"] = [
                {
                    "path": "projects/01-numerical-methods/results/extra.json",
                    "reason": "Test fixture metadata; not employer-facing evidence.",
                    "reviewed_by": "test-reviewer",
                    "reviewed_on": "2026-11-29"
                }
            ]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            summary = MODULE.validate_evidence_manifest(manifest_path, root)
            self.assertEqual(summary["discovered_json"], 6)
            self.assertEqual(summary["excluded_json"], 1)

    def test_exclusion_requires_review_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            unregistered = root / "projects/01-numerical-methods/results/extra.json"
            unregistered.write_text("{}", encoding="utf-8")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["coverage"]["exclusions"] = [
                {
                    "path": "projects/01-numerical-methods/results/extra.json",
                    "reason": "Test fixture metadata; not employer-facing evidence."
                }
            ]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "needs reviewed_by"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_changed_artifact_bytes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = copy_fixture(root)
            artifact = root / "projects/01-numerical-methods/results/stability.json"
            artifact.write_bytes(artifact.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                MODULE.validate_evidence_manifest(manifest, root)

    def test_changed_report_bytes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = copy_fixture(root)
            report = root / "projects/01-numerical-methods/results/stability.md"
            report.write_bytes(report.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "report SHA-256 mismatch"):
                MODULE.validate_evidence_manifest(manifest, root)

    def test_missing_report_digest_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["artifacts"][0]["report_sha256"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "report_sha256 must be"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_changed_case_study_bytes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = copy_fixture(root)
            case_study = root / "projects/01-numerical-methods/CASE_STUDY.md"
            case_study.write_bytes(case_study.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Case study.*SHA-256 mismatch"):
                MODULE.validate_evidence_manifest(manifest, root)

    def test_missing_case_study_digest_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["case_studies"][0]["sha256"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Case study.*sha256 must be"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_missing_project_case_study_registration_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["case_studies"] = manifest["case_studies"][:1]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "Projects missing a registered case study"
            ):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_duplicate_case_study_project_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["case_studies"][1]["project"] = manifest["case_studies"][0][
                "project"
            ]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate case study project"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_duplicate_case_study_path_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["case_studies"][1]["path"] = manifest["case_studies"][0][
                "path"
            ]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate case study path"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_changed_manifest_code_version_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifacts"][0]["code_version"] = "0" * 40
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "code version mismatch"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_changed_source_file_set_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifacts"][0]["source_files"] = ["stability.py"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source file set mismatch"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_artifact_path_cannot_leave_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = copy_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifacts"][0]["artifact"] = "../outside.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leaves the repository"):
                MODULE.validate_evidence_manifest(manifest_path, root)

    def test_cli_validates_repository_manifest(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--verify-git-sources"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("5 artifacts across 2 projects", result.stdout)
        self.assertIn("5 report hashes checked", result.stdout)
        self.assertIn("2 case-study hashes checked", result.stdout)
        self.assertIn("14 embedded source hashes", result.stdout)
        self.assertIn("14 historical source blobs", result.stdout)
        self.assertIn("5 of 5 JSON result files registered", result.stdout)
        self.assertIn("0 explicitly excluded", result.stdout)


if __name__ == "__main__":
    unittest.main()
