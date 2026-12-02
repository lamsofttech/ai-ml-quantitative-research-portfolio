#!/usr/bin/env python3
"""Verify evidence artifact integrity and embedded provenance metadata."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "portfolio/evidence-manifest.json"
HEX_40 = re.compile(r"[0-9a-f]{40}\Z")
HEX_64 = re.compile(r"[0-9a-f]{64}\Z")


class EvidenceProvenanceError(ValueError):
    """An evidence artifact does not match its reviewed provenance contract."""


def _load_object(path: Path, description: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise EvidenceProvenanceError(f"{description} must be a JSON object: {path}")
    return data


def _resolve_repo_path(root: Path, raw_path: object, description: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise EvidenceProvenanceError(f"{description} must be a non-empty repository path")
    relative = Path(raw_path)
    if relative.is_absolute():
        raise EvidenceProvenanceError(f"{description} must be relative: {raw_path}")
    resolved_root = root.resolve()
    resolved = (resolved_root / relative).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise EvidenceProvenanceError(
            f"{description} leaves the repository: {raw_path}"
        ) from error
    return resolved


def _require_digest(value: object, length: int, description: str) -> str:
    pattern = HEX_40 if length == 40 else HEX_64
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise EvidenceProvenanceError(
            f"{description} must be a lowercase {length}-character hexadecimal digest"
        )
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_file_at_commit(root: Path, code_version: str, source_path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{code_version}:{source_path}"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise EvidenceProvenanceError(
            f"Cannot read historical source {source_path} at {code_version}: {detail}"
        )
    return result.stdout


def _require_reviewed_exclusion(entry: object, repository_root: Path) -> tuple[str, str]:
    if not isinstance(entry, dict):
        raise EvidenceProvenanceError("Each evidence exclusion must be an object")
    raw_path = entry.get("path")
    excluded_path = _resolve_repo_path(
        repository_root, raw_path, "Evidence exclusion path"
    )
    if excluded_path.suffix.lower() != ".json":
        raise EvidenceProvenanceError(
            f"Evidence exclusion must identify a JSON file: {raw_path}"
        )
    reason = entry.get("reason")
    reviewer = entry.get("reviewed_by")
    reviewed_on = entry.get("reviewed_on")
    if not isinstance(reason, str) or not reason.strip():
        raise EvidenceProvenanceError(
            f"Evidence exclusion needs a non-empty reason: {raw_path}"
        )
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise EvidenceProvenanceError(
            f"Evidence exclusion needs reviewed_by: {raw_path}"
        )
    if not isinstance(reviewed_on, str):
        raise EvidenceProvenanceError(
            f"Evidence exclusion needs an ISO reviewed_on date: {raw_path}"
        )
    try:
        date.fromisoformat(reviewed_on)
    except ValueError as error:
        raise EvidenceProvenanceError(
            f"Evidence exclusion has an invalid reviewed_on date: {raw_path}"
        ) from error
    return excluded_path.relative_to(repository_root.resolve()).as_posix(), reviewer


def _validate_manifest_coverage(
    manifest: dict,
    repository_root: Path,
    registered_paths: set[str],
    projects: set[str],
) -> dict[str, int]:
    coverage = manifest.get("coverage")
    if not isinstance(coverage, dict):
        raise EvidenceProvenanceError("Evidence manifest must contain coverage")
    roots = coverage.get("roots")
    if not isinstance(roots, list) or not roots:
        raise EvidenceProvenanceError("Evidence coverage must contain roots")

    root_paths: list[Path] = []
    seen_roots: set[str] = set()
    for root_entry in roots:
        if not isinstance(root_entry, dict):
            raise EvidenceProvenanceError("Each evidence coverage root must be an object")
        project = root_entry.get("project")
        if project not in projects:
            raise EvidenceProvenanceError(
                f"Evidence coverage root uses an unknown project: {project}"
            )
        root_path = _resolve_repo_path(
            repository_root,
            root_entry.get("path"),
            f"Evidence coverage root for {project}",
        )
        relative_root = root_path.relative_to(repository_root.resolve()).as_posix()
        if relative_root in seen_roots:
            raise EvidenceProvenanceError(
                f"Duplicate evidence coverage root: {relative_root}"
            )
        if not root_path.is_dir():
            raise EvidenceProvenanceError(
                f"Evidence coverage root does not exist: {relative_root}"
            )
        seen_roots.add(relative_root)
        root_paths.append(root_path)

    exclusions = coverage.get("exclusions")
    if not isinstance(exclusions, list):
        raise EvidenceProvenanceError("Evidence coverage exclusions must be a list")
    excluded_paths: set[str] = set()
    for exclusion in exclusions:
        excluded_path, _ = _require_reviewed_exclusion(exclusion, repository_root)
        if excluded_path in excluded_paths:
            raise EvidenceProvenanceError(
                f"Duplicate evidence exclusion path: {excluded_path}"
            )
        if excluded_path in registered_paths:
            raise EvidenceProvenanceError(
                f"Evidence path cannot be registered and excluded: {excluded_path}"
            )
        excluded_paths.add(excluded_path)

    discovered_paths = {
        path.relative_to(repository_root.resolve()).as_posix()
        for root_path in root_paths
        for path in root_path.rglob("*.json")
        if path.is_file()
    }
    uncovered = discovered_paths - registered_paths - excluded_paths
    if uncovered:
        raise EvidenceProvenanceError(
            f"Unregistered JSON result files: {sorted(uncovered)}"
        )
    stale_exclusions = excluded_paths - discovered_paths
    if stale_exclusions:
        raise EvidenceProvenanceError(
            f"Evidence exclusions do not exist under coverage roots: "
            f"{sorted(stale_exclusions)}"
        )
    outside_coverage = registered_paths - discovered_paths
    if outside_coverage:
        raise EvidenceProvenanceError(
            f"Registered evidence files are outside coverage roots: "
            f"{sorted(outside_coverage)}"
        )
    return {
        "coverage_roots": len(root_paths),
        "discovered_json": len(discovered_paths),
        "excluded_json": len(excluded_paths),
    }


def _validate_case_studies(
    manifest: dict, repository_root: Path, projects: set[str]
) -> int:
    entries = manifest.get("case_studies")
    if not isinstance(entries, list) or not entries:
        raise EvidenceProvenanceError("Evidence manifest must contain case_studies")

    seen_projects: set[str] = set()
    seen_paths: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise EvidenceProvenanceError("Each case-study manifest entry must be an object")
        project = entry.get("project")
        if project not in projects:
            raise EvidenceProvenanceError(
                f"Case study uses an unknown project: {project}"
            )
        if project in seen_projects:
            raise EvidenceProvenanceError(f"Duplicate case study project: {project}")
        seen_projects.add(project)

        raw_path = entry.get("path")
        case_study_path = _resolve_repo_path(
            repository_root, raw_path, f"Case study for {project} path"
        )
        relative_path = case_study_path.relative_to(
            repository_root.resolve()
        ).as_posix()
        if relative_path in seen_paths:
            raise EvidenceProvenanceError(
                f"Duplicate case study path: {relative_path}"
            )
        seen_paths.add(relative_path)
        if not case_study_path.is_file():
            raise EvidenceProvenanceError(
                f"Case study for {project} does not exist: {raw_path}"
            )

        expected_hash = _require_digest(
            entry.get("sha256"), 64, f"Case study for {project} sha256"
        )
        actual_hash = _sha256(case_study_path)
        if actual_hash != expected_hash:
            raise EvidenceProvenanceError(
                f"Case study for {project} SHA-256 mismatch: expected "
                f"{expected_hash}, found {actual_hash}"
            )

    missing_projects = projects - seen_projects
    if missing_projects:
        raise EvidenceProvenanceError(
            f"Projects missing a registered case study: {sorted(missing_projects)}"
        )
    return len(entries)


def validate_evidence_manifest(
    manifest_path: Path = DEFAULT_MANIFEST,
    repository_root: Path = ROOT,
    verify_git_sources: bool = False,
) -> dict[str, int]:
    """Validate exact artifact bytes and their embedded provenance contract."""
    manifest = _load_object(manifest_path, "Evidence manifest")
    if manifest.get("schema_version") != 1:
        raise EvidenceProvenanceError("Evidence manifest schema_version must be 1")
    entries = manifest.get("artifacts")
    if not isinstance(entries, list) or not entries:
        raise EvidenceProvenanceError("Evidence manifest must contain artifacts")

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    projects: set[str] = set()
    report_hash_count = 0
    source_hash_count = 0
    historical_source_count = 0

    for entry in entries:
        if not isinstance(entry, dict):
            raise EvidenceProvenanceError("Each evidence manifest entry must be an object")
        artifact_id = entry.get("id")
        if not isinstance(artifact_id, str) or not artifact_id:
            raise EvidenceProvenanceError("Each evidence artifact needs a non-empty id")
        if artifact_id in seen_ids:
            raise EvidenceProvenanceError(f"Duplicate evidence artifact id: {artifact_id}")
        seen_ids.add(artifact_id)

        project = entry.get("project")
        if not isinstance(project, str) or not project:
            raise EvidenceProvenanceError(f"Artifact {artifact_id} needs a project id")
        projects.add(project)

        raw_artifact_path = entry.get("artifact")
        if not isinstance(raw_artifact_path, str):
            raise EvidenceProvenanceError(f"Artifact {artifact_id} needs an artifact path")
        if raw_artifact_path in seen_paths:
            raise EvidenceProvenanceError(
                f"Duplicate evidence artifact path: {raw_artifact_path}"
            )
        seen_paths.add(raw_artifact_path)
        artifact_path = _resolve_repo_path(
            repository_root, raw_artifact_path, f"Artifact {artifact_id} path"
        )
        report_path = _resolve_repo_path(
            repository_root, entry.get("report"), f"Artifact {artifact_id} report"
        )
        if not artifact_path.is_file():
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} file does not exist: {raw_artifact_path}"
            )
        if not report_path.is_file():
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} report does not exist: {entry.get('report')}"
            )

        expected_report_hash = _require_digest(
            entry.get("report_sha256"), 64, f"Artifact {artifact_id} report_sha256"
        )
        actual_report_hash = _sha256(report_path)
        if actual_report_hash != expected_report_hash:
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} report SHA-256 mismatch: expected "
                f"{expected_report_hash}, found {actual_report_hash}"
            )
        report_hash_count += 1

        expected_hash = _require_digest(
            entry.get("sha256"), 64, f"Artifact {artifact_id} sha256"
        )
        actual_hash = _sha256(artifact_path)
        if actual_hash != expected_hash:
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} SHA-256 mismatch: expected {expected_hash}, "
                f"found {actual_hash}"
            )

        expected_code_version = _require_digest(
            entry.get("code_version"), 40, f"Artifact {artifact_id} code_version"
        )
        artifact = _load_object(artifact_path, f"Artifact {artifact_id}")
        provenance = artifact.get("provenance")
        if not isinstance(provenance, dict):
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} must contain provenance metadata"
            )
        actual_code_version = provenance.get("code_version")
        if actual_code_version != expected_code_version:
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} code version mismatch: expected "
                f"{expected_code_version}, found {actual_code_version}"
            )

        expected_sources = entry.get("source_files")
        if (
            not isinstance(expected_sources, list)
            or not expected_sources
            or not all(isinstance(name, str) and name for name in expected_sources)
            or len(set(expected_sources)) != len(expected_sources)
        ):
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} source_files must be a unique non-empty list"
            )
        source_root = _resolve_repo_path(
            repository_root,
            entry.get("source_root"),
            f"Artifact {artifact_id} source_root",
        )
        if verify_git_sources and not source_root.is_dir():
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} source_root does not exist: "
                f"{entry.get('source_root')}"
            )
        relative_source_root = source_root.relative_to(repository_root.resolve())
        source_hashes = provenance.get("source_sha256")
        if not isinstance(source_hashes, dict) or set(source_hashes) != set(expected_sources):
            actual_sources = sorted(source_hashes) if isinstance(source_hashes, dict) else []
            raise EvidenceProvenanceError(
                f"Artifact {artifact_id} source file set mismatch: expected "
                f"{sorted(expected_sources)}, found {actual_sources}"
            )
        for source_name, digest in source_hashes.items():
            if Path(source_name).name != source_name:
                raise EvidenceProvenanceError(
                    f"Artifact {artifact_id} source name must be a filename: {source_name}"
                )
            _require_digest(
                digest, 64, f"Artifact {artifact_id} source hash for {source_name}"
            )
            source_hash_count += 1
            if verify_git_sources:
                source_path = (relative_source_root / source_name).as_posix()
                historical_source = _git_file_at_commit(
                    repository_root.resolve(), expected_code_version, source_path
                )
                historical_hash = hashlib.sha256(historical_source).hexdigest()
                if historical_hash != digest:
                    raise EvidenceProvenanceError(
                        f"Artifact {artifact_id} historical source hash mismatch for "
                        f"{source_name}: expected {digest}, found {historical_hash}"
                    )
                historical_source_count += 1

    coverage_summary = _validate_manifest_coverage(
        manifest, repository_root, seen_paths, projects
    )
    case_study_hash_count = _validate_case_studies(
        manifest, repository_root, projects
    )

    return {
        "artifacts": len(entries),
        "projects": len(projects),
        "report_hashes": report_hash_count,
        "source_hashes": source_hash_count,
        "historical_sources": historical_source_count,
        "case_study_hashes": case_study_hash_count,
        **coverage_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument(
        "--verify-git-sources",
        action="store_true",
        help="hash each recorded source file from its historical code-version commit",
    )
    args = parser.parse_args()
    try:
        summary = validate_evidence_manifest(
            args.manifest, args.repository_root, args.verify_git_sources
        )
    except (OSError, UnicodeError, json.JSONDecodeError, EvidenceProvenanceError) as error:
        print(f"Evidence provenance validation failed: {error}", file=sys.stderr)
        return 2
    print(
        "Evidence provenance valid: "
        f"{summary['artifacts']} artifacts across {summary['projects']} projects, "
        f"{summary['report_hashes']} report hashes checked, "
        f"{summary['case_study_hashes']} case-study hashes checked, "
        f"{summary['source_hashes']} embedded source hashes checked, "
        f"{summary['artifacts']} of {summary['discovered_json']} JSON result files "
        f"registered, {summary['excluded_json']} explicitly excluded"
        + (
            f", {summary['historical_sources']} historical source blobs verified"
            if args.verify_git_sources
            else ""
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
