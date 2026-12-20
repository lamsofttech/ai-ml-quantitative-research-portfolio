"""Publish the portfolio hub after validation; never print credentials."""
import argparse
import json
import os
import re
from pathlib import Path

SPACE_REPO_ID = "nyakslamo/ai-ml-quantitative-research-portfolio"
COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
SPACE_COMMIT_URL_PREFIX = f"https://huggingface.co/spaces/{SPACE_REPO_ID}/commit/"
RECEIPT_KEYS = {
    "github_source_sha",
    "hf_commit_sha",
    "hf_commit_url",
    "hf_parent_sha",
    "schema_version",
    "space_repo_id",
    "stages",
}
RECEIPT_STAGES = {
    "github_source_validated": True,
    "hf_upload_returned_commit": True,
    "runtime_verified": False,
    "space_build_verified": False,
}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("deployment receipt contains a duplicate key")
        value[key] = item
    return value


def validate_deployment_receipt(
    receipt_json: str, expected_github_sha: str
) -> dict[str, object]:
    """Validate the upload receipt before it becomes durable workflow evidence."""
    if not COMMIT_SHA_PATTERN.fullmatch(expected_github_sha):
        raise ValueError("expected GitHub source revision is invalid")
    try:
        receipt = json.loads(receipt_json, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError("deployment receipt is not unambiguous JSON") from error
    if not isinstance(receipt, dict) or set(receipt) != RECEIPT_KEYS:
        raise ValueError("deployment receipt fields do not match schema version 1")
    if (
        type(receipt["schema_version"]) is not int
        or receipt["schema_version"] != 1
        or receipt["space_repo_id"] != SPACE_REPO_ID
    ):
        raise ValueError("deployment receipt identity does not match schema version 1")
    if receipt["github_source_sha"] != expected_github_sha:
        raise ValueError("deployment receipt does not match the workflow source revision")
    for key in ("github_source_sha", "hf_commit_sha", "hf_parent_sha"):
        value = receipt[key]
        if not isinstance(value, str) or not COMMIT_SHA_PATTERN.fullmatch(value):
            raise ValueError(f"deployment receipt {key} is invalid")
    if receipt["hf_commit_url"] != (
        SPACE_COMMIT_URL_PREFIX + str(receipt["hf_commit_sha"])
    ):
        raise ValueError("deployment receipt commit URL and revision disagree")
    stages = receipt["stages"]
    if (
        not isinstance(stages, dict)
        or set(stages) != set(RECEIPT_STAGES)
        or any(
            type(stages[key]) is not bool or stages[key] is not expected
            for key, expected in RECEIPT_STAGES.items()
        )
    ):
        raise ValueError("deployment receipt stage claims are invalid")
    return receipt


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is missing; Hugging Face deployment is blocked.")

    source_sha = os.environ.get("GITHUB_SHA", "")
    if not COMMIT_SHA_PATTERN.fullmatch(source_sha):
        raise SystemExit(
            "GITHUB_SHA must be a 40-character lowercase Git commit SHA; deployment is blocked."
        )

    source = Path(__file__).resolve().parents[1] / "spaces" / "portfolio-hub"
    for name in ("README.md", "app.py", "requirements.txt"):
        required_file = source / name
        if required_file.is_symlink():
            raise SystemExit(f"Required Space file must not be a symbolic link: {name}")
        if not required_file.is_file():
            raise SystemExit(f"Required Space file missing: {name}")

    from huggingface_hub import HfApi

    try:
        api = HfApi(token=token)
        remote_revision = str(
            api.repo_info(
                repo_id=SPACE_REPO_ID,
                repo_type="space",
                revision="main",
            ).sha
        )
        if not COMMIT_SHA_PATTERN.fullmatch(remote_revision):
            raise ValueError("unexpected Hugging Face parent revision")
        commit = api.upload_folder(
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            revision="main",
            parent_commit=remote_revision,
            folder_path=str(source),
            allow_patterns=["README.md", "app.py", "requirements.txt"],
            commit_message=f"Sync validated portfolio hub from GitHub {source_sha}",
        )
        commit_url = str(commit.commit_url)
        commit_oid = str(commit.oid)
        if not COMMIT_SHA_PATTERN.fullmatch(commit_oid):
            raise ValueError("unexpected Hugging Face commit hash")
        if commit_url != f"{SPACE_COMMIT_URL_PREFIX}{commit_oid}":
            raise ValueError("Hugging Face commit URL and hash disagree")
    except Exception:  # noqa: BLE001 - sanitize every external-client failure at the CLI boundary
        # Treat the external client as an untrusted error boundary: its exception
        # text may include request details, so report a stable credential-safe error.
        raise SystemExit("Hugging Face upload failed; deployment did not complete.") from None
    print(f"Space source uploaded: {commit_url}")
    print(
        "Validated GitHub source: "
        f"https://github.com/lamsofttech/ai-ml-quantitative-research-portfolio/commit/{source_sha}"
    )
    print("Upload does not confirm Space build or runtime health; verify those separately.")
    receipt = {
        "github_source_sha": source_sha,
        "hf_commit_sha": commit_oid,
        "hf_commit_url": commit_url,
        "hf_parent_sha": remote_revision,
        "schema_version": 1,
        "space_repo_id": SPACE_REPO_ID,
        "stages": RECEIPT_STAGES.copy(),
    }
    receipt_json = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    print("Deployment receipt: " + receipt_json)
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as output_file:
            output_file.write(f"deployment_receipt={receipt_json}\n")


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-receipt",
        action="store_true",
        help="validate DEPLOYMENT_RECEIPT against EXPECTED_GITHUB_SHA without uploading",
    )
    args = parser.parse_args(argv)
    if args.validate_receipt:
        try:
            validate_deployment_receipt(
                os.environ.get("DEPLOYMENT_RECEIPT", ""),
                os.environ.get("EXPECTED_GITHUB_SHA", ""),
            )
        except ValueError:
            return 2
        return 0
    main()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
