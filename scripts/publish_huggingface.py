"""Publish the portfolio hub after validation; never print credentials."""
import os
from pathlib import Path


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is missing; Hugging Face deployment is blocked.")

    source = Path(__file__).resolve().parents[1] / "spaces" / "portfolio-hub"
    for name in ("README.md", "app.py", "requirements.txt"):
        required_file = source / name
        if required_file.is_symlink():
            raise SystemExit(f"Required Space file must not be a symbolic link: {name}")
        if not required_file.is_file():
            raise SystemExit(f"Required Space file missing: {name}")

    from huggingface_hub import HfApi

    try:
        commit = HfApi(token=token).upload_folder(
            repo_id="nyakslamo/ai-ml-quantitative-research-portfolio",
            repo_type="space",
            folder_path=str(source),
            allow_patterns=["README.md", "app.py", "requirements.txt"],
            commit_message="Sync validated portfolio hub from GitHub",
        )
    except Exception:  # noqa: BLE001 - sanitize every external-client failure at the CLI boundary
        # Treat the external client as an untrusted error boundary: its exception
        # text may include request details, so report a stable credential-safe error.
        raise SystemExit("Hugging Face upload failed; deployment did not complete.") from None
    print(f"Space source uploaded: {commit.commit_url}")
    print("Upload does not confirm Space build or runtime health; verify those separately.")

if __name__ == "__main__":
    main()
