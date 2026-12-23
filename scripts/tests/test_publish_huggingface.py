"""Regression tests for the authenticated Hugging Face publish entry point."""

import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "publish_huggingface.py"
SPEC = importlib.util.spec_from_file_location("publish_huggingface", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
SOURCE_SHA = "a" * 40
HF_COMMIT_SHA = "b" * 40
HF_PARENT_SHA = "d" * 40
HF_COMMIT_URL = (
    "https://huggingface.co/spaces/nyakslamo/"
    f"ai-ml-quantitative-research-portfolio/commit/{HF_COMMIT_SHA}"
)


def receipt_json(**overrides):
    receipt = {
        "github_source_sha": SOURCE_SHA,
        "hf_commit_sha": HF_COMMIT_SHA,
        "hf_commit_url": HF_COMMIT_URL,
        "hf_parent_sha": HF_PARENT_SHA,
        "schema_version": 1,
        "space_repo_id": "nyakslamo/ai-ml-quantitative-research-portfolio",
        "stages": {
            "github_source_validated": True,
            "hf_upload_returned_commit": True,
            "runtime_verified": False,
            "space_build_verified": False,
        },
    }
    receipt.update(overrides)
    return json.dumps(receipt, sort_keys=True, separators=(",", ":"))


class PublishHuggingFaceTests(unittest.TestCase):
    def test_receipt_validator_accepts_exact_schema(self):
        self.assertEqual(
            MODULE.validate_deployment_receipt(receipt_json(), SOURCE_SHA),
            json.loads(receipt_json()),
        )

    def test_receipt_validator_rejects_ambiguous_or_mismatched_evidence(self):
        cases = (
            ("", SOURCE_SHA),
            ("null", SOURCE_SHA),
            ("{}", SOURCE_SHA),
            ('{"schema_version":1,"schema_version":1}', SOURCE_SHA),
            (receipt_json(extra_field="test-token"), SOURCE_SHA),
            (receipt_json(github_source_sha="c" * 40), SOURCE_SHA),
            (receipt_json(hf_commit_sha="not-a-sha"), SOURCE_SHA),
            (receipt_json(hf_parent_sha="D" * 40), SOURCE_SHA),
            (receipt_json(hf_commit_url="https://example.com/test-token"), SOURCE_SHA),
            (receipt_json(space_repo_id="another/space"), SOURCE_SHA),
            (receipt_json(schema_version=True), SOURCE_SHA),
            (
                receipt_json(
                    stages={
                        "github_source_validated": True,
                        "hf_upload_returned_commit": True,
                        "runtime_verified": True,
                        "space_build_verified": False,
                    }
                ),
                SOURCE_SHA,
            ),
            (
                receipt_json(
                    stages={
                        "github_source_validated": 1,
                        "hf_upload_returned_commit": 1,
                        "runtime_verified": 0,
                        "space_build_verified": 0,
                    }
                ),
                SOURCE_SHA,
            ),
            (receipt_json(), "not-a-sha"),
        )

        for value, expected_source in cases:
            with self.subTest(value=value, expected_source=expected_source):
                with self.assertRaises(ValueError) as error:
                    MODULE.validate_deployment_receipt(value, expected_source)
                self.assertNotIn("test-token", str(error.exception))

    def test_receipt_validation_cli_is_credential_safe(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "DEPLOYMENT_RECEIPT": '{"token":"test-token"}',
                    "EXPECTED_GITHUB_SHA": SOURCE_SHA,
                },
                clear=True,
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            result = MODULE.cli(["--validate-receipt"])

        self.assertEqual(result, 2)
        self.assertNotIn("test-token", stdout.getvalue() + stderr.getvalue())

    def test_missing_token_blocks_before_optional_client_import(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(
                SystemExit, "HF_TOKEN is missing; Hugging Face deployment is blocked"
            ),
        ):
            MODULE.main()

    def test_upload_uses_exact_space_source_and_allowlist_without_network(self):
        fake_hub = types.ModuleType("huggingface_hub")
        api_factory = mock.Mock()
        api_factory.return_value.repo_info.return_value = SimpleNamespace(
            sha=HF_PARENT_SHA
        )
        api_factory.return_value.upload_folder.return_value = SimpleNamespace(
            commit_url=HF_COMMIT_URL,
            oid=HF_COMMIT_SHA,
        )
        fake_hub.HfApi = api_factory
        output = io.StringIO()

        with (
            mock.patch.dict(
                os.environ,
                {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                clear=True,
            ),
            mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            redirect_stdout(output),
        ):
            MODULE.main()

        api_factory.assert_called_once_with(token="test-token")
        api_factory.return_value.repo_info.assert_called_once_with(
            repo_id="nyakslamo/ai-ml-quantitative-research-portfolio",
            repo_type="space",
            revision="main",
        )
        api_factory.return_value.upload_folder.assert_called_once_with(
            repo_id="nyakslamo/ai-ml-quantitative-research-portfolio",
            repo_type="space",
            revision="main",
            parent_commit=HF_PARENT_SHA,
            folder_path=str(ROOT / "spaces" / "portfolio-hub"),
            allow_patterns=["README.md", "app.py", "requirements.txt"],
            commit_message=f"Sync validated portfolio hub from GitHub {SOURCE_SHA}",
        )
        self.assertIn("Space source uploaded:", output.getvalue())
        self.assertIn(HF_COMMIT_URL, output.getvalue())
        self.assertIn(
            f"ai-ml-quantitative-research-portfolio/commit/{SOURCE_SHA}",
            output.getvalue(),
        )
        self.assertIn("does not confirm Space build", output.getvalue())
        self.assertNotIn("test-token", output.getvalue())

    def test_unexpected_upload_commit_url_is_sanitized_and_not_success(self):
        unexpected_results = (
            SimpleNamespace(),
            SimpleNamespace(
                commit_url="https://example.com/commit/" + HF_COMMIT_SHA,
                oid=HF_COMMIT_SHA,
            ),
            SimpleNamespace(
                commit_url="https://huggingface.co/spaces/another/space/commit/"
                + HF_COMMIT_SHA,
                oid=HF_COMMIT_SHA,
            ),
            SimpleNamespace(
                commit_url="https://huggingface.co/spaces/nyakslamo/"
                "ai-ml-quantitative-research-portfolio/commit/not-a-commit",
                oid=HF_COMMIT_SHA,
            ),
            SimpleNamespace(
                commit_url=HF_COMMIT_URL + "?access_token=test-token",
                oid=HF_COMMIT_SHA,
            ),
        )

        for upload_result in unexpected_results:
            fake_hub = types.ModuleType("huggingface_hub")
            api_factory = mock.Mock()
            api_factory.return_value.repo_info.return_value = SimpleNamespace(
                sha=HF_PARENT_SHA
            )
            api_factory.return_value.upload_folder.return_value = upload_result
            fake_hub.HfApi = api_factory
            output = io.StringIO()

            with (
                self.subTest(upload_result=upload_result),
                mock.patch.dict(
                    os.environ,
                    {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                    clear=True,
                ),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                redirect_stdout(output),
                self.assertRaisesRegex(
                    SystemExit,
                    "Hugging Face upload failed; deployment did not complete",
                ) as error,
            ):
                MODULE.main()

            api_factory.assert_called_once_with(token="test-token")
            self.assertNotIn("Space source uploaded:", output.getvalue())
            self.assertNotIn("test-token", output.getvalue())
            self.assertNotIn("test-token", str(error.exception))

    def test_success_receipt_is_machine_readable_and_stage_explicit(self):
        fake_hub = types.ModuleType("huggingface_hub")
        api_factory = mock.Mock()
        api_factory.return_value.repo_info.return_value = SimpleNamespace(
            sha=HF_PARENT_SHA
        )
        api_factory.return_value.upload_folder.return_value = SimpleNamespace(
            commit_url=HF_COMMIT_URL,
            oid=HF_COMMIT_SHA,
        )
        fake_hub.HfApi = api_factory
        output = io.StringIO()

        with (
            mock.patch.dict(
                os.environ,
                {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                clear=True,
            ),
            mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            redirect_stdout(output),
        ):
            MODULE.main()

        receipt_line = next(
            line
            for line in output.getvalue().splitlines()
            if line.startswith("Deployment receipt: ")
        )
        receipt = json.loads(receipt_line.removeprefix("Deployment receipt: "))
        self.assertEqual(
            receipt,
            {
                "github_source_sha": SOURCE_SHA,
                "hf_commit_sha": HF_COMMIT_SHA,
                "hf_commit_url": HF_COMMIT_URL,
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
        )
        self.assertNotIn("test-token", receipt_line)

    def test_success_receipt_is_written_to_github_output_without_token(self):
        fake_hub = types.ModuleType("huggingface_hub")
        api_factory = mock.Mock()
        api_factory.return_value.repo_info.return_value = SimpleNamespace(
            sha=HF_PARENT_SHA
        )
        api_factory.return_value.upload_folder.return_value = SimpleNamespace(
            commit_url=HF_COMMIT_URL,
            oid=HF_COMMIT_SHA,
        )
        fake_hub.HfApi = api_factory

        with tempfile.TemporaryDirectory() as tmp:
            github_output = Path(tmp) / "github-output"
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "HF_TOKEN": "test-token",
                        "GITHUB_SHA": SOURCE_SHA,
                        "GITHUB_OUTPUT": str(github_output),
                    },
                    clear=True,
                ),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            ):
                MODULE.main()

            output_line = github_output.read_text(encoding="utf-8").strip()
            self.assertTrue(output_line.startswith("deployment_receipt="))
            receipt = json.loads(output_line.removeprefix("deployment_receipt="))
            self.assertEqual(receipt["github_source_sha"], SOURCE_SHA)
            self.assertEqual(receipt["hf_commit_sha"], HF_COMMIT_SHA)
            self.assertFalse(receipt["stages"]["space_build_verified"])
            self.assertFalse(receipt["stages"]["runtime_verified"])
            self.assertNotIn("test-token", output_line)

    def test_missing_invalid_or_mismatched_commit_oid_is_sanitized(self):
        unexpected_results = (
            SimpleNamespace(commit_url=HF_COMMIT_URL),
            SimpleNamespace(commit_url=HF_COMMIT_URL, oid="not-a-commit"),
            SimpleNamespace(commit_url=HF_COMMIT_URL, oid="B" * 40),
            SimpleNamespace(commit_url=HF_COMMIT_URL, oid="c" * 40),
        )

        for upload_result in unexpected_results:
            fake_hub = types.ModuleType("huggingface_hub")
            api_factory = mock.Mock()
            api_factory.return_value.repo_info.return_value = SimpleNamespace(
                sha=HF_PARENT_SHA
            )
            api_factory.return_value.upload_folder.return_value = upload_result
            fake_hub.HfApi = api_factory
            output = io.StringIO()

            with (
                self.subTest(upload_result=upload_result),
                mock.patch.dict(
                    os.environ,
                    {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                    clear=True,
                ),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                redirect_stdout(output),
                self.assertRaisesRegex(
                    SystemExit,
                    "Hugging Face upload failed; deployment did not complete",
                ) as error,
            ):
                MODULE.main()

            api_factory.assert_called_once_with(token="test-token")
            self.assertNotIn("Space source uploaded:", output.getvalue())
            self.assertNotIn("test-token", output.getvalue())
            self.assertNotIn("test-token", str(error.exception))

    def test_missing_or_invalid_remote_parent_blocks_before_upload(self):
        unexpected_results = (
            SimpleNamespace(),
            SimpleNamespace(sha=None),
            SimpleNamespace(sha="not-a-sha"),
            SimpleNamespace(sha="D" * 40),
            SimpleNamespace(sha="d" * 39),
        )

        for repo_info in unexpected_results:
            fake_hub = types.ModuleType("huggingface_hub")
            api_factory = mock.Mock()
            api_factory.return_value.repo_info.return_value = repo_info
            fake_hub.HfApi = api_factory
            output = io.StringIO()

            with (
                self.subTest(repo_info=repo_info),
                mock.patch.dict(
                    os.environ,
                    {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                    clear=True,
                ),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                redirect_stdout(output),
                self.assertRaisesRegex(
                    SystemExit,
                    "Hugging Face upload failed; deployment did not complete",
                ) as error,
            ):
                MODULE.main()

            api_factory.assert_called_once_with(token="test-token")
            api_factory.return_value.repo_info.assert_called_once_with(
                repo_id="nyakslamo/ai-ml-quantitative-research-portfolio",
                repo_type="space",
                revision="main",
            )
            api_factory.return_value.upload_folder.assert_not_called()
            self.assertNotIn("Space source uploaded:", output.getvalue())
            self.assertNotIn("test-token", output.getvalue())
            self.assertNotIn("test-token", str(error.exception))

    def test_missing_or_invalid_source_sha_blocks_before_client_import(self):
        fake_hub = types.ModuleType("huggingface_hub")
        api_factory = mock.Mock()
        fake_hub.HfApi = api_factory

        for source_sha in (None, "not-a-sha", "A" * 40, "a" * 39):
            environment = {"HF_TOKEN": "test-token"}
            if source_sha is not None:
                environment["GITHUB_SHA"] = source_sha

            with (
                self.subTest(source_sha=source_sha),
                mock.patch.dict(os.environ, environment, clear=True),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                self.assertRaisesRegex(
                    SystemExit,
                    "GITHUB_SHA must be a 40-character lowercase Git commit SHA",
                ),
            ):
                MODULE.main()

            api_factory.assert_not_called()

    def test_each_missing_required_file_blocks_before_client_or_upload(self):
        required_files = ("README.md", "app.py", "requirements.txt")

        for missing_name in required_files:
            with self.subTest(missing_name=missing_name), tempfile.TemporaryDirectory() as tmp:
                repository = Path(tmp) / "repository"
                source = repository / "spaces" / "portfolio-hub"
                source.mkdir(parents=True)
                for name in required_files:
                    if name != missing_name:
                        (source / name).write_text("test fixture\n", encoding="utf-8")

                fake_script = repository / "scripts" / "publish_huggingface.py"
                fake_hub = types.ModuleType("huggingface_hub")
                api_factory = mock.Mock()
                fake_hub.HfApi = api_factory

                with (
                    mock.patch.dict(
                        os.environ,
                        {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                        clear=True,
                    ),
                    mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                    mock.patch.object(MODULE, "Path", return_value=fake_script),
                    self.assertRaisesRegex(
                        SystemExit, f"Required Space file missing: {missing_name}"
                    ),
                ):
                    MODULE.main()

                api_factory.assert_not_called()

    def test_each_symbolic_link_blocks_before_client_or_upload(self):
        required_files = ("README.md", "app.py", "requirements.txt")

        for linked_name in required_files:
            with self.subTest(linked_name=linked_name), tempfile.TemporaryDirectory() as tmp:
                repository = Path(tmp) / "repository"
                source = repository / "spaces" / "portfolio-hub"
                source.mkdir(parents=True)
                for name in required_files:
                    (source / name).write_text("test fixture\n", encoding="utf-8")

                outside = repository / "outside.txt"
                outside.write_text("synthetic outside content\n", encoding="utf-8")
                (source / linked_name).unlink()
                (source / linked_name).symlink_to(outside)

                fake_script = repository / "scripts" / "publish_huggingface.py"
                fake_hub = types.ModuleType("huggingface_hub")
                api_factory = mock.Mock()
                fake_hub.HfApi = api_factory

                with (
                    mock.patch.dict(
                        os.environ,
                        {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                        clear=True,
                    ),
                    mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                    mock.patch.object(MODULE, "Path", return_value=fake_script),
                    self.assertRaisesRegex(
                        SystemExit,
                        f"Required Space file must not be a symbolic link: {linked_name}",
                    ),
                ):
                    MODULE.main()

                api_factory.assert_not_called()

    def test_upload_failure_is_sanitized_and_never_reported_as_success(self):
        fake_hub = types.ModuleType("huggingface_hub")
        api_factory = mock.Mock()
        api_factory.return_value.repo_info.return_value = SimpleNamespace(
            sha=HF_PARENT_SHA
        )
        api_factory.return_value.upload_folder.side_effect = RuntimeError(
            "synthetic client failure containing test-token"
        )
        fake_hub.HfApi = api_factory
        output = io.StringIO()

        with (
            mock.patch.dict(
                os.environ,
                {"HF_TOKEN": "test-token", "GITHUB_SHA": SOURCE_SHA},
                clear=True,
            ),
            mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            redirect_stdout(output),
            self.assertRaisesRegex(
                SystemExit,
                "Hugging Face upload failed; deployment did not complete",
            ) as error,
        ):
            MODULE.main()

        self.assertEqual(
            str(error.exception),
            "Hugging Face upload failed; deployment did not complete.",
        )
        self.assertNotIn("Space source uploaded:", output.getvalue())
        self.assertNotIn("test-token", output.getvalue())
        self.assertNotIn("test-token", str(error.exception))


if __name__ == "__main__":
    unittest.main()
