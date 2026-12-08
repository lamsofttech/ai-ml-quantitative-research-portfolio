"""Regression tests for the authenticated Hugging Face publish entry point."""

import importlib.util
import io
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "publish_huggingface.py"
SPEC = importlib.util.spec_from_file_location("publish_huggingface", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PublishHuggingFaceTests(unittest.TestCase):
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
        api_factory.return_value.upload_folder.return_value = SimpleNamespace(
            commit_url="https://huggingface.co/spaces/example/commit/test"
        )
        fake_hub.HfApi = api_factory
        output = io.StringIO()

        with (
            mock.patch.dict(os.environ, {"HF_TOKEN": "test-token"}, clear=True),
            mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            redirect_stdout(output),
        ):
            MODULE.main()

        api_factory.assert_called_once_with(token="test-token")
        api_factory.return_value.upload_folder.assert_called_once_with(
            repo_id="nyakslamo/ai-ml-quantitative-research-portfolio",
            repo_type="space",
            folder_path=str(ROOT / "spaces" / "portfolio-hub"),
            allow_patterns=["README.md", "app.py", "requirements.txt"],
            commit_message="Sync validated portfolio hub from GitHub",
        )
        self.assertIn("Space source uploaded:", output.getvalue())
        self.assertIn("does not confirm Space build", output.getvalue())
        self.assertNotIn("test-token", output.getvalue())


if __name__ == "__main__":
    unittest.main()
