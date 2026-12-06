"""Regression tests for the authenticated Hugging Face publish entry point."""

import importlib.util
import os
import unittest
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
