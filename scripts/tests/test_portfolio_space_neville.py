"""Focused tests for the portfolio Space's Neville input boundary."""

import ast
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "spaces" / "portfolio-hub" / "app.py"


def _load_neville_functions(neville_interpolate):
    """Compile only the dependency-light Neville functions from the Space source."""
    source_tree = ast.parse(APP.read_text(encoding="utf-8"), filename=str(APP))
    names = {"_parse_floats", "run_neville"}
    functions = [
        node
        for node in source_tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != names:
        raise AssertionError("Space Neville functions are missing")

    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"neville_interpolate": neville_interpolate}
    # The source is the trusted, version-controlled Space file under test.
    exec(compile(module, str(APP), "exec"), namespace)  # noqa: S102
    return namespace["_parse_floats"], namespace["run_neville"]


class PortfolioSpaceNevilleTests(unittest.TestCase):
    def test_parser_strips_fields_and_returns_strings(self):
        parse_floats, _ = _load_neville_functions(mock.Mock())

        self.assertEqual(parse_floats(" 1.0, , 2.5 "), ["1.0", "2.5"])
        self.assertEqual(parse_floats.__annotations__["return"], list[str])

    def test_malformed_number_returns_user_input_error(self):
        interpolate = mock.Mock()
        _, run_neville = _load_neville_functions(interpolate)

        message, table, workings, download = run_neville("1,not-a-number", "2,3", "1.5")

        self.assertIn("Input error", message)
        self.assertIn("could not convert string to float", message)
        self.assertIsNone(table)
        self.assertEqual(workings, "")
        self.assertIsNone(download)
        interpolate.assert_not_called()

    def test_unexpected_internal_error_is_not_mislabeled_as_input_error(self):
        interpolate = mock.Mock(side_effect=RuntimeError("synthetic internal failure"))
        _, run_neville = _load_neville_functions(interpolate)

        with self.assertRaisesRegex(RuntimeError, "synthetic internal failure"):
            run_neville("1,2", "3,4", "1.5")


if __name__ == "__main__":
    unittest.main()
