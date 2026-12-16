"""Checks for the narrow cross-environment version-output exception."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cofi_nbtest.references import _environment_version_lines


class EnvironmentVersionOutputTests(unittest.TestCase):
    environment = {
        "cofi": {"version": "0.2.12"},
        "packages": {"numpy": {"version": "2.2.6"}},
    }

    def output(self, text, name="stdout"):
        return [{"type": "stream", "name": name, "text": text}]

    def test_package_versions_match_environment(self):
        self.assertEqual(
            _environment_version_lines(self.output("cofi 0.2.12\nnumpy 2.2.6\n"), self.environment),
            ["cofi", "numpy"],
        )

    def test_unrecorded_version_is_not_exempt(self):
        self.assertIsNone(
            _environment_version_lines(self.output("cofi 0.2.12\nnumpy 2.2.7\n"), self.environment)
        )

    def test_scientific_result_is_not_exempt(self):
        self.assertIsNone(
            _environment_version_lines(
                self.output("cofi 0.2.12\nnumpy 2.2.6\nobjective 0.1\n"), self.environment
            )
        )

    def test_stderr_is_not_exempt(self):
        self.assertIsNone(
            _environment_version_lines(self.output("cofi 0.2.12\n", name="stderr"), self.environment)
        )


if __name__ == "__main__":
    unittest.main()
