import contextlib
import io
import json
import unittest

from aerial_seg_lab.cli import main


class CliTests(unittest.TestCase):
    def test_doctor_json_has_reproducibility_basics(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["doctor", "--json"])

        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertIn("python_version", report)
        self.assertIn("torch_version", report)
        self.assertEqual(
            report["built_in_ontologies"],
            ["flair-12", "shared-aerial-3", "skyscapes-dense-20"],
        )

    def test_ontology_show_exposes_raw_and_train_ids(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["ontology", "show", "flair-12"])

        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(report["classes"][0]["raw_id"], 1)
        self.assertEqual(report["classes"][0]["train_id"], 0)

    def test_unknown_ontology_returns_nonzero(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            exit_code = main(["ontology", "show", "missing"])

        self.assertEqual(exit_code, 2)
        self.assertIn("Unknown ontology", error.getvalue())


if __name__ == "__main__":
    unittest.main()

