import unittest

import numpy as np

from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology
from aerial_seg_lab.data.ontologies import FLAIR_12, SKYSCAPES_DENSE_20, get_ontology


class BuiltInOntologyTests(unittest.TestCase):
    def test_flair_raw_ids_become_zero_based_train_ids(self):
        raw = np.array([[0, 1, 3, 12, 13, 255]], dtype=np.uint8)

        actual = FLAIR_12.remap_raw_mask(raw)

        expected = np.array([[255, 0, 2, 11, 255, 255]], dtype=np.int64)
        np.testing.assert_array_equal(actual, expected)

    def test_skyscapes_raw_ids_become_zero_based_train_ids(self):
        raw = np.array([[0, 1, 11, 19, 20, 255]], dtype=np.uint8)

        actual = SKYSCAPES_DENSE_20.remap_raw_mask(raw)

        expected = np.array([[255, 0, 10, 18, 19, 255]], dtype=np.int64)
        np.testing.assert_array_equal(actual, expected)

    def test_train_id_metadata_matches_model_output_space(self):
        self.assertEqual(FLAIR_12.train_id_to_name[0], "building")
        self.assertEqual(FLAIR_12.train_id_to_name[2], "impervious surface")
        self.assertEqual(SKYSCAPES_DENSE_20.train_id_to_name[10], "building")
        self.assertEqual(SKYSCAPES_DENSE_20.train_id_to_name[19], "tree")

    def test_built_in_train_ids_are_contiguous(self):
        for ontology in (FLAIR_12, SKYSCAPES_DENSE_20):
            self.assertEqual(sorted(ontology.train_to_raw), list(range(ontology.num_classes)))

    def test_registry_lookup_is_case_insensitive(self):
        self.assertIs(get_ontology(" FLAIR-12 "), FLAIR_12)

    def test_registry_error_lists_available_ontologies(self):
        with self.assertRaisesRegex(KeyError, "skyscapes-dense-20"):
            get_ontology("missing")

    def test_validate_train_mask_rejects_unknown_labels(self):
        with self.assertRaisesRegex(ValueError, "not declared"):
            FLAIR_12.validate_train_mask(np.array([[0, 12]], dtype=np.int64))


class OntologyContractTests(unittest.TestCase):
    def test_duplicate_raw_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate raw IDs"):
            LabelOntology(
                name="invalid",
                classes=(
                    ClassDefinition(1, 0, "first", (0, 0, 0)),
                    ClassDefinition(1, 1, "second", (1, 1, 1)),
                ),
            )

    def test_non_contiguous_train_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            LabelOntology(
                name="invalid",
                classes=(
                    ClassDefinition(1, 0, "first", (0, 0, 0)),
                    ClassDefinition(2, 2, "second", (1, 1, 1)),
                ),
            )


if __name__ == "__main__":
    unittest.main()

