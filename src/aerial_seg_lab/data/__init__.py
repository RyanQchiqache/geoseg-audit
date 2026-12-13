"""Dataset-independent data contracts and built-in ontologies."""

from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology
from aerial_seg_lab.data.ontologies import (
    BUILTIN_ONTOLOGIES,
    FLAIR_12,
    SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20,
    get_ontology,
)
from aerial_seg_lab.data.mappings import (
    BUILTIN_SHARED_MAPPINGS,
    FLAIR_12_TO_SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
)
from aerial_seg_lab.data.shared import SharedLabelMapping

__all__ = [
    "ClassDefinition",
    "BUILTIN_ONTOLOGIES",
    "BUILTIN_SHARED_MAPPINGS",
    "FLAIR_12",
    "FLAIR_12_TO_SHARED_AERIAL_3",
    "get_ontology",
    "LabelOntology",
    "SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20",
    "SharedLabelMapping",
]

