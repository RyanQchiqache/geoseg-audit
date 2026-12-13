"""Public package for the Aerial Segmentation Lab framework."""

from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology
from aerial_seg_lab.data.ontologies import (
    BUILTIN_ONTOLOGIES,
    FLAIR_12,
    SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20,
    get_ontology,
)

__all__ = [
    "ClassDefinition",
    "BUILTIN_ONTOLOGIES",
    "FLAIR_12",
    "get_ontology",
    "LabelOntology",
    "SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20",
]

__version__ = "0.0.0"

