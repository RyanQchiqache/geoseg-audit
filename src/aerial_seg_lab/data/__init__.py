"""Dataset-independent data contracts and built-in ontologies."""

from aerial_seg_lab.data.classes import (
    ClassesFileError,
    load_classes_file,
    ontology_to_yaml,
    parse_classes_document,
    write_classes_file,
)
from aerial_seg_lab.data.folder import (
    FolderAdapter,
    FolderAdapterError,
    FolderReport,
    FolderSample,
    SplitReport,
    SPLIT_ROLE_LABELED,
    SPLIT_ROLE_PREDICTION,
    validate_folder,
)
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
    "ClassesFileError",
    "BUILTIN_ONTOLOGIES",
    "BUILTIN_SHARED_MAPPINGS",
    "FLAIR_12",
    "FLAIR_12_TO_SHARED_AERIAL_3",
    "FolderAdapter",
    "FolderAdapterError",
    "FolderReport",
    "FolderSample",
    "get_ontology",
    "LabelOntology",
    "load_classes_file",
    "ontology_to_yaml",
    "parse_classes_document",
    "SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20",
    "SharedLabelMapping",
    "SplitReport",
    "SPLIT_ROLE_LABELED",
    "SPLIT_ROLE_PREDICTION",
    "validate_folder",
    "write_classes_file",
]

