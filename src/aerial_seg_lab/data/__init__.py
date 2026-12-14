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
from aerial_seg_lab.data.card import (
    CARD_SCHEMA_VERSION,
    DatasetCard,
    DatasetCardError,
    card_to_yaml,
    load_card_file,
    parse_card_document,
    write_card_file,
)
from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology
from aerial_seg_lab.data.ontology_mapping import (
    MAPPING_SCHEMA_VERSION,
    OntologyMapping,
    OntologyMappingError,
    Relationship,
    mapping_to_yaml,
    load_mapping_file,
    parse_mapping_document,
    write_mapping_file,
)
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
    "CARD_SCHEMA_VERSION",
    "ClassDefinition",
    "ClassesFileError",
    "BUILTIN_ONTOLOGIES",
    "BUILTIN_SHARED_MAPPINGS",
    "DatasetCard",
    "DatasetCardError",
    "FLAIR_12",
    "FLAIR_12_TO_SHARED_AERIAL_3",
    "FolderAdapter",
    "FolderAdapterError",
    "FolderReport",
    "FolderSample",
    "MAPPING_SCHEMA_VERSION",
    "OntologyMapping",
    "OntologyMappingError",
    "Relationship",
    "get_ontology",
    "LabelOntology",
    "card_to_yaml",
    "load_card_file",
    "load_classes_file",
    "load_mapping_file",
    "mapping_to_yaml",
    "ontology_to_yaml",
    "parse_card_document",
    "parse_classes_document",
    "parse_mapping_document",
    "SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20",
    "SharedLabelMapping",
    "SplitReport",
    "SPLIT_ROLE_LABELED",
    "SPLIT_ROLE_PREDICTION",
    "validate_folder",
    "write_card_file",
    "write_classes_file",
    "write_mapping_file",
]

