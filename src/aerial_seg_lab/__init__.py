"""Public package for the Aerial Segmentation Lab framework."""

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
    SplitReport,
    validate_folder,
)
from aerial_seg_lab.data.card import (
    DatasetCard,
    DatasetCardError,
    card_to_yaml,
    load_card_file,
    parse_card_document,
    write_card_file,
)
from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology
from aerial_seg_lab.data.ontology_mapping import (
    OntologyMapping,
    OntologyMappingError,
    Relationship,
    load_mapping_file,
    mapping_to_yaml,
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
from aerial_seg_lab.data.leakage_audit import (
    LeakageAuditError,
    LeakageAuditFinding,
    LeakageAuditReport,
    build_inventory,
    detect_duplicate_pair_ids,
    perceptual_available,
    qualify,
    report_to_yaml,
    run_leakage_audit,
    write_report_file,
)
from aerial_seg_lab.data.spatial import (
    SpatialValidationResult,
    geo_available,
    validate_card_spatial,
    validate_spatial_metadata,
)
from aerial_seg_lab.data.intake import (
    INTAKE_SCHEMA_VERSION,
    DatasetInspectionReport,
    SplitInspection,
    inspect_dataset,
    write_inspection_report,
)
from aerial_seg_lab.metrics import (
    SegmentationReport,
    confusion_matrix,
    mean_iou,
    per_class_iou,
    segment_report,
)
from aerial_seg_lab.manifest import (
    build_run_manifest,
    experiment_config_from_legacy,
    manifest_to_json,
    split_fingerprint,
    write_run_manifest,
)

__all__ = [
    "ClassDefinition",
    "ClassesFileError",
    "INTAKE_SCHEMA_VERSION",
    "BUILTIN_ONTOLOGIES",
    "DatasetCard",
    "DatasetCardError",
    "FLAIR_12",
    "FolderAdapter",
    "FolderAdapterError",
    "FolderReport",
    "DatasetInspectionReport",
    "SplitInspection",
    "inspect_dataset",
    "write_inspection_report",
    "LeakageAuditError",
    "LeakageAuditFinding",
    "LeakageAuditReport",
    "OntologyMapping",
    "OntologyMappingError",
    "Relationship",
    "SegmentationReport",
    "SpatialValidationResult",
    "SplitReport",
    "card_to_yaml",
    "geo_available",
    "validate_card_spatial",
    "validate_folder",
    "validate_spatial_metadata",
    "build_inventory",
    "build_run_manifest",
    "confusion_matrix",
    "detect_duplicate_pair_ids",
    "experiment_config_from_legacy",
    "get_ontology",
    "LabelOntology",
    "load_card_file",
    "load_classes_file",
    "load_mapping_file",
    "mapping_to_yaml",
    "manifest_to_json",
    "mean_iou",
    "ontology_to_yaml",
    "parse_card_document",
    "parse_classes_document",
    "parse_mapping_document",
    "per_class_iou",
    "perceptual_available",
    "qualify",
    "report_to_yaml",
    "run_leakage_audit",
    "segment_report",
    "SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20",
    "split_fingerprint",
    "write_card_file",
    "write_classes_file",
    "write_mapping_file",
    "write_report_file",
    "write_run_manifest",
]

__version__ = "0.0.0"

