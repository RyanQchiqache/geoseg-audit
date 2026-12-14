"""Public package for the Aerial Segmentation Lab framework."""

from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology
from aerial_seg_lab.data.ontologies import (
    BUILTIN_ONTOLOGIES,
    FLAIR_12,
    SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20,
    get_ontology,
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
    "BUILTIN_ONTOLOGIES",
    "FLAIR_12",
    "SegmentationReport",
    "build_run_manifest",
    "confusion_matrix",
    "experiment_config_from_legacy",
    "get_ontology",
    "LabelOntology",
    "manifest_to_json",
    "mean_iou",
    "per_class_iou",
    "segment_report",
    "SHARED_AERIAL_3",
    "SKYSCAPES_DENSE_20",
    "split_fingerprint",
    "write_run_manifest",
]

__version__ = "0.0.0"

