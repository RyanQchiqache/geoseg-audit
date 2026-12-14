"""In-framework segmentation models and the model registry.

Requires torch. The rest of ``aerial_seg_lab`` remains importable without it;
this subpackage is imported lazily by the parts of the codebase (training
engine, tests) that actually need to build a model.
"""

from aerial_seg_lab.models.registry import (
    MODEL_REGISTRY,
    ModelBundle,
    ModelError,
    build_model,
    is_registered,
    list_available,
)
from aerial_seg_lab.models.training import (
    EvaluateResult,
    EvaluationError,
    FolderTorchDataset,
    PredictResult,
    PredictionError,
    TrainResult,
    TrainingError,
    build_folder_datasets,
    evaluate,
    evaluate_run,
    load_checkpoint,
    predict,
    restore_checkpoint,
    resolve_device,
    save_checkpoint,
    train,
)
from aerial_seg_lab.models.unet import LightweightUNet

__all__ = [
    "MODEL_REGISTRY",
    "EvaluateResult",
    "EvaluationError",
    "FolderTorchDataset",
    "LightweightUNet",
    "ModelBundle",
    "ModelError",
    "PredictResult",
    "PredictionError",
    "TrainResult",
    "TrainingError",
    "build_folder_datasets",
    "build_model",
    "evaluate",
    "evaluate_run",
    "is_registered",
    "list_available",
    "load_checkpoint",
    "predict",
    "restore_checkpoint",
    "resolve_device",
    "save_checkpoint",
    "train",
]
