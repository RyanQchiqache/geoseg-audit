"""Model registry: map a typed config to a concrete ``nn.Module``.

All model-specific dispatch lives here. The training engine calls
``build_model(config)`` and receives a :class:`ModelBundle` without knowing
which architecture was chosen -- there is no per-model branching outside this
module.

``num_classes`` is always derived from the resolved ontology
(``config.ontology.num_classes``), never from a raw config field, so the label
space and the model's output channel count can never drift apart. This holds for
built-in ontologies (FLAIR-12, SkyScapes-20) *and* the custom ``classes.yaml``
ontology used by the folder adapter.

This subpackage requires torch. The rest of ``aerial_seg_lab`` stays
importable without it; import this subpackage only where a model is actually
built (training engine, tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn as nn

from aerial_seg_lab.models.unet import LightweightUNet
from aerial_seg_lab.smoke import TinySegmenter

if TYPE_CHECKING:
    from aerial_seg_lab.config.schema import ExperimentConfig


class ModelError(ValueError):
    """Raised when a requested model name is not registered or cannot be built."""


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """A constructed model plus the metadata a training engine needs.

    The bundle is the only thing the engine touches; it never inspects the
    concrete ``nn.Module`` type. ``forward`` is a thin, model-agnostic delegate
    (segmentation heads all emit ``(B, num_classes, H, W)`` logits).
    """

    model: nn.Module
    name: str
    backend: str
    num_classes: int
    in_channels: int

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":  # type: ignore[name-defined]
        """Run the wrapped model and return its raw logits."""
        return self.model(x)


# ---------------------------------------------------------------------------
# Builders -- one per architecture. Each takes only the two knobs the registry
# needs (``num_classes`` from the ontology, ``in_channels`` from the config) and
# returns a fresh, uninitialised ``nn.Module`` on CPU. These are the
# CPU-light, weight-free models used by the generic framework; the legacy SMP /
# Hugging Face path (``models/models_factory.py``) is a separate, preserved code
# path and is intentionally NOT reached here.
# ---------------------------------------------------------------------------


def _build_tinysegmenter(*, num_classes: int, in_channels: int) -> nn.Module:
    """The two-conv ``TinySegmenter`` from ``smoke.py`` -- the lightest net."""
    return TinySegmenter(in_channels=in_channels, num_classes=num_classes)


def _build_unet(*, num_classes: int, in_channels: int) -> nn.Module:
    """A small 4-level U-Net that runs on CPU with no pretrained weights."""
    return LightweightUNet(in_channels=in_channels, num_classes=num_classes)


#: normalised name -> builder
MODEL_REGISTRY: dict[str, Callable[..., nn.Module]] = {
    "tinysegmenter": _build_tinysegmenter,
    "tiny_segmenter": _build_tinysegmenter,
    "unet": _build_unet,
    "lightweight_unet": _build_unet,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _normalise(name: str) -> str:
    return name.strip().casefold()


def is_registered(name: str) -> bool:
    """Return ``True`` when *name* (case-insensitive) resolves to a builder."""
    return _normalise(name) in MODEL_REGISTRY


def list_available() -> tuple[str, ...]:
    """Return the sorted tuple of all registered (canonical) model names."""
    return tuple(sorted(MODEL_REGISTRY))


def build_model(config: "ExperimentConfig") -> ModelBundle:
    """Construct a model from a validated :class:`ExperimentConfig`.

    * ``num_classes`` always comes from ``config.ontology.num_classes``.
    * ``in_channels`` comes from ``config.model.in_channels``.
    * Model-specific conditionals are confined to this function and the
      builders above; the caller only sees a :class:`ModelBundle`.

    Raises :class:`ModelError` when the model name is unknown.
    """
    name = _normalise(config.model.name)
    builder = MODEL_REGISTRY.get(name)
    if builder is None:
        available = ", ".join(list_available())
        raise ModelError(
            f"Unknown model name {config.model.name!r}. Available: {available}"
        )

    num_classes = config.ontology.num_classes
    in_channels = config.model.in_channels
    model = builder(num_classes=num_classes, in_channels=in_channels)
    return ModelBundle(
        model=model,
        name=name,
        backend=config.model.backend,
        num_classes=num_classes,
        in_channels=in_channels,
    )
