"""Versioned mappings from native model output spaces to shared ontologies."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from aerial_seg_lab.data.ontology import LabelOntology


@dataclass(frozen=True, slots=True)
class SharedLabelMapping:
    """Map one native ontology's train IDs into a shared evaluation space."""

    name: str
    source: LabelOntology
    target: LabelOntology
    items: tuple[tuple[int, int], ...]
    rationale: str

    def __post_init__(self) -> None:
        source_ids = [source_id for source_id, _ in self.items]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError(f"{self.name} contains duplicate source train IDs")
        invalid_source = sorted(set(source_ids) - set(range(self.source.num_classes)))
        if invalid_source:
            raise ValueError(f"{self.name} contains invalid source train IDs: {invalid_source}")
        target_ids = [target_id for _, target_id in self.items]
        invalid_target = sorted(set(target_ids) - set(range(self.target.num_classes)))
        if invalid_target:
            raise ValueError(f"{self.name} contains invalid shared train IDs: {invalid_target}")
        missing_targets = sorted(set(range(self.target.num_classes)) - set(target_ids))
        if missing_targets:
            raise ValueError(f"{self.name} does not cover shared classes: {missing_targets}")

    @property
    def train_to_shared(self) -> Mapping[int, int]:
        return MappingProxyType(dict(self.items))

    def remap_train_mask(self, mask: np.ndarray) -> np.ndarray:
        """Map zero-based model IDs to shared IDs; unmapped IDs become ignore."""

        train_mask = np.asarray(mask)
        remapped = np.full(train_mask.shape, self.target.ignore_index, dtype=np.int64)
        for train_id, shared_id in self.train_to_shared.items():
            remapped[train_mask == train_id] = shared_id
        return remapped

    def remap_raw_mask(self, mask: np.ndarray) -> np.ndarray:
        """Map raw dataset IDs through the native train space into shared IDs."""

        return self.remap_train_mask(self.source.remap_raw_mask(mask))

    def coverage(self, native_train_mask: np.ndarray) -> float:
        """Fraction of valid native pixels retained by this shared mapping."""

        native_train_mask = np.asarray(native_train_mask)
        valid = native_train_mask != self.source.ignore_index
        valid_count = int(valid.sum())
        if valid_count == 0:
            return 0.0
        shared = self.remap_train_mask(native_train_mask)
        retained = (shared != self.target.ignore_index) & valid
        return float(retained.sum() / valid_count)

