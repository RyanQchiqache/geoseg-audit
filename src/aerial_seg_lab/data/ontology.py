"""Label ontology contracts.

An ontology is the authoritative boundary between labels stored by a dataset and
the contiguous labels used by a model. Cross-dataset mappings intentionally do
not live here until their scientific protocol has been reviewed and versioned.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np

RGBColor = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class ClassDefinition:
    """One semantic class in both raw-dataset and contiguous training space."""

    raw_id: int
    train_id: int
    name: str
    color: RGBColor

    def __post_init__(self) -> None:
        if self.raw_id < 0:
            raise ValueError("raw_id must be non-negative")
        if self.train_id < 0:
            raise ValueError("train_id must be non-negative")
        if not self.name.strip():
            raise ValueError("class name must not be empty")
        if len(self.color) != 3 or any(channel < 0 or channel > 255 for channel in self.color):
            raise ValueError(f"color must be an RGB tuple in [0, 255], got {self.color!r}")


@dataclass(frozen=True, slots=True)
class LabelOntology:
    """A validated native label ontology for one dataset/task variant."""

    name: str
    classes: tuple[ClassDefinition, ...]
    ignore_index: int = 255
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ontology name must not be empty")
        if not self.classes:
            raise ValueError("ontology must define at least one class")

        raw_ids = [item.raw_id for item in self.classes]
        train_ids = [item.train_id for item in self.classes]
        names = [item.name.casefold() for item in self.classes]

        self._require_unique("raw IDs", raw_ids)
        self._require_unique("training IDs", train_ids)
        self._require_unique("class names", names)

        expected_train_ids = list(range(len(self.classes)))
        if sorted(train_ids) != expected_train_ids:
            raise ValueError(
                "training IDs must be contiguous from 0 to "
                f"{len(self.classes) - 1}; got {sorted(train_ids)}"
            )
        if self.ignore_index in raw_ids or self.ignore_index in train_ids:
            raise ValueError("ignore_index must not also identify a semantic class")

    @staticmethod
    def _require_unique(label: str, values: Iterable[object]) -> None:
        values = list(values)
        if len(values) != len(set(values)):
            raise ValueError(f"ontology contains duplicate {label}: {values}")

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def raw_to_train(self) -> Mapping[int, int]:
        return MappingProxyType({item.raw_id: item.train_id for item in self.classes})

    @property
    def train_to_raw(self) -> Mapping[int, int]:
        return MappingProxyType({item.train_id: item.raw_id for item in self.classes})

    @property
    def train_id_to_name(self) -> Mapping[int, str]:
        return MappingProxyType({item.train_id: item.name for item in self.classes})

    @property
    def train_id_to_color(self) -> Mapping[int, RGBColor]:
        return MappingProxyType({item.train_id: item.color for item in self.classes})

    def remap_raw_mask(self, mask: np.ndarray) -> np.ndarray:
        """Convert raw dataset IDs to contiguous train IDs.

        Values not declared by this ontology, including dataset void/background
        values, become ``ignore_index``. The input is never mutated.
        """

        raw_mask = np.asarray(mask)
        remapped = np.full(raw_mask.shape, self.ignore_index, dtype=np.int64)
        for raw_id, train_id in self.raw_to_train.items():
            remapped[raw_mask == raw_id] = train_id
        return remapped

    def validate_train_mask(self, mask: np.ndarray) -> None:
        """Raise when a training mask contains undeclared labels."""

        values = set(int(value) for value in np.unique(np.asarray(mask)))
        allowed = set(range(self.num_classes)) | {self.ignore_index}
        unexpected = sorted(values - allowed)
        if unexpected:
            raise ValueError(
                f"mask contains labels not declared by {self.name!r}: {unexpected}; "
                f"allowed labels are 0..{self.num_classes - 1} and {self.ignore_index}"
            )

