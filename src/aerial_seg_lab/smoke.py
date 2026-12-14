"""Synthetic CPU end-to-end smoke test pipeline.

This exercises the minimal framework contract -- train a small segmentation
model, checkpoint it, reload it, and evaluate it -- using only synthetic data
on CPU. It is intentionally tiny and deterministic so it can run in CI without
datasets, a GPU, or network access. Torch is imported lazily so the rest of the
package (metrics, config, ontology) stays importable without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from aerial_seg_lab.metrics import SegmentationReport, segment_report

try:  # pragma: no cover - torch is expected in the test environment
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - torch missing
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[no-redef]
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("torch is required for the smoke pipeline but is not installed")


class TinySegmenter(nn.Module):
    """A deliberately small conv segmentation network (C,H,W)->(num_classes,H,W)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2) -> None:
        _require_torch()
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(16, num_classes, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":  # type: ignore[name-defined]
        return self.head(self.body(x))


class SyntheticSegmentationDataset(Dataset):
    """Generate images whose left/right halves correspond to two classes.

    Class 0 occupies the left half, class 1 the right half; a small random
    fraction of pixels is flipped so the task is learnable but not trivial.
    """

    def __init__(self, size: int = 16, num_samples: int = 8, seed: int = 0) -> None:
        _require_torch()
        self.size = size
        self.num_samples = num_samples
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
        rng = np.random.default_rng(self.seed * 1000 + index)
        h = w = self.size
        mask = np.zeros((h, w), dtype=np.int64)
        mask[:, w // 2:] = 1
        flip = rng.random((h, w)) < 0.02
        mask[flip] = 1 - mask[flip]

        # Give the two halves distinct channel statistics so the net has a signal.
        left_width = w // 2
        image = np.zeros((3, h, w), dtype=np.float32)
        image[:, :, :left_width] = rng.normal(0.4, 0.1, (3, h, left_width))
        image[:, :, left_width:] = rng.normal(-0.4, 0.1, (3, h, w - left_width))
        return torch.from_numpy(image), torch.from_numpy(mask)


def train_tiny_segmenter(
    dataset: SyntheticSegmentationDataset,
    model: TinySegmenter,
    *,
    epochs: int = 3,
    learning_rate: float = 1e-2,
    batch_size: int = 4,
) -> TinySegmenter:
    _require_torch()
    device = torch.device("cpu")
    model = model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=255)

    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device).long()
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
    return model


def save_checkpoint(model: TinySegmenter, path: str | Path) -> Path:
    _require_torch()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_classes": int(next(iter(model.head.weight.shape))),
        },
        out,
    )
    return out


def load_checkpoint(model: TinySegmenter, path: str | Path) -> TinySegmenter:
    _require_torch()
    payload = torch.load(Path(path), map_location="cpu")
    model.load_state_dict(payload["state_dict"])
    return model


def evaluate_segmenter(
    model: TinySegmenter,
    dataset: SyntheticSegmentationDataset,
    *,
    num_classes: int = 2,
) -> SegmentationReport:
    """Run a model over a dataset and return a numpy-only segmentation report."""

    _require_torch()
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=8, shuffle=False)
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            targets = masks.cpu().numpy()
            for p, t in zip(preds, targets):
                all_predictions.append(p)
                all_targets.append(t)

    if not all_targets:
        return SegmentationReport(num_classes=num_classes, pixel_accuracy=0.0, mean_iou=0.0, per_class_iou={i: 0.0 for i in range(num_classes)})

    target = np.concatenate([t.ravel() for t in all_targets])
    prediction = np.concatenate([p.ravel() for p in all_predictions])
    return segment_report(target, prediction, num_classes)
