"""Synthetic scene generator.

A *scene* is a small collection of ground-truth objects laid out on an image
plane. The only knob that really matters for this lab is ``crowding``: at
``0.0`` objects are spread out and barely touch, at ``1.0`` they are packed
into a small region and overlap heavily. Crowded scenes are exactly where
Non-Maximum Suppression starts deleting true positives, because two genuine
neighbouring objects can have an IoU above the suppression threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxes import clip_boxes, cxcywh_to_xyxy, iou_matrix

__all__ = ["Scene", "make_scene", "mean_pairwise_iou"]


@dataclass
class Scene:
    """A synthetic image plane with ground-truth boxes.

    Attributes
    ----------
    boxes:
        ``(G, 4)`` ground-truth boxes in ``xyxy`` format.
    labels:
        ``(G,)`` integer class ids.
    width, height:
        Image plane size in pixels.
    crowding:
        The crowding parameter the scene was generated with, kept for
        reporting.
    """

    boxes: np.ndarray
    labels: np.ndarray
    width: float = 640.0
    height: float = 640.0
    crowding: float = 0.0
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @property
    def num_objects(self) -> int:
        return len(self)


def make_scene(
    num_objects: int = 12,
    crowding: float = 0.0,
    num_classes: int = 3,
    width: float = 640.0,
    height: float = 640.0,
    min_size: float = 40.0,
    max_size: float = 110.0,
    rng: np.random.Generator | int | None = 0,
) -> Scene:
    """Generate a reproducible synthetic scene.

    Parameters
    ----------
    num_objects:
        Number of ground-truth objects to place.
    crowding:
        ``0.0`` spreads object centres over the whole image; ``1.0`` squeezes
        them into a tight cluster so their boxes overlap a lot.
    num_classes:
        Class ids are drawn uniformly from ``range(num_classes)``.
    rng:
        A ``numpy`` generator, an integer seed, or ``None`` for a fresh
        generator. Passing an int keeps runs deterministic.
    """
    if isinstance(rng, (int, np.integer)) or rng is None:
        rng = np.random.default_rng(rng)
    crowding = float(np.clip(crowding, 0.0, 1.0))

    # The cluster shrinks from the whole image down to a small patch as
    # crowding goes 0 -> 1. Object sizes stay the same, so overlap grows.
    span_w = width * (1.0 - 0.94 * crowding)
    span_h = height * (1.0 - 0.94 * crowding)
    cx0 = (width - span_w) / 2.0
    cy0 = (height - span_h) / 2.0

    cx = cx0 + rng.uniform(0.15, 0.85, size=num_objects) * span_w
    cy = cy0 + rng.uniform(0.15, 0.85, size=num_objects) * span_h
    w = rng.uniform(min_size, max_size, size=num_objects)
    h = rng.uniform(min_size, max_size, size=num_objects)

    boxes = cxcywh_to_xyxy(np.stack([cx, cy, w, h], axis=1))
    boxes = clip_boxes(boxes, width, height)
    labels = rng.integers(0, num_classes, size=num_objects)

    return Scene(
        boxes=boxes,
        labels=labels,
        width=width,
        height=height,
        crowding=crowding,
        meta={"mean_pairwise_iou": float(mean_pairwise_iou(boxes))},
    )


def mean_pairwise_iou(boxes: np.ndarray) -> float:
    """Average IoU over distinct box pairs -- a scalar summary of crowding."""
    boxes = np.asarray(boxes, dtype=np.float64)
    n = boxes.shape[0]
    if n < 2:
        return 0.0
    m = iou_matrix(boxes, boxes)
    iu = np.triu_indices(n, k=1)
    return float(m[iu].mean())
