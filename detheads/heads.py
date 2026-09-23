"""Detection head simulators.

This module fabricates the *raw* output of a detection head so the two
post-processing strategies can be compared on identical inputs. Nothing here
is a neural network -- it is a statistical stand-in that reproduces the two
behaviours that matter:

**One-to-many head** (:func:`one_to_many_head`)
    During training many anchors / points are assigned to each ground-truth
    object. That redundancy gives dense supervision and trains well, but at
    inference the head emits ``K`` overlapping candidates per object. Those
    duplicates must be removed by a separate step outside the network --
    Non-Maximum Suppression.

**One-to-one head** (:func:`one_to_one_head`)
    Training assigns exactly one prediction per ground-truth object, so the
    head learns to emit one box per object. There is nothing to suppress.
    The output tensor still has a fixed size (the max-detections budget,
    conventionally 300), so unused slots are filled with low-confidence
    background predictions that a simple score threshold discards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxes import clip_boxes, cxcywh_to_xyxy, xyxy_to_cxcywh
from .scene import Scene

__all__ = [
    "HeadOutput",
    "MAX_DETECTIONS",
    "one_to_many_head",
    "one_to_one_head",
]

#: Fixed output budget of an end-to-end head, mirroring the value used by
#: common end-to-end detector configurations.
MAX_DETECTIONS = 300


@dataclass
class HeadOutput:
    """Raw candidate predictions emitted by a simulated head.

    Attributes
    ----------
    boxes:
        ``(N, 4)`` candidate boxes in ``xyxy`` format.
    scores:
        ``(N,)`` confidence in ``[0, 1]``.
    labels:
        ``(N,)`` predicted class ids.
    kind:
        ``"one_to_many"`` or ``"one_to_one"``.
    """

    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    kind: str = "one_to_many"
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @property
    def num_candidates(self) -> int:
        return len(self)


def _jitter_boxes(
    boxes: np.ndarray,
    rng: np.random.Generator,
    centre_frac: float,
    size_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Perturb boxes in ``cxcywh`` space.

    Returns the jittered ``xyxy`` boxes and a per-box normalised error
    magnitude used to modulate confidence (a box that drifted further from the
    object gets a lower score, as a trained regressor would).
    """
    c = xyxy_to_cxcywh(boxes)
    dx = rng.normal(0.0, centre_frac, size=c.shape[0]) * c[:, 2]
    dy = rng.normal(0.0, centre_frac, size=c.shape[0]) * c[:, 3]
    sw = np.exp(rng.normal(0.0, size_frac, size=c.shape[0]))
    sh = np.exp(rng.normal(0.0, size_frac, size=c.shape[0]))

    jittered = np.stack(
        [c[:, 0] + dx, c[:, 1] + dy, np.maximum(c[:, 2] * sw, 1.0),
         np.maximum(c[:, 3] * sh, 1.0)],
        axis=1,
    )
    err = np.sqrt(
        (dx / np.maximum(c[:, 2], 1e-6)) ** 2 + (dy / np.maximum(c[:, 3], 1e-6)) ** 2
    )
    return cxcywh_to_xyxy(jittered), err


def _background_boxes(
    n: int, scene: Scene, rng: np.random.Generator, num_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Random boxes that correspond to no object (head noise / background)."""
    if n <= 0:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    cx = rng.uniform(0.05, 0.95, size=n) * scene.width
    cy = rng.uniform(0.05, 0.95, size=n) * scene.height
    w = rng.uniform(25.0, 130.0, size=n)
    h = rng.uniform(25.0, 130.0, size=n)
    boxes = cxcywh_to_xyxy(np.stack([cx, cy, w, h], axis=1))
    labels = rng.integers(0, max(num_classes, 1), size=n)
    return clip_boxes(boxes, scene.width, scene.height), labels


def one_to_many_head(
    scene: Scene,
    duplicates_per_object: int = 12,
    centre_jitter: float = 0.06,
    size_jitter: float = 0.07,
    num_background: int = 24,
    background_score_max: float = 0.32,
    num_classes: int = 3,
    rng: np.random.Generator | int | None = 0,
) -> HeadOutput:
    """Simulate a dense head that emits ``K`` redundant boxes per object.

    Each ground-truth object contributes ``duplicates_per_object`` mutually
    overlapping candidates with tight regression noise and high confidence,
    plus a pool of low/medium-confidence background candidates. The result is
    a candidate set that *requires* NMS before it can be scored.
    """
    if isinstance(rng, (int, np.integer)) or rng is None:
        rng = np.random.default_rng(rng)

    k = int(duplicates_per_object)
    gt = np.repeat(scene.boxes, k, axis=0)
    gt_labels = np.repeat(scene.labels, k)

    boxes, err = _jitter_boxes(gt, rng, centre_jitter, size_jitter)
    boxes = clip_boxes(boxes, scene.width, scene.height)

    # Confidence falls off with localisation error, with a little label noise.
    scores = np.clip(0.95 * np.exp(-2.2 * err) + rng.normal(0.0, 0.03, size=err.size),
                     0.02, 0.999)
    labels = gt_labels.copy()
    flip = rng.random(labels.size) < 0.02
    labels[flip] = rng.integers(0, max(num_classes, 1), size=int(flip.sum()))

    bg_boxes, bg_labels = _background_boxes(num_background, scene, rng, num_classes)
    bg_scores = rng.uniform(0.02, background_score_max, size=bg_boxes.shape[0])

    all_boxes = np.concatenate([boxes, bg_boxes], axis=0)
    all_scores = np.concatenate([scores, bg_scores], axis=0)
    all_labels = np.concatenate([labels, bg_labels], axis=0)

    # Shuffle so downstream code cannot rely on emission order.
    order = rng.permutation(all_boxes.shape[0])
    return HeadOutput(
        boxes=all_boxes[order],
        scores=all_scores[order],
        labels=all_labels[order],
        kind="one_to_many",
        meta={
            "duplicates_per_object": k,
            "num_background": int(bg_boxes.shape[0]),
            "needs_nms": True,
        },
    )


def one_to_one_head(
    scene: Scene,
    centre_jitter: float = 0.085,
    size_jitter: float = 0.10,
    budget: int = MAX_DETECTIONS,
    background_score_max: float = 0.04,
    num_classes: int = 3,
    rng: np.random.Generator | int | None = 0,
) -> HeadOutput:
    """Simulate an end-to-end head that emits one prediction per object.

    Exactly one confident candidate is produced per ground-truth object. It is
    noisier per box than any single one-to-many candidate (there is no
    ensemble of duplicates to pick the best from), but there are no duplicates
    to remove. The remaining slots up to ``budget`` are padded with
    low-confidence background predictions, so the output is always a fixed
    ``(budget, 4)`` tensor -- predictable for edge deployment.
    """
    if isinstance(rng, (int, np.integer)) or rng is None:
        rng = np.random.default_rng(rng)

    boxes, err = _jitter_boxes(scene.boxes, rng, centre_jitter, size_jitter)
    boxes = clip_boxes(boxes, scene.width, scene.height)
    scores = np.clip(0.92 * np.exp(-1.6 * err) + rng.normal(0.0, 0.03, size=err.size),
                     0.05, 0.999)
    labels = np.asarray(scene.labels).copy()
    flip = rng.random(labels.size) < 0.02
    labels[flip] = rng.integers(0, max(num_classes, 1), size=int(flip.sum()))

    n_pad = max(int(budget) - boxes.shape[0], 0)
    bg_boxes, bg_labels = _background_boxes(n_pad, scene, rng, num_classes)
    bg_scores = rng.uniform(0.001, background_score_max, size=bg_boxes.shape[0])

    all_boxes = np.concatenate([boxes, bg_boxes], axis=0)[:budget]
    all_scores = np.concatenate([scores, bg_scores], axis=0)[:budget]
    all_labels = np.concatenate([labels, bg_labels], axis=0)[:budget]

    order = rng.permutation(all_boxes.shape[0])
    return HeadOutput(
        boxes=all_boxes[order],
        scores=all_scores[order],
        labels=all_labels[order],
        kind="one_to_one",
        meta={"budget": int(budget), "needs_nms": False},
    )
