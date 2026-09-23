"""Non-Maximum Suppression, written from scratch.

NMS is the classic way to collapse a one-to-many head's redundant candidates
into one box per object. It is *not* part of the network: it runs on the CPU
after the forward pass, it introduces an IoU threshold that has to be tuned
per dataset and per deployment target, and its cost grows quadratically with
the number of surviving candidates.

Every function here also reports how many pairwise IoU comparisons it
performed, which :mod:`detheads.bench` turns into a hardware-independent cost
model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boxes import pairwise_iou

__all__ = ["SuppressionResult", "greedy_nms", "class_aware_nms", "soft_nms"]


@dataclass
class SuppressionResult:
    """Indices kept by a suppression routine plus its cost counters.

    Attributes
    ----------
    keep:
        Integer indices into the input arrays, ordered by descending score.
    iou_ops:
        Number of pairwise IoU evaluations performed. This is the quantity
        that scales as ``O(n^2)`` in the worst case.
    scores:
        Possibly rescored confidences (Soft-NMS decays them; greedy NMS leaves
        them untouched).
    """

    keep: np.ndarray
    iou_ops: int
    scores: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.keep.size)


def greedy_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    max_detections: int | None = None,
) -> SuppressionResult:
    """Classic greedy Non-Maximum Suppression.

    Repeatedly take the highest-scoring remaining box, keep it, and discard
    every remaining box whose IoU with it exceeds ``iou_threshold``.

    The failure mode this lab cares about: if two *distinct* objects overlap
    by more than ``iou_threshold``, the second one is deleted even though it
    is a genuine detection.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if boxes.shape[0] == 0:
        return SuppressionResult(np.zeros((0,), dtype=int), 0, scores.copy())

    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    iou_ops = 0

    while order.size > 0:
        best = int(order[0])
        keep.append(best)
        if max_detections is not None and len(keep) >= max_detections:
            break
        rest = order[1:]
        if rest.size == 0:
            break
        ious = pairwise_iou(boxes[best], boxes[rest])
        iou_ops += int(rest.size)
        order = rest[ious <= iou_threshold]

    return SuppressionResult(np.asarray(keep, dtype=int), iou_ops, scores.copy())


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5,
    max_detections: int | None = None,
) -> SuppressionResult:
    """Run greedy NMS independently inside each class.

    Boxes of different classes never suppress one another, which is what real
    detectors do. Cost counters are summed across classes. The returned
    indices are re-sorted by descending score so the output looks like a
    single ranked detection list.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if boxes.shape[0] == 0:
        return SuppressionResult(np.zeros((0,), dtype=int), 0, scores.copy())

    kept: list[int] = []
    iou_ops = 0
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        res = greedy_nms(boxes[idx], scores[idx], iou_threshold)
        iou_ops += res.iou_ops
        kept.extend(idx[res.keep].tolist())

    keep = np.asarray(kept, dtype=int)
    keep = keep[np.argsort(-scores[keep], kind="stable")]
    if max_detections is not None:
        keep = keep[:max_detections]
    return SuppressionResult(keep, iou_ops, scores.copy())


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    sigma: float = 0.5,
    score_threshold: float = 0.05,
    method: str = "gaussian",
    max_detections: int | None = None,
) -> SuppressionResult:
    """Soft-NMS: decay overlapping scores instead of deleting the boxes.

    Overlapping neighbours survive with a reduced confidence, which softens
    the crowded-scene failure mode of greedy NMS -- at the price of *another*
    hyper-parameter (``sigma``) and a still-quadratic cost.

    Parameters
    ----------
    method:
        ``"gaussian"`` multiplies by ``exp(-iou**2 / sigma)``; ``"linear"``
        multiplies by ``1 - iou`` once the IoU exceeds ``sigma``.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1).copy()
    if boxes.shape[0] == 0:
        return SuppressionResult(np.zeros((0,), dtype=int), 0, scores)

    remaining = np.argsort(-scores, kind="stable").tolist()
    keep: list[int] = []
    iou_ops = 0

    while remaining:
        remaining.sort(key=lambda i: -scores[i])
        best = remaining.pop(0)
        if scores[best] < score_threshold:
            break
        keep.append(best)
        if max_detections is not None and len(keep) >= max_detections:
            break
        if not remaining:
            break
        rest = np.asarray(remaining, dtype=int)
        ious = pairwise_iou(boxes[best], boxes[rest])
        iou_ops += int(rest.size)
        if method == "linear":
            decay = np.where(ious > sigma, 1.0 - ious, 1.0)
        else:
            decay = np.exp(-(ious ** 2) / max(sigma, 1e-6))
        scores[rest] *= decay
        remaining = [i for i in rest[scores[rest] >= score_threshold].tolist()]

    return SuppressionResult(np.asarray(keep, dtype=int), iou_ops, scores)
