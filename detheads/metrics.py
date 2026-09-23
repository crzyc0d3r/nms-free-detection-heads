"""Matching and detection metrics.

Predictions are matched to ground truth greedily in descending score order:
the highest-scoring prediction claims the unmatched ground-truth box it
overlaps most, provided the IoU clears the matching threshold. Each
ground-truth box can be claimed once; every later prediction that overlaps it
is a duplicate false positive.

From that matching we derive precision, recall, F1 and a single-threshold
average precision (the area under the precision/recall curve traced by
sweeping the score cut-off), which is enough to rank the two pipelines on
identical scenes.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .boxes import iou_matrix

__all__ = ["MatchResult", "DetectionMetrics", "match_predictions", "evaluate",
           "average_precision"]


@dataclass
class MatchResult:
    """Outcome of greedy IoU matching."""

    #: ``(P,)`` ground-truth index matched by each prediction, ``-1`` if none.
    pred_to_gt: np.ndarray
    #: ``(P,)`` boolean, True where the prediction is a true positive.
    tp: np.ndarray
    #: ``(G,)`` boolean, True where the ground-truth box was found.
    gt_matched: np.ndarray
    #: Prediction indices in the descending-score order used for matching.
    order: np.ndarray


@dataclass
class DetectionMetrics:
    """Scalar summary of one pipeline on one scene."""

    num_gt: int
    num_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ap: float

    def as_dict(self) -> dict:
        return asdict(self)


def match_predictions(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    pred_labels: np.ndarray | None = None,
    gt_labels: np.ndarray | None = None,
    iou_threshold: float = 0.5,
) -> MatchResult:
    """Greedily match predictions to ground truth by IoU.

    If both label arrays are given the match is class-aware: a prediction can
    only claim a ground-truth box of the same class.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)

    n_pred, n_gt = pred_boxes.shape[0], gt_boxes.shape[0]
    order = np.argsort(-pred_scores, kind="stable") if n_pred else np.zeros(0, int)
    pred_to_gt = np.full(n_pred, -1, dtype=int)
    gt_matched = np.zeros(n_gt, dtype=bool)

    if n_pred == 0 or n_gt == 0:
        return MatchResult(pred_to_gt, np.zeros(n_pred, bool), gt_matched, order)

    ious = iou_matrix(pred_boxes, gt_boxes)
    if pred_labels is not None and gt_labels is not None:
        same = np.asarray(pred_labels).reshape(-1, 1) == np.asarray(gt_labels).reshape(1, -1)
        ious = np.where(same, ious, 0.0)

    for p in order:
        row = np.where(gt_matched, -1.0, ious[p])
        g = int(np.argmax(row))
        if row[g] >= iou_threshold:
            pred_to_gt[p] = g
            gt_matched[g] = True

    return MatchResult(pred_to_gt, pred_to_gt >= 0, gt_matched, order)


def average_precision(
    tp: np.ndarray, scores: np.ndarray, num_gt: int
) -> float:
    """Area under the precision/recall curve, all-point interpolation.

    ``tp`` is the per-prediction true-positive flag from
    :func:`match_predictions`; ``scores`` are the matching confidences.
    """
    tp = np.asarray(tp, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if num_gt == 0:
        return 0.0
    if tp.size == 0:
        return 0.0

    order = np.argsort(-scores, kind="stable")
    tp_sorted = tp[order].astype(np.float64)
    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(1.0 - tp_sorted)

    recall = cum_tp / float(num_gt)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Make precision monotonically decreasing, then integrate over recall.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[precision[0]], precision])
    return float(np.sum(np.diff(recall) * precision[1:]))


def evaluate(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    pred_labels: np.ndarray | None = None,
    gt_labels: np.ndarray | None = None,
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """Score one set of predictions against one set of ground-truth boxes."""
    m = match_predictions(
        pred_boxes, pred_scores, gt_boxes, pred_labels, gt_labels, iou_threshold
    )
    n_pred = int(np.asarray(pred_boxes).reshape(-1, 4).shape[0])
    n_gt = int(np.asarray(gt_boxes).reshape(-1, 4).shape[0])

    tp = int(m.tp.sum())
    fp = n_pred - tp
    fn = n_gt - int(m.gt_matched.sum())
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    ap = average_precision(m.tp, np.asarray(pred_scores).reshape(-1), n_gt)

    return DetectionMetrics(
        num_gt=n_gt, num_pred=n_pred, tp=tp, fp=fp, fn=fn,
        precision=precision, recall=recall, f1=f1, ap=ap,
    )
