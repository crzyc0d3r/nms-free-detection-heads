"""The two post-processing pipelines behind one common interface.

Both pipelines take a :class:`~detheads.heads.HeadOutput` and return a
:class:`PipelineResult`, so :mod:`detheads.metrics` and :mod:`detheads.bench`
can score them without caring which one ran.

``NMSPipeline``
    score threshold -> (class-aware) NMS -> top-k. Three knobs, one of them an
    IoU threshold that has to be re-tuned per dataset, and a quadratic CPU
    stage outside the network.

``EndToEndPipeline``
    score threshold -> top-k. No IoU threshold exists, so there is nothing to
    tune and nothing to suppress: the head output is already final.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .heads import MAX_DETECTIONS, HeadOutput
from .nms import class_aware_nms, greedy_nms, soft_nms

__all__ = ["PipelineResult", "Pipeline", "NMSPipeline", "EndToEndPipeline"]


@dataclass
class PipelineResult:
    """Final detections plus the cost of producing them."""

    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    pipeline: str
    num_candidates: int
    iou_ops: int = 0
    sort_ops: int = 0
    wall_time_s: float = 0.0
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.boxes.shape[0])


class Pipeline:
    """Common interface: ``pipeline(head_output) -> PipelineResult``."""

    name = "pipeline"

    def __call__(self, head: HeadOutput) -> PipelineResult:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _sort_ops(n: int) -> int:
        """Comparison count of an ``n log n`` sort (0 for n < 2)."""
        return 0 if n < 2 else int(np.ceil(n * np.log2(n)))


class NMSPipeline(Pipeline):
    """One-to-many path: threshold, suppress by IoU, truncate.

    Parameters
    ----------
    score_threshold:
        Candidates below this confidence are dropped before suppression.
    iou_threshold:
        The suppression threshold. This is the knob the sensitivity study
        sweeps -- it materially changes precision/recall and does not
        transfer cleanly between datasets or deployment targets.
    class_aware:
        Suppress within each class separately (what real detectors do).
    soft:
        Use Soft-NMS instead of greedy NMS.
    max_detections:
        Final cap on the number of detections.
    """

    def __init__(
        self,
        score_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        class_aware: bool = True,
        soft: bool = False,
        soft_sigma: float = 0.5,
        max_detections: int = MAX_DETECTIONS,
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_aware = bool(class_aware)
        self.soft = bool(soft)
        self.soft_sigma = float(soft_sigma)
        self.max_detections = int(max_detections)
        flavour = "soft" if soft else ("class-aware" if class_aware else "greedy")
        self.name = f"one-to-many + NMS ({flavour})"

    def __call__(self, head: HeadOutput) -> PipelineResult:
        t0 = time.perf_counter()

        keep_mask = head.scores >= self.score_threshold
        idx = np.flatnonzero(keep_mask)
        boxes, scores, labels = head.boxes[idx], head.scores[idx], head.labels[idx]

        if self.soft:
            res = soft_nms(
                boxes, scores, sigma=self.soft_sigma,
                score_threshold=self.score_threshold,
                max_detections=self.max_detections,
            )
            scores = res.scores[res.keep] if res.scores is not None else scores[res.keep]
        elif self.class_aware:
            res = class_aware_nms(
                boxes, scores, labels, self.iou_threshold, self.max_detections
            )
            scores = scores[res.keep]
        else:
            res = greedy_nms(boxes, scores, self.iou_threshold, self.max_detections)
            scores = scores[res.keep]

        boxes, labels = boxes[res.keep], labels[res.keep]
        wall = time.perf_counter() - t0

        return PipelineResult(
            boxes=boxes,
            scores=scores,
            labels=labels,
            pipeline=self.name,
            num_candidates=len(head),
            iou_ops=res.iou_ops,
            # One score sort up front, plus the per-class sorts inside NMS,
            # approximated by a second sort over the surviving candidates.
            sort_ops=self._sort_ops(len(head)) + self._sort_ops(int(idx.size)),
            wall_time_s=wall,
            meta={
                "score_threshold": self.score_threshold,
                "iou_threshold": None if self.soft else self.iou_threshold,
                "post_forward_stage": "NMS (CPU, outside the network)",
                "pre_nms_candidates": int(idx.size),
            },
        )


class EndToEndPipeline(Pipeline):
    """One-to-one path: threshold and top-k. No IoU suppression at all.

    There is deliberately no ``iou_threshold`` parameter -- that is the whole
    point. The head already emits one box per object, so the "post-processing"
    is a sort and a slice, and its cost is independent of how much the boxes
    overlap.
    """

    name = "one-to-one (end-to-end, NMS-free)"

    def __init__(
        self, score_threshold: float = 0.25, max_detections: int = MAX_DETECTIONS
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.max_detections = int(max_detections)

    def __call__(self, head: HeadOutput) -> PipelineResult:
        t0 = time.perf_counter()

        order = np.argsort(-head.scores, kind="stable")
        order = order[head.scores[order] >= self.score_threshold]
        order = order[: self.max_detections]
        wall = time.perf_counter() - t0

        return PipelineResult(
            boxes=head.boxes[order],
            scores=head.scores[order],
            labels=head.labels[order],
            pipeline=self.name,
            num_candidates=len(head),
            iou_ops=0,
            sort_ops=self._sort_ops(len(head)),
            wall_time_s=wall,
            meta={
                "score_threshold": self.score_threshold,
                "iou_threshold": None,
                "post_forward_stage": "top-k slice (no suppression)",
                "pre_nms_candidates": len(head),
            },
        )
