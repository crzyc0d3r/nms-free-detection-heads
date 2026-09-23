"""``detheads`` -- a dependency-light lab contrasting NMS-based and NMS-free
object-detection heads.

The package simulates raw detection-head outputs and runs them through two
post-processing pipelines:

* **one-to-many + NMS** -- many redundant candidates per object, collapsed by
  Non-Maximum Suppression, a tunable CPU stage that lives outside the network;
* **one-to-one (end-to-end)** -- exactly one prediction per object, so the
  head output is already final and post-processing is a sort and a slice.

Module map
----------
``boxes``      geometry: IoU, area, xyxy/cxcywh conversions
``scene``      synthetic ground-truth scenes with a crowding parameter
``heads``      the two head simulators
``nms``        greedy NMS, class-aware NMS, Soft-NMS
``pipelines``  both post-processing pipelines behind one interface
``metrics``    greedy IoU matching, precision/recall/F1/AP
``bench``      wall-clock timing and analytic operation counting
"""

from .boxes import (
    box_area,
    clip_boxes,
    cxcywh_to_xyxy,
    iou_matrix,
    pairwise_iou,
    xyxy_to_cxcywh,
)
from .scene import Scene, make_scene, mean_pairwise_iou
from .heads import MAX_DETECTIONS, HeadOutput, one_to_many_head, one_to_one_head
from .nms import SuppressionResult, class_aware_nms, greedy_nms, soft_nms
from .pipelines import EndToEndPipeline, NMSPipeline, Pipeline, PipelineResult
from .metrics import DetectionMetrics, MatchResult, average_precision, evaluate, match_predictions
from .bench import BenchRecord, latency_curve, time_pipeline

__version__ = "1.0.0"

__all__ = [
    "box_area", "clip_boxes", "cxcywh_to_xyxy", "iou_matrix", "pairwise_iou",
    "xyxy_to_cxcywh",
    "Scene", "make_scene", "mean_pairwise_iou",
    "MAX_DETECTIONS", "HeadOutput", "one_to_many_head", "one_to_one_head",
    "SuppressionResult", "class_aware_nms", "greedy_nms", "soft_nms",
    "EndToEndPipeline", "NMSPipeline", "Pipeline", "PipelineResult",
    "DetectionMetrics", "MatchResult", "average_precision", "evaluate",
    "match_predictions",
    "BenchRecord", "latency_curve", "time_pipeline",
    "__version__",
]
