"""Latency measurement and operation counting for the post-processing stage.

Two complementary views:

*Analytic op counts* -- ``iou_ops`` (pairwise IoU evaluations) and
``sort_ops`` (comparison-sort operations), reported by each pipeline. These
are hardware independent. Greedy NMS is ``O(n^2)`` pairwise IoU in the worst
case; the end-to-end path performs zero IoU operations, only one sort.

*Wall-clock time* -- the post-processing stage is timed with
``time.perf_counter`` over repeated runs. This is the cost that actually
lands on the CPU after the forward pass, and it is the cost that changes when
you move a model to a different deployment target.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np

from .heads import HeadOutput
from .pipelines import Pipeline

__all__ = ["BenchRecord", "time_pipeline", "latency_curve"]


@dataclass
class BenchRecord:
    """One timing measurement of one pipeline at one candidate count."""

    pipeline: str
    num_candidates: int
    num_output: int
    iou_ops: int
    sort_ops: int
    mean_ms: float
    median_ms: float
    p95_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


def time_pipeline(
    pipeline: Pipeline, head: HeadOutput, repeats: int = 25, warmup: int = 3
) -> BenchRecord:
    """Time ``pipeline(head)`` over ``repeats`` runs after a short warm-up."""
    for _ in range(max(warmup, 0)):
        pipeline(head)

    samples = []
    result = None
    for _ in range(max(repeats, 1)):
        t0 = time.perf_counter()
        result = pipeline(head)
        samples.append((time.perf_counter() - t0) * 1000.0)

    s = np.asarray(samples, dtype=np.float64)
    assert result is not None
    return BenchRecord(
        pipeline=pipeline.name,
        num_candidates=len(head),
        num_output=len(result),
        iou_ops=result.iou_ops,
        sort_ops=result.sort_ops,
        mean_ms=float(s.mean()),
        median_ms=float(np.median(s)),
        p95_ms=float(np.percentile(s, 95)),
    )


def latency_curve(
    pipelines: dict[str, Pipeline],
    heads: list[HeadOutput],
    repeats: int = 15,
) -> dict[str, list[BenchRecord]]:
    """Time every pipeline on every head output.

    ``heads`` is expected to be ordered by increasing candidate count so the
    result can be plotted directly as latency versus candidate count.
    """
    out: dict[str, list[BenchRecord]] = {name: [] for name in pipelines}
    for name, pipe in pipelines.items():
        for head in heads:
            out[name].append(time_pipeline(pipe, head, repeats=repeats))
    return out
