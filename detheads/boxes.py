"""Box geometry utilities.

All boxes are numpy float arrays of shape ``(N, 4)``.

Two formats are supported:

``xyxy``
    ``(x1, y1, x2, y2)`` -- top-left and bottom-right corners.
``cxcywh``
    ``(cx, cy, w, h)`` -- centre point plus width and height.

The detector head simulators in :mod:`detheads.heads` think in ``cxcywh``
(that is how regression heads usually parameterise a box), while the
suppression and matching code in :mod:`detheads.nms` and
:mod:`detheads.metrics` works in ``xyxy``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "xyxy_to_cxcywh",
    "cxcywh_to_xyxy",
    "box_area",
    "iou_matrix",
    "pairwise_iou",
    "clip_boxes",
]


def _as2d(boxes: np.ndarray) -> np.ndarray:
    """Return ``boxes`` as a float64 array of shape ``(N, 4)``."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, 4)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"expected boxes of shape (N, 4), got {arr.shape}")
    return arr


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    """Convert ``(x1, y1, x2, y2)`` boxes to ``(cx, cy, w, h)``."""
    b = _as2d(boxes)
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    return np.stack([b[:, 0] + w / 2.0, b[:, 1] + h / 2.0, w, h], axis=1)


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert ``(cx, cy, w, h)`` boxes to ``(x1, y1, x2, y2)``."""
    b = _as2d(boxes)
    half_w = b[:, 2] / 2.0
    half_h = b[:, 3] / 2.0
    return np.stack(
        [b[:, 0] - half_w, b[:, 1] - half_h, b[:, 0] + half_w, b[:, 1] + half_h],
        axis=1,
    )


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of each ``xyxy`` box; degenerate boxes have area ``0``."""
    b = _as2d(boxes)
    w = np.clip(b[:, 2] - b[:, 0], 0.0, None)
    h = np.clip(b[:, 3] - b[:, 1], 0.0, None)
    return w * h


def clip_boxes(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    """Clamp ``xyxy`` boxes to the image rectangle ``[0, width] x [0, height]``."""
    b = _as2d(boxes).copy()
    b[:, 0] = np.clip(b[:, 0], 0.0, width)
    b[:, 1] = np.clip(b[:, 1], 0.0, height)
    b[:, 2] = np.clip(b[:, 2], 0.0, width)
    b[:, 3] = np.clip(b[:, 3], 0.0, height)
    return b


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection-over-union between every box in ``a`` and every box in ``b``.

    Parameters
    ----------
    a, b:
        ``xyxy`` boxes of shape ``(N, 4)`` and ``(M, 4)``.

    Returns
    -------
    numpy.ndarray
        Matrix of shape ``(N, M)`` with values in ``[0, 1]``. Empty inputs
        produce a correctly-shaped empty matrix rather than an error.
    """
    a = _as2d(a) if len(np.asarray(a)) else np.zeros((0, 4))
    b = _as2d(b) if len(np.asarray(b)) else np.zeros((0, 4))
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    # Broadcast corners: (N, 1, 4) against (1, M, 4).
    lt = np.maximum(a[:, None, :2], b[None, :, :2])  # top-left of overlap
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])  # bottom-right of overlap
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0.0, inter / union, 0.0)
    return out


def pairwise_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of a single ``xyxy`` box against ``(M, 4)`` boxes -> shape ``(M,)``."""
    return iou_matrix(np.asarray(box).reshape(1, 4), boxes)[0]
