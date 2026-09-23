"""Behavioural checks of the suppression routines."""

import numpy as np
import pytest

from detheads.nms import class_aware_nms, greedy_nms, soft_nms


def _duplicates(n=8):
    box = np.array([10.0, 10.0, 50.0, 50.0])
    return np.tile(box, (n, 1)), np.linspace(0.9, 0.5, n)


def test_nms_collapses_exact_duplicates_to_one_box():
    boxes, scores = _duplicates(8)
    res = greedy_nms(boxes, scores, iou_threshold=0.5)
    assert len(res) == 1
    # The survivor is the highest-scoring duplicate.
    assert res.keep[0] == int(np.argmax(scores))


def test_nms_keeps_disjoint_boxes():
    boxes = np.array([
        [0.0, 0.0, 10.0, 10.0],
        [100.0, 100.0, 110.0, 110.0],
        [200.0, 200.0, 210.0, 210.0],
    ])
    res = greedy_nms(boxes, np.array([0.9, 0.8, 0.7]), iou_threshold=0.5)
    assert len(res) == 3


def test_high_iou_threshold_keeps_more_boxes_than_low():
    rng = np.random.default_rng(0)
    base = np.array([50.0, 50.0, 150.0, 150.0])
    boxes = base + rng.normal(0.0, 8.0, size=(60, 4))
    scores = rng.uniform(0.3, 0.99, size=60)

    low = greedy_nms(boxes, scores, iou_threshold=0.30)
    high = greedy_nms(boxes, scores, iou_threshold=0.90)
    assert len(high) > len(low)


def test_nms_output_is_score_ordered():
    rng = np.random.default_rng(1)
    boxes = rng.uniform(0, 500, size=(40, 2))
    boxes = np.concatenate([boxes, boxes + rng.uniform(10, 60, size=(40, 2))], axis=1)
    scores = rng.uniform(0, 1, size=40)
    res = greedy_nms(boxes, scores, iou_threshold=0.5)
    kept = scores[res.keep]
    assert np.all(np.diff(kept) <= 1e-12)


def test_nms_counts_iou_operations():
    boxes, scores = _duplicates(10)
    res = greedy_nms(boxes, scores, iou_threshold=0.5)
    # One survivor compared against the other nine.
    assert res.iou_ops == 9


def test_nms_respects_max_detections():
    boxes = np.stack([np.arange(0, 2000, 100), np.zeros(20),
                      np.arange(0, 2000, 100) + 50, np.full(20, 50.0)], axis=1)
    res = greedy_nms(boxes, np.linspace(0.99, 0.1, 20), 0.5, max_detections=5)
    assert len(res) == 5


def test_nms_on_empty_input():
    res = greedy_nms(np.zeros((0, 4)), np.zeros(0), 0.5)
    assert len(res) == 0 and res.iou_ops == 0


def test_class_aware_nms_does_not_suppress_across_classes():
    box = np.array([0.0, 0.0, 40.0, 40.0])
    boxes = np.tile(box, (3, 1))
    scores = np.array([0.9, 0.8, 0.7])
    labels = np.array([0, 1, 2])

    assert len(class_aware_nms(boxes, scores, labels, 0.5)) == 3
    assert len(greedy_nms(boxes, scores, 0.5)) == 1


def test_class_aware_nms_still_collapses_within_a_class():
    boxes = np.tile(np.array([0.0, 0.0, 40.0, 40.0]), (6, 1))
    scores = np.linspace(0.9, 0.4, 6)
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert len(class_aware_nms(boxes, scores, labels, 0.5)) == 2


def test_soft_nms_never_keeps_more_than_input():
    rng = np.random.default_rng(2)
    base = np.array([20.0, 20.0, 120.0, 120.0])
    boxes = base + rng.normal(0, 10, size=(30, 4))
    scores = rng.uniform(0.3, 0.95, size=30)
    res = soft_nms(boxes, scores, sigma=0.5, score_threshold=0.05)
    assert 1 <= len(res) <= 30


def test_soft_nms_decays_overlapping_scores():
    boxes = np.tile(np.array([0.0, 0.0, 40.0, 40.0]), (2, 1))
    scores = np.array([0.9, 0.85])
    res = soft_nms(boxes, scores, sigma=0.5, score_threshold=0.0)
    assert res.scores is not None
    assert res.scores[1] < scores[1]
