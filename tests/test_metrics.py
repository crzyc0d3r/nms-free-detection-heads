"""Sanity checks of matching, precision/recall/F1 and AP."""

import numpy as np
import pytest

from detheads.metrics import average_precision, evaluate, match_predictions
from detheads.scene import make_scene


def test_perfect_predictions_give_precision_and_recall_one():
    scene = make_scene(num_objects=10, crowding=0.0, rng=7)
    m = evaluate(scene.boxes, np.full(len(scene), 0.9), scene.boxes,
                 pred_labels=scene.labels, gt_labels=scene.labels)
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.f1 == pytest.approx(1.0)
    assert m.ap == pytest.approx(1.0)
    assert m.fp == 0 and m.fn == 0


def test_duplicate_predictions_are_false_positives():
    scene = make_scene(num_objects=4, crowding=0.0, rng=3)
    boxes = np.concatenate([scene.boxes, scene.boxes], axis=0)
    labels = np.concatenate([scene.labels, scene.labels])
    m = evaluate(boxes, np.full(8, 0.9), scene.boxes,
                 pred_labels=labels, gt_labels=scene.labels)
    assert m.tp == 4
    assert m.fp == 4
    assert m.recall == pytest.approx(1.0)
    assert m.precision == pytest.approx(0.5)


def test_no_predictions_gives_zero_recall():
    scene = make_scene(num_objects=5, crowding=0.0, rng=4)
    m = evaluate(np.zeros((0, 4)), np.zeros(0), scene.boxes)
    assert m.recall == 0.0 and m.tp == 0 and m.fn == 5


def test_each_gt_matched_at_most_once():
    scene = make_scene(num_objects=3, crowding=0.0, rng=5)
    boxes = np.repeat(scene.boxes, 4, axis=0)
    labels = np.repeat(scene.labels, 4)
    res = match_predictions(boxes, np.linspace(0.99, 0.1, 12), scene.boxes,
                            pred_labels=labels, gt_labels=scene.labels)
    matched = res.pred_to_gt[res.pred_to_gt >= 0]
    assert len(np.unique(matched)) == len(matched) == 3


def test_class_aware_matching_rejects_wrong_class():
    gt = np.array([[0.0, 0.0, 10.0, 10.0]])
    m = evaluate(gt, np.array([0.9]), gt,
                 pred_labels=np.array([1]), gt_labels=np.array([0]))
    assert m.tp == 0 and m.fp == 1


def test_low_iou_prediction_is_not_a_match():
    gt = np.array([[0.0, 0.0, 10.0, 10.0]])
    pred = np.array([[8.0, 8.0, 18.0, 18.0]])  # IoU well below 0.5
    m = evaluate(pred, np.array([0.9]), gt, iou_threshold=0.5)
    assert m.tp == 0


def test_average_precision_bounds():
    assert average_precision(np.array([True, True]), np.array([0.9, 0.8]), 2) \
        == pytest.approx(1.0)
    assert average_precision(np.array([False, False]), np.array([0.9, 0.8]), 2) \
        == pytest.approx(0.0)
    ap = average_precision(np.array([True, False]), np.array([0.9, 0.8]), 2)
    assert 0.0 < ap < 1.0


def test_metrics_are_in_unit_range():
    scene = make_scene(num_objects=8, crowding=0.4, rng=9)
    rng = np.random.default_rng(0)
    preds = scene.boxes + rng.normal(0, 5, size=scene.boxes.shape)
    m = evaluate(preds, rng.uniform(0.2, 1.0, len(scene)), scene.boxes)
    for v in (m.precision, m.recall, m.f1, m.ap):
        assert 0.0 <= v <= 1.0
