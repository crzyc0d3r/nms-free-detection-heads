"""Hand-computed checks of the box geometry helpers."""

import numpy as np
import pytest

from detheads.boxes import (
    box_area,
    clip_boxes,
    cxcywh_to_xyxy,
    iou_matrix,
    pairwise_iou,
    xyxy_to_cxcywh,
)


def test_area_of_unit_square():
    assert box_area(np.array([[0.0, 0.0, 1.0, 1.0]]))[0] == pytest.approx(1.0)


def test_degenerate_box_has_zero_area():
    assert box_area(np.array([[5.0, 5.0, 3.0, 9.0]]))[0] == pytest.approx(0.0)


def test_identical_boxes_have_iou_one():
    b = np.array([[10.0, 10.0, 30.0, 30.0]])
    assert iou_matrix(b, b)[0, 0] == pytest.approx(1.0)


def test_disjoint_boxes_have_iou_zero():
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[20.0, 20.0, 30.0, 30.0]])
    assert iou_matrix(a, b)[0, 0] == pytest.approx(0.0)


def test_half_overlap_iou_is_one_third():
    # Two 10x10 boxes offset by 5 in x: intersection 50, union 150 -> 1/3.
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[5.0, 0.0, 15.0, 10.0]])
    assert iou_matrix(a, b)[0, 0] == pytest.approx(1.0 / 3.0)


def test_contained_box_iou_is_area_ratio():
    # 2x2 inside 4x4: intersection 4, union 16 -> 0.25.
    outer = np.array([[0.0, 0.0, 4.0, 4.0]])
    inner = np.array([[1.0, 1.0, 3.0, 3.0]])
    assert iou_matrix(outer, inner)[0, 0] == pytest.approx(0.25)


def test_quarter_overlap_iou():
    # Offset by 5 in both axes: intersection 25, union 175 -> 1/7.
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[5.0, 5.0, 15.0, 15.0]])
    assert iou_matrix(a, b)[0, 0] == pytest.approx(1.0 / 7.0)


def test_iou_matrix_shape_and_symmetry():
    a = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    m = iou_matrix(a, a)
    assert m.shape == (2, 2)
    assert np.allclose(m, m.T)
    assert np.allclose(np.diag(m), 1.0)


def test_iou_with_empty_inputs():
    a = np.zeros((0, 4))
    b = np.array([[0.0, 0.0, 1.0, 1.0]])
    assert iou_matrix(a, b).shape == (0, 1)
    assert iou_matrix(b, a).shape == (1, 0)


def test_pairwise_iou_matches_matrix_row():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [2.0, 2.0, 12.0, 12.0]])
    probe = np.array([1.0, 1.0, 11.0, 11.0])
    assert np.allclose(pairwise_iou(probe, boxes), iou_matrix(probe[None], boxes)[0])


def test_format_conversion_roundtrip():
    xyxy = np.array([[10.0, 20.0, 40.0, 60.0], [0.0, 0.0, 5.0, 8.0]])
    assert np.allclose(cxcywh_to_xyxy(xyxy_to_cxcywh(xyxy)), xyxy)


def test_known_conversion_values():
    c = xyxy_to_cxcywh(np.array([[10.0, 20.0, 30.0, 60.0]]))[0]
    assert c == pytest.approx([20.0, 40.0, 20.0, 40.0])


def test_clip_boxes_to_image():
    out = clip_boxes(np.array([[-5.0, -5.0, 105.0, 50.0]]), 100.0, 80.0)[0]
    assert out == pytest.approx([0.0, 0.0, 100.0, 50.0])


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        box_area(np.zeros((3, 5)))
