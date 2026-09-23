"""Checks of the scene generator and the benchmarking helpers."""

import numpy as np

from detheads import (
    EndToEndPipeline,
    NMSPipeline,
    latency_curve,
    make_scene,
    mean_pairwise_iou,
    one_to_many_head,
    one_to_one_head,
    time_pipeline,
)


def test_scene_generation_is_deterministic():
    a = make_scene(num_objects=10, crowding=0.3, rng=42)
    b = make_scene(num_objects=10, crowding=0.3, rng=42)
    assert np.allclose(a.boxes, b.boxes)
    assert np.array_equal(a.labels, b.labels)


def test_scene_boxes_are_valid_and_inside_the_image():
    s = make_scene(num_objects=25, crowding=0.5, rng=1)
    assert np.all(s.boxes[:, 2] >= s.boxes[:, 0])
    assert np.all(s.boxes[:, 3] >= s.boxes[:, 1])
    assert s.boxes.min() >= 0.0
    assert s.boxes[:, [0, 2]].max() <= s.width
    assert s.boxes[:, [1, 3]].max() <= s.height


def test_crowding_increases_ground_truth_overlap():
    sparse = np.mean([mean_pairwise_iou(make_scene(12, 0.0, rng=i).boxes)
                      for i in range(10)])
    dense = np.mean([mean_pairwise_iou(make_scene(12, 0.95, rng=i).boxes)
                     for i in range(10)])
    assert dense > sparse


def test_head_simulators_are_deterministic():
    scene = make_scene(num_objects=6, rng=0)
    a = one_to_many_head(scene, rng=11)
    b = one_to_many_head(scene, rng=11)
    assert np.allclose(a.boxes, b.boxes) and np.allclose(a.scores, b.scores)


def test_one_to_many_head_emits_k_candidates_per_object():
    scene = make_scene(num_objects=6, rng=0)
    head = one_to_many_head(scene, duplicates_per_object=9, num_background=5,
                            rng=0)
    assert len(head) == 6 * 9 + 5


def test_head_scores_are_probabilities():
    scene = make_scene(num_objects=6, rng=0)
    for head in (one_to_many_head(scene, rng=1), one_to_one_head(scene, rng=1)):
        assert head.scores.min() >= 0.0 and head.scores.max() <= 1.0


def test_timing_record_has_sane_fields():
    scene = make_scene(num_objects=8, rng=0)
    head = one_to_many_head(scene, rng=0)
    rec = time_pipeline(NMSPipeline(), head, repeats=3, warmup=1)
    assert rec.num_candidates == len(head)
    assert rec.mean_ms > 0.0
    assert rec.iou_ops > 0


def test_nms_iou_ops_grow_with_candidate_count():
    scene = make_scene(num_objects=10, rng=0)
    heads = [one_to_many_head(scene, duplicates_per_object=k, rng=0)
             for k in (2, 8, 32)]
    curve = latency_curve({"nms": NMSPipeline()}, heads, repeats=2)["nms"]
    ops = [r.iou_ops for r in curve]
    assert ops == sorted(ops) and ops[0] < ops[-1]


def test_end_to_end_iou_ops_stay_zero():
    scene = make_scene(num_objects=10, rng=0)
    heads = [one_to_one_head(scene, rng=k) for k in (0, 1, 2)]
    curve = latency_curve({"e2e": EndToEndPipeline()}, heads, repeats=2)["e2e"]
    assert all(r.iou_ops == 0 for r in curve)
