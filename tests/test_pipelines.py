"""End-to-end checks of the two post-processing pipelines."""

import numpy as np
import pytest

from detheads import (
    MAX_DETECTIONS,
    EndToEndPipeline,
    NMSPipeline,
    evaluate,
    make_scene,
    one_to_many_head,
    one_to_one_head,
)

EASY = dict(num_objects=8, crowding=0.0)


def _easy_scene(seed):
    return make_scene(rng=seed, **EASY)


def test_one_to_one_pipeline_never_exceeds_the_budget():
    for seed in range(5):
        scene = _easy_scene(seed)
        head = one_to_one_head(scene, budget=MAX_DETECTIONS, rng=seed)
        assert len(head) <= MAX_DETECTIONS
        res = EndToEndPipeline(score_threshold=0.0)(head)
        assert len(res) <= MAX_DETECTIONS


def test_one_to_one_head_emits_exactly_the_budget_of_slots():
    head = one_to_one_head(_easy_scene(1), budget=MAX_DETECTIONS, rng=1)
    assert len(head) == MAX_DETECTIONS


def test_one_to_one_pipeline_performs_no_iou_operations():
    head = one_to_one_head(_easy_scene(2), rng=2)
    res = EndToEndPipeline()(head)
    assert res.iou_ops == 0
    assert res.meta["iou_threshold"] is None


def test_nms_pipeline_performs_iou_operations():
    head = one_to_many_head(_easy_scene(2), rng=2)
    res = NMSPipeline(iou_threshold=0.5)(head)
    assert res.iou_ops > 0


def test_both_pipelines_recover_all_objects_in_an_easy_scene():
    for seed in range(4):
        scene = _easy_scene(seed)

        om = one_to_many_head(scene, rng=100 + seed)
        nms_res = NMSPipeline(score_threshold=0.25, iou_threshold=0.5)(om)
        m_nms = evaluate(nms_res.boxes, nms_res.scores, scene.boxes,
                         pred_labels=nms_res.labels, gt_labels=scene.labels)

        oo = one_to_one_head(scene, rng=100 + seed)
        e2e_res = EndToEndPipeline(score_threshold=0.25)(oo)
        m_e2e = evaluate(e2e_res.boxes, e2e_res.scores, scene.boxes,
                         pred_labels=e2e_res.labels, gt_labels=scene.labels)

        assert m_nms.recall == pytest.approx(1.0), f"NMS recall, seed {seed}"
        assert m_e2e.recall == pytest.approx(1.0), f"one-to-one recall, seed {seed}"


def test_nms_collapses_the_duplicate_candidates():
    scene = _easy_scene(3)
    head = one_to_many_head(scene, duplicates_per_object=20, rng=3)
    res = NMSPipeline(score_threshold=0.25, iou_threshold=0.5)(head)
    assert len(head) > 20 * len(scene) - 1
    assert len(res) < len(head) / 4


def test_raising_the_score_threshold_never_increases_detections():
    head = one_to_one_head(_easy_scene(4), rng=4)
    counts = [len(EndToEndPipeline(score_threshold=t)(head))
              for t in (0.0, 0.2, 0.5, 0.9)]
    assert counts == sorted(counts, reverse=True)


def test_pipelines_share_the_result_interface():
    scene = _easy_scene(5)
    for pipe, head in (
        (NMSPipeline(), one_to_many_head(scene, rng=5)),
        (EndToEndPipeline(), one_to_one_head(scene, rng=5)),
    ):
        res = pipe(head)
        assert res.boxes.shape[0] == res.scores.shape[0] == res.labels.shape[0]
        assert res.boxes.shape[1] == 4
        assert res.wall_time_s >= 0.0
        assert res.num_candidates == len(head)


def test_crowding_hurts_nms_recall_more_than_one_to_one():
    def mean_recall(crowding, use_nms):
        rec = []
        for seed in range(8):
            scene = make_scene(num_objects=12, crowding=crowding, rng=seed)
            if use_nms:
                head = one_to_many_head(scene, rng=500 + seed)
                res = NMSPipeline(score_threshold=0.25, iou_threshold=0.5)(head)
            else:
                head = one_to_one_head(scene, rng=500 + seed)
                res = EndToEndPipeline(score_threshold=0.25)(head)
            rec.append(evaluate(res.boxes, res.scores, scene.boxes,
                                pred_labels=res.labels,
                                gt_labels=scene.labels).recall)
        return float(np.mean(rec))

    nms_drop = mean_recall(0.0, True) - mean_recall(0.95, True)
    e2e_drop = mean_recall(0.0, False) - mean_recall(0.95, False)
    assert nms_drop > e2e_drop
