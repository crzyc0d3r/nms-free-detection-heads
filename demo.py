"""Full comparison of the NMS-based and NMS-free detection pipelines.

Run ``python3 demo.py``. Everything is seeded, so repeated runs produce
identical numbers and identical figures.

Four studies are executed:

1. **Head-to-head metrics** on a shared set of scenes.
2. **Threshold sensitivity** -- sweep the NMS IoU threshold and the score
   threshold; the one-to-many pipeline moves a lot, the one-to-one pipeline
   has no IoU threshold at all.
3. **Crowding** -- as ground-truth objects overlap more, NMS starts deleting
   true positives; one-to-one assignment does not.
4. **Latency versus candidate count** -- NMS cost grows quadratically, the
   end-to-end path stays roughly flat.

Figures are written to ``output/`` using the non-interactive Agg backend.
"""

from __future__ import annotations

import os
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # headless: never opens a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from detheads import (  # noqa: E402
    MAX_DETECTIONS,
    EndToEndPipeline,
    NMSPipeline,
    evaluate,
    latency_curve,
    make_scene,
    one_to_many_head,
    one_to_one_head,
)

SEED = 20240517
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
MATCH_IOU = 0.5
NUM_SCENES = 24
NUM_CLASSES = 3


# --------------------------------------------------------------------------
# small table helper
# --------------------------------------------------------------------------
def print_table(headers: list[str], rows: Iterable[Iterable], title: str = "") -> None:
    """Print a fixed-width table to stdout."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    line = "  ".join("-" * w for w in widths)
    if title:
        print(f"\n{title}")
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print(line)
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


def banner(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


# --------------------------------------------------------------------------
# shared evaluation helper
# --------------------------------------------------------------------------
def run_scenes(
    pipeline,
    head_fn,
    crowding: float = 0.15,
    num_scenes: int = NUM_SCENES,
    num_objects: int = 12,
    seed: int = SEED,
) -> dict:
    """Average metrics and post-processing cost over ``num_scenes`` scenes."""
    acc = {k: [] for k in ("precision", "recall", "f1", "ap", "num_pred",
                           "iou_ops", "wall_ms", "tp", "fp", "fn")}
    for i in range(num_scenes):
        scene = make_scene(
            num_objects=num_objects, crowding=crowding,
            num_classes=NUM_CLASSES, rng=seed + i,
        )
        head = head_fn(scene, rng=seed + 10_000 + i)
        res = pipeline(head)
        m = evaluate(
            res.boxes, res.scores, scene.boxes,
            pred_labels=res.labels, gt_labels=scene.labels,
            iou_threshold=MATCH_IOU,
        )
        acc["precision"].append(m.precision)
        acc["recall"].append(m.recall)
        acc["f1"].append(m.f1)
        acc["ap"].append(m.ap)
        acc["num_pred"].append(m.num_pred)
        acc["tp"].append(m.tp)
        acc["fp"].append(m.fp)
        acc["fn"].append(m.fn)
        acc["iou_ops"].append(res.iou_ops)
        acc["wall_ms"].append(res.wall_time_s * 1000.0)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def head_one_to_many(scene, rng):
    return one_to_many_head(scene, duplicates_per_object=12,
                            num_classes=NUM_CLASSES, rng=rng)


def head_one_to_one(scene, rng):
    return one_to_one_head(scene, budget=MAX_DETECTIONS,
                           num_classes=NUM_CLASSES, rng=rng)


# --------------------------------------------------------------------------
# study 1: head-to-head
# --------------------------------------------------------------------------
def study_head_to_head() -> dict:
    banner("STUDY 1  Head-to-head on identical scenes")
    configs = [
        ("one-to-many + greedy NMS",
         NMSPipeline(score_threshold=0.25, iou_threshold=0.5, class_aware=False),
         head_one_to_many),
        ("one-to-many + class-aware NMS",
         NMSPipeline(score_threshold=0.25, iou_threshold=0.5, class_aware=True),
         head_one_to_many),
        ("one-to-many + Soft-NMS",
         NMSPipeline(score_threshold=0.25, soft=True, soft_sigma=0.5),
         head_one_to_many),
        ("one-to-one (NMS-free)",
         EndToEndPipeline(score_threshold=0.25, max_detections=MAX_DETECTIONS),
         head_one_to_one),
    ]
    results = {}
    rows = []
    for name, pipe, head_fn in configs:
        r = run_scenes(pipe, head_fn)
        results[name] = r
        rows.append([
            name, f"{r['precision']:.3f}", f"{r['recall']:.3f}",
            f"{r['f1']:.3f}", f"{r['ap']:.3f}", f"{r['num_pred']:.1f}",
            f"{r['iou_ops']:.0f}", f"{r['wall_ms']:.3f}",
        ])
    print_table(
        ["pipeline", "prec", "recall", "F1", "AP@0.5", "#det", "IoU ops", "post ms"],
        rows,
        title=f"Averaged over {NUM_SCENES} seeded scenes, 12 objects each, "
              f"match IoU = {MATCH_IOU}",
    )
    print("\nThe NMS-free path performs zero pairwise IoU operations: its "
          "post-processing\nis a sort and a slice, and there is no IoU "
          "threshold in its configuration.")
    return results


# --------------------------------------------------------------------------
# study 2: threshold sensitivity
# --------------------------------------------------------------------------
def study_thresholds() -> None:
    banner("STUDY 2  Threshold sensitivity (the tuning burden)")

    iou_grid = np.round(np.arange(0.30, 0.91, 0.05), 2)
    nms_f1, nms_prec, nms_rec = [], [], []
    for t in iou_grid:
        r = run_scenes(NMSPipeline(score_threshold=0.25, iou_threshold=float(t)),
                       head_one_to_many)
        nms_f1.append(r["f1"]); nms_prec.append(r["precision"]); nms_rec.append(r["recall"])

    e2e = run_scenes(EndToEndPipeline(score_threshold=0.25), head_one_to_one)

    print_table(
        ["NMS IoU thr", "prec", "recall", "F1"],
        [[f"{t:.2f}", f"{p:.3f}", f"{r:.3f}", f"{f:.3f}"]
         for t, p, r, f in zip(iou_grid, nms_prec, nms_rec, nms_f1)],
        title="One-to-many + NMS, sweeping the IoU suppression threshold",
    )
    spread = max(nms_f1) - min(nms_f1)
    print(f"\nF1 spread across the IoU sweep: {spread:.3f} "
          f"(best {max(nms_f1):.3f} at IoU={iou_grid[int(np.argmax(nms_f1))]:.2f}, "
          f"worst {min(nms_f1):.3f})")
    print(f"One-to-one pipeline F1: {e2e['f1']:.3f} -- constant, because it has "
          "no IoU threshold to sweep.")

    score_grid = np.round(np.arange(0.05, 0.56, 0.05), 2)
    s_nms_f1, s_e2e_f1 = [], []
    for s in score_grid:
        s_nms_f1.append(run_scenes(
            NMSPipeline(score_threshold=float(s), iou_threshold=0.5),
            head_one_to_many)["f1"])
        s_e2e_f1.append(run_scenes(
            EndToEndPipeline(score_threshold=float(s)), head_one_to_one)["f1"])

    print_table(
        ["score thr", "NMS F1", "one-to-one F1"],
        [[f"{s:.2f}", f"{a:.3f}", f"{b:.3f}"]
         for s, a, b in zip(score_grid, s_nms_f1, s_e2e_f1)],
        title="Score-threshold sweep (both pipelines have this knob)",
    )
    print(f"\nF1 spread over the score sweep -- NMS: "
          f"{max(s_nms_f1) - min(s_nms_f1):.3f}, "
          f"one-to-one: {max(s_e2e_f1) - min(s_e2e_f1):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(iou_grid, nms_f1, "o-", label="one-to-many + NMS: F1")
    axes[0].plot(iou_grid, nms_prec, "s--", alpha=0.7, label="precision")
    axes[0].plot(iou_grid, nms_rec, "^--", alpha=0.7, label="recall")
    axes[0].axhline(e2e["f1"], color="crimson", lw=2,
                    label=f"one-to-one F1 = {e2e['f1']:.3f} (no IoU knob)")
    axes[0].set_xlabel("NMS IoU threshold")
    axes[0].set_ylabel("score")
    axes[0].set_title("Sensitivity to the NMS IoU threshold")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].plot(score_grid, s_nms_f1, "o-", label="one-to-many + NMS")
    axes[1].plot(score_grid, s_e2e_f1, "s-", color="crimson", label="one-to-one")
    axes[1].set_xlabel("confidence threshold")
    axes[1].set_ylabel("F1")
    axes[1].set_title("Sensitivity to the confidence threshold")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)

    fig.suptitle("Threshold tuning burden: NMS adds a knob that must travel "
                 "with the model", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "threshold_sensitivity.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"\nsaved {path}")


# --------------------------------------------------------------------------
# study 3: crowding
# --------------------------------------------------------------------------
def study_crowding() -> None:
    banner("STUDY 3  Crowded scenes (NMS deletes true positives)")

    grid = np.round(np.arange(0.0, 1.001, 0.10), 2)
    rows = []
    nms_recall, e2e_recall, nms_f1, e2e_f1, overlap = [], [], [], [], []

    for c in grid:
        scenes = [make_scene(num_objects=12, crowding=float(c),
                             num_classes=NUM_CLASSES, rng=SEED + i)
                  for i in range(NUM_SCENES)]
        overlap.append(float(np.mean([s.meta["mean_pairwise_iou"] for s in scenes])))

        a = run_scenes(NMSPipeline(score_threshold=0.25, iou_threshold=0.5),
                       head_one_to_many, crowding=float(c))
        b = run_scenes(EndToEndPipeline(score_threshold=0.25),
                       head_one_to_one, crowding=float(c))
        nms_recall.append(a["recall"]); e2e_recall.append(b["recall"])
        nms_f1.append(a["f1"]); e2e_f1.append(b["f1"])
        rows.append([f"{c:.2f}", f"{overlap[-1]:.3f}",
                     f"{a['recall']:.3f}", f"{a['fn']:.2f}", f"{a['f1']:.3f}",
                     f"{b['recall']:.3f}", f"{b['fn']:.2f}", f"{b['f1']:.3f}"])

    print_table(
        ["crowding", "mean GT IoU", "NMS rec", "NMS FN", "NMS F1",
         "1:1 rec", "1:1 FN", "1:1 F1"],
        rows,
        title="Recall as ground-truth objects overlap more",
    )
    print(f"\nRecall drop from the least to the most crowded setting --"
          f"\n  one-to-many + NMS: {nms_recall[0] - nms_recall[-1]:+.3f}"
          f"\n  one-to-one       : {e2e_recall[0] - e2e_recall[-1]:+.3f}")
    print("NMS cannot tell a duplicate of one object from a genuine neighbour;"
          "\nonce two true objects overlap past the IoU threshold, one of them "
          "is deleted.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(overlap, nms_recall, "o-", label="one-to-many + NMS")
    axes[0].plot(overlap, e2e_recall, "s-", color="crimson", label="one-to-one")
    axes[0].set_xlabel("mean pairwise IoU between ground-truth objects")
    axes[0].set_ylabel("recall")
    axes[0].set_title("Recall under crowding")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].plot(grid, nms_f1, "o-", label="one-to-many + NMS")
    axes[1].plot(grid, e2e_f1, "s-", color="crimson", label="one-to-one")
    axes[1].set_xlabel("crowding parameter")
    axes[1].set_ylabel("F1")
    axes[1].set_title("F1 under crowding")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)

    fig.suptitle("Crowded scenes: suppression by IoU removes real objects",
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "crowding_study.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"\nsaved {path}")


# --------------------------------------------------------------------------
# study 4: latency
# --------------------------------------------------------------------------
def study_latency() -> None:
    banner("STUDY 4  Post-processing latency vs candidate count")

    dup_grid = [2, 5, 10, 20, 40, 70, 110, 160]
    scene = make_scene(num_objects=12, crowding=0.15, num_classes=NUM_CLASSES,
                       rng=SEED)

    nms_heads, e2e_heads = [], []
    for k in dup_grid:
        nms_heads.append(one_to_many_head(
            scene, duplicates_per_object=k, num_background=24,
            num_classes=NUM_CLASSES, rng=SEED + k))
        # The end-to-end head's output size is fixed by the budget, so the
        # same budget is used at every point on the curve.
        e2e_heads.append(one_to_one_head(
            scene, budget=MAX_DETECTIONS, num_classes=NUM_CLASSES, rng=SEED + k))

    nms_curve = latency_curve(
        {"one-to-many + NMS": NMSPipeline(score_threshold=0.25, iou_threshold=0.5)},
        nms_heads, repeats=15)["one-to-many + NMS"]
    e2e_curve = latency_curve(
        {"one-to-one": EndToEndPipeline(score_threshold=0.25)},
        e2e_heads, repeats=15)["one-to-one"]

    print_table(
        ["candidates", "NMS ms", "NMS IoU ops", "NMS sort ops",
         "1:1 cands", "1:1 ms", "1:1 IoU ops"],
        [[a.num_candidates, f"{a.mean_ms:.4f}", a.iou_ops, a.sort_ops,
          b.num_candidates, f"{b.mean_ms:.4f}", b.iou_ops]
         for a, b in zip(nms_curve, e2e_curve)],
        title="Mean post-processing wall time over 15 repeats",
    )

    growth_nms = nms_curve[-1].mean_ms / max(nms_curve[0].mean_ms, 1e-9)
    growth_e2e = e2e_curve[-1].mean_ms / max(e2e_curve[0].mean_ms, 1e-9)
    print(f"\nLatency growth from the smallest to the largest candidate set --"
          f"\n  one-to-many + NMS: x{growth_nms:.1f}"
          f"\n  one-to-one       : x{growth_e2e:.1f} (fixed 300-slot output)")
    print("NMS is O(n^2) pairwise IoU in the worst case and runs on the CPU "
          "after the\nforward pass; the end-to-end path only sorts and slices.")

    cands = [r.num_candidates for r in nms_curve]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(cands, [r.mean_ms for r in nms_curve], "o-",
                 label="one-to-many + NMS")
    axes[0].plot(cands, [r.mean_ms for r in e2e_curve], "s-", color="crimson",
                 label=f"one-to-one (fixed {MAX_DETECTIONS} slots)")
    axes[0].set_xlabel("candidate boxes out of the head")
    axes[0].set_ylabel("post-processing time (ms)")
    axes[0].set_title("Measured wall-clock cost")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].plot(cands, [max(r.iou_ops, 0.5) for r in nms_curve], "o-",
                 label="NMS: pairwise IoU ops")
    axes[1].plot(cands, [max(r.sort_ops, 0.5) for r in nms_curve], "^--",
                 alpha=0.7, label="NMS: sort ops")
    axes[1].plot(cands, [max(r.sort_ops, 0.5) for r in e2e_curve], "s-",
                 color="crimson", label="one-to-one: sort ops (IoU ops = 0)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("candidate boxes out of the head")
    axes[1].set_ylabel("operations (log scale)")
    axes[1].set_title("Analytic operation count")
    axes[1].grid(alpha=0.3, which="both"); axes[1].legend(fontsize=8)

    fig.suptitle("NMS cost grows with candidate count; the end-to-end path "
                 "stays flat", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "latency_vs_candidates.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"\nsaved {path}")


# --------------------------------------------------------------------------
# qualitative figure
# --------------------------------------------------------------------------
def figure_qualitative() -> None:
    """Draw raw candidates and final detections for both paths on one scene."""
    scene = make_scene(num_objects=8, crowding=0.45, num_classes=NUM_CLASSES,
                       rng=SEED)
    om = head_one_to_many(scene, rng=SEED + 1)
    oo = head_one_to_one(scene, rng=SEED + 1)
    nms_res = NMSPipeline(score_threshold=0.25, iou_threshold=0.5)(om)
    e2e_res = EndToEndPipeline(score_threshold=0.25)(oo)

    def draw(ax, boxes, color, lw=1.0, alpha=1.0, label=None):
        for i, b in enumerate(np.asarray(boxes).reshape(-1, 4)):
            ax.add_patch(plt.Rectangle(
                (b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                edgecolor=color, lw=lw, alpha=alpha,
                label=label if i == 0 else None))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    panels = [
        ("Ground truth", [(scene.boxes, "black", 1.8, 1.0, "GT")]),
        (f"One-to-many head: {len(om)} raw candidates",
         [(scene.boxes, "black", 1.8, 0.9, "GT"),
          (om.boxes[om.scores >= 0.25], "tab:blue", 0.6, 0.45, "candidates")]),
        (f"After NMS: {len(nms_res)} boxes",
         [(scene.boxes, "black", 1.8, 0.9, "GT"),
          (nms_res.boxes, "tab:blue", 1.6, 1.0, "kept")]),
        (f"One-to-one head: {len(e2e_res)} boxes, no suppression",
         [(scene.boxes, "black", 1.8, 0.9, "GT"),
          (e2e_res.boxes, "crimson", 1.6, 1.0, "final")]),
    ]
    for ax, (title, layers) in zip(axes, panels):
        for boxes, color, lw, alpha, label in layers:
            draw(ax, boxes, color, lw, alpha, label)
        ax.set_xlim(0, scene.width); ax.set_ylim(scene.height, 0)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("Same crowded scene, two ways of producing final boxes",
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "qualitative_scene.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"\nsaved {path}")


def figure_summary(results: dict) -> None:
    """Grouped bar chart of the head-to-head metrics."""
    names = list(results)
    metrics = ["precision", "recall", "f1", "ap"]
    x = np.arange(len(metrics))
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, n in enumerate(names):
        vals = [results[n][m] for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=n)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["precision", "recall", "F1", "AP@0.5"])
    ax.set_ylim(0, 1.15); ax.set_ylabel("score"); ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"Head-to-head over {NUM_SCENES} seeded scenes")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "metrics_comparison.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"saved {path}")


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(SEED)

    banner("nms-free-detection-heads -- one-to-many + NMS  vs  one-to-one "
           "end-to-end")
    print(f"seed = {SEED} | scenes per measurement = {NUM_SCENES} | "
          f"max detections budget = {MAX_DETECTIONS}")

    results = study_head_to_head()
    figure_summary(results)
    study_thresholds()
    study_crowding()
    study_latency()
    figure_qualitative()

    banner("Takeaways")
    print("""\
1. Redundant one-to-many predictions train well but are not usable output:
   they need Non-Maximum Suppression, a CPU stage outside the network.
2. NMS adds an IoU threshold. Its value materially changes precision and
   recall, it does not transfer across datasets, and it has to be shipped and
   re-validated on every deployment target.
3. NMS is quadratic in candidate count in the worst case, so post-processing
   latency scales with scene complexity -- the opposite of what an edge
   deployment wants.
4. NMS deletes genuine neighbouring objects in crowded scenes, because it
   cannot distinguish a duplicate from a real overlapping object.
5. A one-to-one head makes the output final in a single pass: fixed-size,
   predictable, no IoU threshold, no post-processing stage to port.""")
    print(f"\nFigures written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
