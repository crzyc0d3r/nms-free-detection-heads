# nms-free-detection-heads

A dependency-light simulator and teaching lab that contrasts the two ways an
object detector can turn raw head outputs into final boxes.

It runs on CPU with **numpy** only (plus **matplotlib** for the figures). There
is no model, no dataset download and no GPU: the detection head is *simulated*
so that both post-processing strategies can be scored on byte-identical
inputs, which is exactly what makes the comparison clean.

## What it compares

**(A) The classic one-to-many head.**
During training, many anchors or feature-map points are assigned to each
ground-truth object. That redundancy is good for optimisation -- every object
gets dense supervision -- but at inference the head emits `K` overlapping
candidate boxes per object. Those duplicates are not usable output, so a
separate step outside the network has to clean them up: **Non-Maximum
Suppression**.

**(B) The modern one-to-one head.**
Training assigns *exactly one* prediction per ground-truth object, so the head
learns to emit one box per object. The output is final after a single forward
pass. The tensor still has a fixed size -- a max-detections budget of **300**,
mirroring common end-to-end configurations -- so unused slots carry
low-confidence background predictions that a plain score threshold removes.

## Why NMS-free / end-to-end heads matter

* **Redundant boxes help training but must be cleaned up at inference.** The
  duplicates that make a one-to-many head easy to train are precisely what
  makes its raw output unusable.
* **NMS lives outside the network.** It is not part of the exported graph. It
  is a hand-written CPU loop that has to be reimplemented, re-validated and
  re-benchmarked on every runtime you deploy to.
* **NMS adds tunable thresholds.** An IoU suppression threshold is a
  hyper-parameter with no principled default. The sweep in this lab moves F1
  by roughly 0.6 across a reasonable range of values -- a knob that has to
  travel with the model and be re-tuned per dataset.
* **NMS costs CPU time that scales with the scene.** It is `O(n^2)` pairwise
  IoU in the worst case, so post-processing gets *slower on harder images* --
  the opposite of what a latency budget on an edge device wants.
* **NMS behaves differently across deployment targets.** Tie-breaking, IoU
  epsilons, batching and class-aware handling all differ between
  implementations, so the same weights can yield different boxes on different
  runtimes.
* **NMS deletes true positives in crowded scenes.** It cannot distinguish a
  duplicate of one object from a genuine neighbouring object. Once two real
  objects overlap past the threshold, one of them is suppressed. The crowding
  study here reproduces that failure directly.
* **A one-to-one head makes the output final and predictable.** Fixed-size
  output, no IoU threshold, no post-processing stage to port -- which is what
  simplifies edge deployment.

## Code map

```
nms-free-detection-heads/
├── detheads/                 the library
│   ├── __init__.py           public API re-exports and the module map
│   ├── boxes.py              geometry primitives
│   ├── scene.py              synthetic ground-truth scene generator
│   ├── heads.py              the two detection-head simulators
│   ├── nms.py                suppression algorithms, written from scratch
│   ├── pipelines.py          the two post-processing pipelines
│   ├── metrics.py            matching and detection metrics
│   └── bench.py              latency measurement and operation counting
├── tests/                    pytest suite
│   ├── test_boxes.py         hand-computed IoU / conversion / area cases
│   ├── test_nms.py           suppression behaviour and cost counters
│   ├── test_metrics.py       matching, precision/recall/F1/AP sanity
│   ├── test_pipelines.py     budget, recall, crowding, shared interface
│   └── test_scene_and_bench.py  determinism, crowding, timing records
├── demo.py                   runs all four studies, writes figures + tables
├── output/                   generated PNG figures (git-ignored)
├── requirements.txt
└── .gitignore
```

| File | Responsibility | How it fits |
| --- | --- | --- |
| `detheads/boxes.py` | `iou_matrix`, `pairwise_iou`, `box_area`, `xyxy_to_cxcywh`, `cxcywh_to_xyxy`, `clip_boxes` | The bottom layer. Every other module speaks `xyxy`; the head simulators jitter boxes in `cxcywh` because that is how regression heads parameterise them. |
| `detheads/scene.py` | `Scene`, `make_scene`, `mean_pairwise_iou` | Generates seeded ground truth on an image plane. The `crowding` parameter (0 = spread out, 1 = tightly packed) is the single knob that drives the crowded-scene study. |
| `detheads/heads.py` | `HeadOutput`, `one_to_many_head`, `one_to_one_head`, `MAX_DETECTIONS = 300` | Fabricates raw head output. One-to-many emits `K` jittered duplicates per object plus background noise; one-to-one emits a single (noisier) box per object, padded with low-confidence slots up to the 300 budget. |
| `detheads/nms.py` | `greedy_nms`, `class_aware_nms`, `soft_nms`, `SuppressionResult` | Suppression from scratch: score sort, then discard by IoU. Each routine also returns `iou_ops`, the count of pairwise IoU evaluations it performed. |
| `detheads/pipelines.py` | `Pipeline`, `NMSPipeline`, `EndToEndPipeline`, `PipelineResult` | The two paths behind one callable interface `pipeline(head) -> PipelineResult`. `NMSPipeline` = threshold → suppress → top-k. `EndToEndPipeline` = threshold → top-k, with deliberately **no** IoU threshold parameter. |
| `detheads/metrics.py` | `match_predictions`, `evaluate`, `average_precision`, `DetectionMetrics` | Greedy IoU matching in descending score order (each ground-truth box can be claimed once), then precision, recall, F1 and single-threshold AP. Scores both pipelines identically. |
| `detheads/bench.py` | `time_pipeline`, `latency_curve`, `BenchRecord` | Wall-clock timing of the post-processing stage over repeated runs, paired with the hardware-independent `iou_ops` / `sort_ops` counters from the pipelines. |
| `detheads/__init__.py` | Public API | Flat re-exports so `from detheads import make_scene, NMSPipeline, evaluate` works. |
| `demo.py` | Experiment driver | Runs the head-to-head comparison, the threshold sweeps, the crowding sweep and the latency curve; prints tables and saves PNGs to `output/`. Fully seeded. |
| `tests/` | Correctness guardrails | Hand-computed IoU values, duplicate collapsing, threshold monotonicity, the 300-detection budget, full recall on easy scenes, and metric sanity. |

## How the pieces fit

```mermaid
flowchart TD
    S["scene.make_scene<br/>synthetic ground truth<br/>crowding parameter"] --> OM
    S --> OO

    subgraph HEADS["heads.py — simulated head outputs"]
        OM["one_to_many_head<br/>K redundant boxes per object"]
        OO["one_to_one_head<br/>1 box per object<br/>padded to 300 slots"]
    end

    OM --> A1["pipelines.NMSPipeline<br/>score threshold"]
    A1 --> A2["nms.greedy_nms /<br/>class_aware_nms / soft_nms<br/>O(n²) pairwise IoU, CPU,<br/>outside the network"]
    A2 --> A3["top-k truncate"]
    A3 --> R1["PipelineResult"]

    OO --> B1["pipelines.EndToEndPipeline<br/>score threshold"]
    B1 --> B2["sort + top-k slice<br/>no IoU suppression,<br/>no IoU threshold"]
    B2 --> R2["PipelineResult"]

    R1 --> M["metrics.evaluate<br/>greedy IoU matching →<br/>precision / recall / F1 / AP"]
    R2 --> M
    R1 --> B["bench.time_pipeline<br/>wall-clock ms + iou_ops / sort_ops"]
    R2 --> B

    M --> OUT["demo.py<br/>tables + PNG figures in output/"]
    B --> OUT
```

## Running it

```bash
python3 -m pip install -r requirements.txt

python3 demo.py                 # all four studies, tables + figures in output/
python3 -m pytest tests/ -q     # test suite
```

`demo.py` uses the matplotlib `Agg` backend, so it never opens a window and
works over SSH or in CI. Every random draw is seeded, so repeated runs
reproduce the same numbers and the same figures.

### What `demo.py` produces

| Figure | Shows |
| --- | --- |
| `output/metrics_comparison.png` | Precision / recall / F1 / AP of every pipeline variant, head to head. |
| `output/threshold_sensitivity.png` | Metrics versus the NMS IoU threshold and versus the confidence threshold, with the one-to-one result drawn as a flat reference line. |
| `output/crowding_study.png` | Recall and F1 as ground-truth objects overlap more. |
| `output/latency_vs_candidates.png` | Measured post-processing time and analytic operation counts versus candidate count. |
| `output/qualitative_scene.png` | One crowded scene: ground truth, raw one-to-many candidates, the boxes NMS keeps, and the one-to-one output. |

### Representative output

```
pipeline                       prec   recall  F1     AP@0.5  #det  IoU ops  post ms
one-to-many + greedy NMS       0.659  0.965   0.780  0.954   17.9  990      0.319
one-to-many + class-aware NMS  0.615  0.997   0.757  0.983   19.8  439      0.329
one-to-many + Soft-NMS         0.479  0.997   0.645  0.973   25.2  1442     0.667
one-to-one (NMS-free)          0.983  0.983   0.983  0.980   12.0  0        0.012
```

The exact figures depend on the simulator's noise settings -- the point is not
the absolute numbers but the structure: the NMS path spends hundreds to
thousands of pairwise IoU operations and an IoU threshold to reach its
operating point, while the end-to-end path spends zero of both and has one
fewer knob to ship.

## Further reading

The concept explored here is implemented for real in the open-source
[Ultralytics](https://github.com/ultralytics/ultralytics) project (AGPL-licensed),
which ships detectors with an NMS-free, one-to-one end-to-end head alongside
the classic one-to-many head. This repository is an independent simulation
lab, not a wrapper around that code.
