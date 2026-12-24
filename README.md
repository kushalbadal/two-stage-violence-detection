# Two-Stage Video Violence Detection

**Multi-stream feature fusion and a temporal escalation transformer for violence detection in surveillance video**

Kushal Badal (first author), Md Tasnim Alam, Subhram Dasgupta, Xiaohong Yuan, Kaushik Roy
North Carolina A&T State University · *Manuscript under review at Multimedia Tools and Applications (Springer)*

![Demo preview](demo/demo_preview.gif)

▶ **Demo video (36 s):** [`demo/demo_violence_detection.mp4`](demo/demo_violence_detection.mp4)
📊 **Interactive results dashboard:** [open it in your browser](https://kushalbadal.github.io/two-stage-violence-detection/dashboard/)

---

## In one paragraph

Automated violence detection in surveillance video needs to be accurate, but most strong models
train hundreds of millions of parameters. This project splits the problem into two stages:

- **Stage 1** uses frozen, pretrained models to turn each clip into complementary feature streams:
  - person poses (YOLOv8-Pose);
  - scene features (VideoMAE);
  - person appearance and image-text similarity (CLIP);
  - motion (optical flow);
  - pairwise person interactions.
- **Stage 2** is a small trainable model of **1.78M parameters**, which fuses these streams with a
  skeleton-person encoder, an interaction aggregator, a temporal transformer with escalation-weighted
  pooling, and gates that depend on detection quality.

On the RWF-2000 benchmark it reaches **94.00% accuracy**. That matches CUE-Net, the best published
result, with **199× fewer trainable parameters**. A single model trained on five public datasets
reaches **97.20%**.

## Highlights

| | |
|---|---|
| **94.00%** | RWF-2000 accuracy, standard 80/20 split (93.45 ± 0.37% over five seeds) |
| **1.78M** | trainable parameters, versus 354M for CUE-Net at the same accuracy |
| **99.50% / 98.90% / 93.67%** | RLVS / Hockey / SCFD, 5-fold cross-validation |
| **97.20%** | one unified model trained on all five datasets (5,501 clips) |
| **3.2 ms** | per Stage 2 forward pass on an RTX 4090; about 5 minutes to train one model |
| **5 datasets, 19 tables** | same-domain, cross-dataset, leave-one-dataset-out, five-seed ablations, sensitivity, robustness and near-duplicate analysis |

## Demo

The demo runs the trained model on RWF-2000 **test** clips, which the model never saw during
training. In each clip:

- **During playback:** persons, 17-keypoint poses and the Stage 1 motion signal are shown as the
  32 frames are sampled.
- **After the 5-second clip:** Stage 2 outputs the stream gates, the per-frame escalation weights
  and the violence probability for the clip.

The video shows three fights the model detects correctly. It is not always right: on the 400 test
clips it misses 9 fights and raises 15 false alarms, and low light is its main weakness. The
test-set explorer in the dashboard shows every clip, including those mistakes. Faces are blurred.

| Fight detected | Bar brawl, many people |
|---|---|
| ![](demo/demo_still_fight.png) | ![](demo/demo_still_bar.png) |

## Results dashboard

[Open the live dashboard](https://kushalbadal.github.io/two-stage-violence-detection/dashboard/), or open `dashboard/index.html` from a local copy; no server needed.

- **Interactive charts:** hover over any bar or cell, or expand "Show data" for the numbers.
- **Test-set explorer:** shows all 400 RWF-2000 test clips. Hover over a clip to see its gates and
  escalation weights.
- **Embedded demo video.**

![Dashboard](dashboard/screenshots/dashboard_light.png)

A dark version is in `dashboard/screenshots/dashboard_dark.png`.

## Approach

![Architecture](figures/paper/01_architecture.png)

**Stage 1 runs offline, with frozen models, once per video.** It samples 32 frames per clip and
extracts:

- **Persons and poses:** YOLOv8x-Pose, plus YOLOv8x for persons without keypoints; up to 8 persons
  per frame. These give skeleton positions, velocities and accelerations.
- **Interactions:** 12 pairwise interaction features, such as approach velocity, limb proximity
  and facing orientation.
- **Scene:** VideoMAE-Huge scene features.
- **Appearance:** CLIP ViT-L/14 features of each person crop.
- **Semantic scores:** CLIP image-text similarity to 16 prompts.
- **Motion:** Farneback optical-flow statistics.
- **Detection quality:** statistics that describe how reliable the detections are.

**Stage 2 is trainable: 1.78M parameters, about 5 minutes per model.**

- **Skeleton-person encoder** with attention over persons.
- **Interaction aggregator** over the top-3 person pairs.
- **Temporal transformer** (3 layers), whose escalation head weights the frames for pooling.
- **Visual stream projector.**
- **Gates** that weight the skeleton and visual streams based on detection quality.
- **Motion context discriminator** and a **classification head**.

Training combines R-Drop cross-entropy, an escalation margin loss and feature-level mixup.
Inference averages 8 Monte Carlo dropout passes.

## Results

| | |
|---|---|
| ![](figures/portfolio/p1_rwf2000_comparison.png) | ![](figures/portfolio/p2_trainable_parameters.png) |
| ![](figures/portfolio/p3_five_datasets.png) | ![](figures/portfolio/p8_confusion_matrix.png) |
| ![](figures/portfolio/p4_cross_dataset_transfer.png) | ![](figures/portfolio/p5_ablation_five_seeds.png) |
| ![](figures/portfolio/p6_inference_time.png) | ![](figures/portfolio/p7_robustness.png) |

**Findings:**

- **Where the accuracy comes from:**
  - The appearance features carry most of the accuracy. Removing the person-crop features, the
    skeleton-person encoder or the visual stream costs 2.45–2.70 points (p < 0.05).
  - Removing the transformer, the interaction features, the gating or the motion discriminator
    changes the accuracy by less than 0.3 points (not significant).
- **Source overlap in cross-validation:** the five public datasets contain many clips cut from the
  same source video. Grouping the cross-validation folds by source reduces the gap between
  cross-validation and the standard split from 2.22 to 0.52 points. Cross-validation on these
  datasets is therefore optimistic.
- **Cost:** the trainable model takes 0.5% of the end-to-end time of 4.5 s per clip. Stage 1,
  especially the CPU optical flow (47%), dominates.
- **Generalization:** cross-dataset transfer is uneven, ranging from 52% to 97%. In
  leave-one-dataset-out training, accuracy on held-out Hockey stays at 57–60%, because most
  non-fight clips are labelled violent, although the AUC exceeds 93%. At a new site, the decision
  threshold should at least be calibrated on local data.

## What I did

- **Design:** designed the two-stage architecture and the Stage 2 model (escalation-weighted
  temporal pooling, detection-quality gating, pairwise interaction features).
- **Pipeline:** built the full pipeline in PyTorch:
  - multi-model Stage 1 feature extraction (YOLOv8, VideoMAE, CLIP, OpenCV optical flow) for
    5,501 videos;
  - training with R-Drop, mixup and a margin loss;
  - MC-dropout inference.
- **Evaluation** on five benchmarks:
  - same-domain 5-fold cross-validation;
  - a 5×5 cross-dataset matrix;
  - leave-one-dataset-out training with domain-balanced and domain-adversarial (DANN) variants;
  - a unified five-dataset model.
- **Statistical rigor:**
  - five-seed ablations with paired t-tests;
  - a hyperparameter sensitivity analysis;
  - a stricter evaluation read-out (final epoch, fixed threshold) next to the conventional one.
- **Diagnostics:**
  - a near-duplicate / same-source analysis of the five public datasets;
  - source-grouped cross-validation;
  - a test of whether the per-frame scores localize violence in time (they do not, and the
    manuscript says so);
  - robustness tests with low light, occlusion and missing detections, re-run through the full
    pipeline.
- **Measurement:** profiled the end-to-end cost per component on an RTX 4090.
- **Writing:** wrote the manuscript and the responses to the reviewers.
- **Portfolio material:** built this demo video, the dashboard and the figures.

## Tech stack

Python · PyTorch · Ultralytics YOLOv8 (pose and detection) · Hugging Face Transformers (VideoMAE) ·
OpenAI CLIP · OpenCV · NumPy / SciPy · Matplotlib · FFmpeg · HTML/SVG/JavaScript (dashboard) ·
NVIDIA RTX 4090

## Datasets

RWF-2000 (2,000 clips), RLVS (2,000), Hockey Fights (1,000), Surveillance Camera Fight Dataset
(300) and Movies Fights (201). All are public research datasets and must be obtained from their
authors. The demo shows short RWF-2000 test clips for illustration only, with faces blurred.

## Repository contents

```
README.md                     this page
docs/PROJECT_DETAILS.md       full technical description (method, training, evaluation, findings, limitations)
demo/                         demo video (MP4), GIF preview, still frames
dashboard/                    interactive results dashboard (index.html + data.js) and screenshots
figures/paper/                figures of the manuscript (architecture, datasets, results)
figures/portfolio/            portfolio charts (all values taken from the manuscript tables)
code/                         scripts that produced the demo, the dashboard data and the charts
```

To reproduce the demo material, you need the trained Stage 2 checkpoint and the Stage 1 features:

```bash
python code/scan_clips.py <project_root> <checkpoint.pth> clips.json             # model output on all 400 test clips
python code/pose_all.py pose.json <clip,clip,...> clips.json yolov8x-pose.pt     # per-frame poses (display only)
python code/make_demo_video.py clips.json pose.json <stage2_feature_dir> figures/paper/01_architecture.png demo/demo_violence_detection.mp4
python code/build_dashboard_data.py clips.json dashboard/data.js
python code/make_portfolio_charts.py figures/portfolio
```

## Notes on the numbers

- **Source:** all accuracies are taken from the manuscript.
- **How 94.00% was selected:** the epoch and the decision threshold were chosen on the test split,
  the common practice on this benchmark (CUE-Net reports its best epoch as well).
  - The manuscript also reports a stricter read-out: final epoch, fixed threshold 0.5.
  - Under that read-out, five-seed accuracy is 1.1–1.7 points lower.
- **Escalation weights:** the per-frame escalation weights are pooling weights. The manuscript
  shows that they are nearly constant within a clip and do not localize the violent moment in time.

## Citation

```
K. Badal, M. T. Alam, S. Dasgupta, X. Yuan, K. Roy.
Two-Stage Video Violence Detection via Multi-Stream Feature Fusion and Temporal Escalation Transformer.
Manuscript under review, Multimedia Tools and Applications, 2026.
```

© 2026 the authors. The figures and text are shared for portfolio purposes. Video frames are from
the RWF-2000 research dataset; faces are blurred.
