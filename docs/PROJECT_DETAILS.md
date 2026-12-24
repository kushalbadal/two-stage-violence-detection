# Project details: Two-Stage Video Violence Detection

This document is the full technical description of the project. Every number is taken from the
manuscript, which is under review at *Multimedia Tools and Applications*.

## 1. Problem

The task is to decide whether a short surveillance clip (about 5 s) shows a fight.

- **What makes it hard:**
  - violent and non-violent activity can look alike (sport, crowds, fast movement);
  - camera quality and viewpoint vary widely;
  - pose estimation fails under occlusion and crowding.
- **The state of the art** on the RWF-2000 benchmark is CUE-Net (94.00%). It is an end-to-end
  video transformer with 354M trainable parameters.
- **The question of this project:** can the same accuracy be reached by training only a small
  model on top of frozen, general-purpose pretrained models? And what does each part of such a
  system actually contribute?

## 2. Method

### Stage 1: feature extraction (frozen models, run once per video)

The pipeline samples 32 frames uniformly from each clip and keeps up to 8 persons per frame.

| Stream | Model / method | Output per clip |
|---|---|---|
| Persons and poses | YOLOv8x-Pose (17 keypoints) + YOLOv8x for persons without keypoints | boxes; skeleton positions (51), velocities (34), accelerations (34) per person and frame |
| Pairwise interactions | geometry of each person pair | 12 features per pair and frame: distance, approach velocity, box IoU, limb distance, height difference, facing orientation, arm extension, hand and head distance |
| Scene | VideoMAE-Huge (Kinetics-400), 16 frames | 1280-d features |
| Person appearance | CLIP ViT-L/14 on each person crop | 768-d per person and frame |
| Semantic scores | CLIP image-text similarity to 8 violent and 8 non-violent prompts | 18-d |
| Motion | Farneback dense optical flow, 31 frame pairs | 5 statistics per frame |
| Detection quality | person counts, missing detections, motion descriptors | 6 + 8 values |

Each video produces one feature archive. Stage 1 uses about 1.2B frozen parameters.

### Stage 2: classification model (trainable, 1,774,744 parameters)

| Component | Parameters | Role |
|---|---|---|
| Skeleton-person encoder | 481,249 | MLP over pose + CLIP crop features per person; attention pooling over persons |
| Interaction aggregator | 6,192 | encodes the pairwise features; keeps the 3 most salient pairs per frame |
| Temporal escalation transformer | 831,745 | 3-layer transformer over the 32 frame tokens; an escalation head gives each frame a sigmoid weight used for temporal pooling |
| Visual stream projector | 369,888 | projects the VideoMAE scene features |
| Adaptive stream gating | 1,042 | weights the skeleton-based and visual streams from detection-quality and motion statistics |
| Motion context discriminator | 816 | small MLP over the clip-level motion descriptor |
| Classification head | 83,810 | fused 336-d vector → violence / non-violence |

### Training

- **Loss:**
  - R-Drop cross-entropy (two dropout passes, symmetric KL, label smoothing 0.05);
  - plus an escalation margin loss (margin 0.2, weight 0.1) that separates the peak frame
    weights of violent and non-violent clips;
  - plus feature-level mixup (Beta(0.3, 0.3)).
- **Optimizer:** AdamW, learning rate 2.5e-4, weight decay 0.06; cosine schedule with a 5-epoch
  warmup; gradient clipping 0.8; effective batch size 32; 35 epochs on RWF-2000.
- **Inference:** the deterministic pass and 8 Monte Carlo dropout passes are averaged.
- **Training time:** about five minutes per model on one RTX 4090.

## 3. Evaluation

### Datasets

| Dataset | Clips | Footage |
|---|---|---|
| RWF-2000 | 2,000 | fixed surveillance cameras |
| RLVS | 2,000 | hand-held, close range |
| Hockey Fights | 1,000 | broadcast ice hockey |
| SCFD | 300 | surveillance cameras |
| Movies Fights | 201 | staged movie fights |

### Main results

| Setting | Result |
|---|---|
| RWF-2000, standard 80/20 split | **94.00%** accuracy (93.45 ± 0.37% over five seeds); precision 92.72%, recall 95.50%, F1 94.09% |
| RWF-2000, 5-fold CV | 95.70 ± 1.03% |
| RLVS, 5-fold CV | 99.50 ± 0.27% (CUE-Net: 99.50%) |
| Hockey, 5-fold CV | 98.90 ± 0.58% |
| SCFD, 5-fold CV | 93.67 ± 1.63% |
| Movies, 5-fold CV | 100.0% |
| Unified model, all five datasets | 97.20 ± 0.60%, within one point of every dataset-specific model |

On RWF-2000, the published methods score as follows: ConvLSTM 77.00, I3D 83.40, Flow Gated
87.25, SPIL 89.30, Video Swin 91.25, ACTION-VST 93.59, CUE-Net 94.00. This work scores 94.00
with 1.78M trainable parameters, against 354M for CUE-Net.

### Cost (measured per 5-s clip, RTX 4090)

| Component | Time |
|---|---|
| Farneback optical flow (CPU) | 2,107 ms (47%) |
| YOLOv8x-Pose + YOLOv8x | 750 ms |
| Video decoding | 706 ms |
| CLIP person crops | 629 ms |
| VideoMAE-Huge | 140 ms |
| Stage 2, 8 MC-dropout passes | 23.9 ms (one pass: 3.2 ms) |
| **End to end** | **4,475 ms** |

Peak GPU memory is 5.1 GiB for Stage 1 and about 200 MiB for Stage 2. The Stage 2 model file is
6.77 MiB. The efficiency claim concerns the trainable classifier. The full pipeline is larger
and slower than end-to-end models.

### Deeper analyses

- **Five-seed ablation, paired t-tests:**
  - Removing the person-crop features costs 2.70 points (p = 0.013). Removing the skeleton-person
    encoder costs 2.65 (p = 0.004), the visual stream 2.45 (p = 0.002) and augmentation 2.30
    (p = 0.001).
  - Removing the transformer, the interaction features, the gating, the motion discriminator or
    the semantic scores changes the accuracy by at most 0.25 points (not significant).
  - A reduced model is 0.40 points less accurate (p = 0.327). It uses softmax attention pooling
    and constant gates, and has no margin loss, interaction features, semantic scores or motion
    discriminator.
  - Removing the optical flow or the keypoint inputs does not lower the accuracy. The detectors
    appear to matter mainly through the person crops.
- **Sensitivity:** four hyperparameters (number of pairs K, transformer depth, margin, margin
  weight) were varied over five seeds each.
- **Escalation weights:**
  - Tested on composed sequences in which the class changes in the middle, and with a deletion
    test.
  - The weights are nearly constant within a clip and mostly follow the clip-level decision.
    They do not localize the violent moment better than standard attention.
  - The project therefore does not claim temporal interpretability.
- **Robustness:**
  - The test videos were degraded and passed through the complete pipeline again, without
    retraining.
  - Accuracy: 93.35% unmodified; 92.65% / 84.35% under moderate / severe low light; 90.55% /
    87.45% with 15% / 30% occlusion.
  - Under severe low light the errors are one-sided: recall falls to 70.8%.
  - The learned gates do not shift towards the visual stream when detections degrade.
- **Cross-dataset transfer:**
  - Zero-shot transfer ranges from 52% to 97%.
  - In leave-one-dataset-out training (pooled, domain-balanced, DANN), domain labels do not help.
  - Held-out Hockey reaches only 57–60% accuracy, although the AUC exceeds 93%, because most
    non-fight clips are labelled violent. The decision threshold has to be calibrated per site.
- **Near-duplicate / same-source analysis:**
  - Many clips of these datasets are cut from the same source video.
  - Grouping the cross-validation folds by source reduces the gap between cross-validation and
    the standard split from 2.22 to 0.52 points.
  - Clip-level cross-validation on these benchmarks is therefore optimistic.
- **Evaluation protocol:**
  - The 94.00% selects the epoch and threshold on the test split, as is common on this benchmark.
  - A stricter read-out (final epoch, threshold 0.5) lowers the five-seed accuracy by 1.10 points
    (1.65 with the corrected features), and is reported alongside.

## 4. Limitations (stated in the manuscript)

- **Cost:** Stage 1 is expensive (about 4.5 s per clip, about 1.2B frozen parameters); the
  optical flow alone takes 47% of the time.
- **Escalation weights:** they do not localize violence in time.
- **Gates:** they do not adapt to poor detections as intended.
- **Low light:** accuracy drops sharply in severe low light.
- **Dataset shift:** transfer to new datasets needs at least threshold calibration.
- **Optimistic benchmark numbers:** test-split model selection and same-source clips make
  benchmark numbers optimistic; the manuscript quantifies both effects.

## 5. About the demo video

- **Model:** the demo uses the trained standard-split model on RWF-2000 test clips, with one
  deterministic pass and threshold 0.5. On all 400 test clips this gives the same 191 / 185 /
  15 / 9 confusion matrix as the reported result.
- **Overlays:** boxes and skeletons come from YOLOv8x-Pose run on every frame, for display and
  for face blurring. The classifier itself uses the 32 frames sampled by Stage 1.
- **Clips:** four correct predictions and one miss, a crowded infrared night scene, are shown.
