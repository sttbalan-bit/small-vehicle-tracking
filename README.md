# AMAT V2 — Small Vehicle Detection & Tracking

Custom experimental small-object tracker for 1280×720, 10 FPS traffic video. Built for a take-home assignment requiring an independently implemented association algorithm, motion model, and track lifecycle.

## Setup

Python 3.10+:

```bash
pip install -r requirements.txt
python -m unittest -v
python run.py input10.mp4 --output v2_full.mp4
python run.py input10.mp4 --no-camera --output v2_motion.mp4
python run.py input10.mp4 --high 0.35 --output v2_sensitive.mp4
```

The input video must be 1280×720 at 10 FPS. Output is an annotated MP4 and a bounding-box CSV. The pretrained detector weights (`yolo11s.pt`) may be downloaded by Ultralytics at runtime.

## Algorithm

- YOLO11s, full-frame and overlapping tiled inference; class-aware duplicate suppression.
- Custom 8-dimensional state [cx, cy, w, h, vx, vy, vw, vh] with adaptive Kalman-style prediction and measurement update.
- Hungarian association with motion uncertainty, IoU, appearance histogram, scale, and confidence gating.
- Two-stage association (high-confidence followed by recovery with weak detections).
- Tentative and confirmed tracks, missed-detection expiry, and movement hysteresis.
- Optional camera-motion estimation from background optical flow and RANSAC affine fit.
- No ByteTrack, SORT, DeepSORT, Norfair, or cv2 legacy trackers.

Small object: both box dimensions below 40 pixels. Moving: displacement relative to the estimated camera transform exceeds a size-dependent threshold over recent observations. Parallax can undermine that test.

## Experimental checkpoint

Earlier experimental CSV analysis (300-frame video, not ground-truth evaluation):

| Diagnostic | V1 Enhanced | V2 Sensitive |
|---|---:|---:|
| Recorded track observations | 766 | 802 |
| Small-object observations | 288 | 270 |
| Short tracks (≤5 observations) | 12 | 3 |
| Within-track missing frames | 201 | 117 |
| Within-track continuity | 79.21% | 87.27% |

**Continuity is not accuracy.** IDF1, HOTA, precision, recall, true identity switches, and hardware FPS remain unverified. Ground-truth labelling and a fixed-hardware throughput test are required before final submission. The synthetic tests exercise selected tracker behaviours, not detector quality.

## Limitations and next work

Camera motion in moving-platform traffic footage may introduce parallax; tiny objects lack reliable appearance features; occlusion and crossings can still fragment or switch tracks. Next: annotate frames, calculate IDF1/HOTA, then compare V2 against a separately developed V3. Video footage is not included in this repository.

## Reference video (Google Drive)

- [User-provided traffic video / reference file](https://drive.google.com/file/d/1u4XxnKhQmveE9SlR2k_QcYwSqEtiU8Am/view?usp=drive_link)

This external file was linked by the project owner. Its contents and sharing permissions have not been independently verified. For the assignment, document source, clip duration, resolution and frame rate after downloading.

## Compliance validation — ground-truth toolkit (15 Dec 2026)

This is **not** yet a completed submission. Ground-truth-based tracking accuracy, stationary-vehicle rejection on real footage, hardware throughput, and a linked final annotated output remain pending. The ViT model-visualization assignment is separate and not implemented here.

```bash
pip install numpy scipy opencv-python
python tools/prepare_annotations.py input10.mp4 --out annotation_review --step 1
# Manually annotate every frame as verified_ground_truth.csv, with columns:
# frame,id,x1,y1,x2,y2,moving
python tools/evaluate_tracks.py --gt verified_ground_truth.csv --pred v2_sensitive.mp4.csv --frames 300
```

For stationary two-wheelers, record `moving=0` in the ground truth. Keep the same identity across successive frames. The evaluator computes frame-level precision, recall, IDF1, ID switches, MOTA and small-object recall. **It does not compute HOTA**. The evaluator is an assessment tool, not a tracking-library dependency. Never treat model predictions as independently verified ground truth. Run final throughput on a single consumer GPU or CPU and document device model and measured end-to-end FPS. A Colab T4 is not a consumer GPU.

## Frozen AMAT V2 checkpoint — 15 December 2026

- [Phase 3 tracking diagnostics, reproducibility and annotated-video SHA-256 manifest](docs/AMAT_V2_2026-12-15_CHECKPOINT.md)
- Reference run: `python run.py input10.mp4 --high 0.35 --output v2_sensitive.mp4`
- Annotated output MP4: `AMAT_V2_final_annotated_UNVERIFIED.mp4` (30 seconds, 300 frames, 10 FPS, 720p). **Not yet uploaded to GitHub or linked via persistent public storage.**
- CVAT review: Task 2838131, Job 4829244; imported auto-annotations remain unverified.
- **87.27% refers to within-track continuity, not ground-truth tracking accuracy.** Full validation and consumer-hardware throughput are still pending.
