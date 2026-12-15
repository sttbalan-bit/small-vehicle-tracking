# AMAT V2 checkpoint — 2026-12-15

Reference configuration: V2 Sensitive with --high 0.35. This is an experimental checkpoint, not a certified final submission.

## Implementation
YOLO11s with overlapping tiled detections; custom Kalman-like motion prediction; Hungarian motion/IoU/appearance/scale association; two-tier detection confidence; tentative and confirmed track lifecycles; optical-flow camera compensation; motion rejection. The prohibited third-party core tracker packages are not used.

## Measured diagnostic comparison (300 frames each)
| Measure | V2 Motion | V2 Full | V2 Sensitive |
|---|---:|---:|---:|
| Track observations | 739 | 728 | 802 |
| Small-object observations (both dimensions under 40 px) | 218 | 210 | 270 |
| Unique IDs | 31 | 31 | 35 |
| Short tracks (5 or fewer observations) | 6 | 6 | 3 |
| Missing frames inside ID lifespan | 145 | 116 | 117 |
| Within-track coverage | 83.60% | 86.26% | 87.27% |
| Frames with reported tracks | 276 | 276 | 288 |

Previous V1 Enhanced: 766 observations; 288 small observations; 39 IDs; 12 short tracks; 201 missing; 79.21% within-track coverage.
These numbers were recomputed from experimental CSVs. Coverage is NOT tracking accuracy, IDF1, HOTA, precision or recall.

## Annotated video artifact manifest
- File: AMAT_V2_final_annotated_UNVERIFIED.mp4
- MPEG-4 MP4, 1280x720, 10 FPS, 300 frames, 30.0 seconds
- Size: 23,175,893 bytes
- SHA-256: 28346aa8b25f60065e9711a3abd50d22c0f0001e99715dc9dbf9d69151330ab8
- This MP4 is NOT yet uploaded into GitHub. Keep the local or chat attachment; a persistent public artifact URL is still required. The earlier Google Drive URL is unverified as a link to this particular output file.

## Annotation and compliance status
- CVAT task 2838131, job 4829244. Imported boxes/IDs remain machine-generated UNVERIFIED proposals.
- Manually annotate every frame including missed small bikes, correct IDs and boxes, classify moving/stationary.
- Evaluate against independent ground truth: precision, recall, IDF1, identity switches, MOTA; HOTA remains unavailable.
- Measure throughput on a single consumer CPU/GPU and record the model and actual FPS; Colab T4 alone is not compliant with the consumer-GPU constraint.
- Link final annotated video and document original footage source/rights.
- Separate ViT visualization assignment has not been completed.

## Integrity
Do not claim 87.27% real tracking accuracy; it is a within-track continuity proxy, which may be improved by incorrect predictions.