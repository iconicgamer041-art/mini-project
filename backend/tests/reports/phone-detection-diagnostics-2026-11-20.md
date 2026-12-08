# Phone Detection Diagnostics — 2026-11-20

## Environment and pipeline checks

- Ultralytics 8.4.216, YOLO26n and YOLO26s, Windows, RTX 3050 Laptop GPU (6 GB), CUDA device 0, FP16.
- The pretrained model reports COCO class ID 67 as `cell phone`; the backend resolves the ID from `model.names`.
- Browser/camera frames are JPEG encoded at the video element's intrinsic dimensions. FastAPI decodes them with `cv2.imdecode(..., IMREAD_COLOR)`; the decoded array remains BGR and retains its source dimensions. The frame is passed to `model.predict` without whole-frame resizing. Ultralytics converts BGR to RGB, normalizes uint8 values to 0–1 and runs its normal letterbox/preprocessing.
- Native tiling in the installed Ultralytics version uses 20% overlap and merges boxes back into source-image coordinates with duplicate suppression.
- The live path filters to the phone class and the selected YOLO confidence before ByteTrack. Before this diagnostic, ByteTrack used fixed .25 start/high thresholds and score-fused association, so lower-score detections could be thrown away before multi-frame confirmation.

## Labeled smoke set

The local evaluation split has only three COCO val images: two positive images with three annotated phones total, and one negative image. The phone boxes were corrected to the source dataset's xyxy annotations before scoring. This is a smoke set, not classroom footage, and the measurements are not classroom performance estimates.

### YOLO26n, 640 image size

| Inference | P/R/F1 at .10, .15, .20, .25, .35 | mAP@50 | Average latency | Peak allocated VRAM |
|---|---|---:|---:|---:|
| Standard | 0 / 0 / 0 at all five thresholds | 0.1021 | 66.39 ms | 48.4 MB |
| Native tile 640 | 0 / 0 / 0 at all five thresholds | 0.1021 | 60.22 ms | 48.4 MB |

At confidence .25, YOLO26n returned no matching phone detections on this sample set. In the single hand-held-phone image, raw phone candidates included 0.01379 near the phone and 0.00916 with a closer-fitting box; the .25 production threshold removes both.

### YOLO26s comparison

| Image size / mode | Threshold | Precision | Recall | F1 | mAP@50 | Average latency | Peak allocated VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 640 standard | .03 | .4000 | .6667 | .5000 | .5000 | 43.36 ms | 71.3 MB |
| 640 standard | .10 | .5000 | .3333 | .4000 | .5000 | 43.36 ms | 71.3 MB |
| 640 standard | .15 | .5000 | .3333 | .4000 | .5000 | 43.36 ms | 71.3 MB |
| 640 standard | .20 | 1.0000 | .3333 | .5000 | .5000 | 43.36 ms | 71.3 MB |
| 640 standard | .25 / .35 | 0 | 0 | 0 | .5000 | 43.36 ms | 71.3 MB |
| 640 native tile | .10 | .5000 | .3333 | .4000 | .5000 | 70.24 ms | 71.3 MB |
| 640 native tile | .03 | .4000 | .6667 | .5000 | .5000 | 70.24 ms | 71.3 MB |
| 640 native tile | .15 | .5000 | .3333 | .4000 | .5000 | 70.24 ms | 71.3 MB |
| 640 native tile | .20 | 1.0000 | .3333 | .5000 | .5000 | 70.24 ms | 71.3 MB |
| 640 native tile | .25 / .35 | 0 | 0 | 0 | .5000 | 70.24 ms | 71.3 MB |
| 960 standard | .10 | .5000 | .6667 | .5714 | .5685 | 64.60 ms | 99.2 MB |
| 960 standard | .03 | .3750 | 1.0000 | .5455 | .5685 | 64.60 ms | 99.2 MB |
| 960 standard | .15 | .6667 | .6667 | .6667 | .5685 | 64.60 ms | 99.2 MB |
| 960 standard | .20 / .25 / .35 | 0 | 0 | 0 | .5685 | 64.60 ms | 99.2 MB |
| 960 native tile | .10 | .5000 | .6667 | .5714 | .5685 | 86.66 ms | 99.2 MB |
| 960 native tile | .03 | .3750 | 1.0000 | .5455 | .5685 | 86.66 ms | 99.2 MB |
| 960 native tile | .15 | .6667 | .6667 | .6667 | .5685 | 86.66 ms | 99.2 MB |
| 960 native tile | .20 / .25 / .35 | 0 | 0 | 0 | .5685 | 86.66 ms | 99.2 MB |

The source images are all at most 640 pixels on their longest side, so 640 and 960 native tiling each processed one tile per image. These results do not measure a small-object benefit from overlapping classroom tiles. Standard and tiled predictions were the same for each same-size configuration; the runtime difference here is not evidence that tile inference improves accuracy.

## 4K coordinate and tracking smoke test

A synthetic 3840×2160 test canvas was made by placing the real 640×529 COCO hand-held-phone sample into a blank frame. This checks full-resolution decoding, native tile coordinate restoration and tracking; it is not classroom footage and was not used for accuracy metrics.

- YOLO26n, tile/imgsz 640, confidence .02: one phone candidate at 0.03067; source-coordinate box `(1864.0, 979.8, 1896.0, 1001.8)`, all coordinates in frame bounds.
- Four repeated frames with three-frame confirmation: visible detections `0, 0, 1, 1`; one event was emitted on frame 3, and none on frame 4.
- Warm repeated-frame processing was approximately 1.0–1.25 seconds per 4K frame (about 0.8–1.0 processing FPS); measured GPU allocation was 44.8 MB for the standalone frame. The first request after process start measured 5.64 seconds, so cold-start/first-shape latency is materially higher.
- Evidence capture remained disabled; test history rows created by this run were removed afterward.

## Artifacts

The uploaded COCO hand-held-phone frame and its raw post-NMS model output were saved privately under `backend/storage/debug-tests` (artifact ID `c2f29479dec64d5aa3840d2d96b4bbc1`). The JSON contains all-class IDs/names, scores and source-frame boxes; the annotated image draws phone-class candidates only.

## Limits

No real classroom footage was available in this workspace. No front/middle/back-row, partial-occlusion, lighting, or 70–80 student evaluation was performed. The current measurements do not establish usable classroom precision, recall, mAP, or reliability. YOLO26s scored better than YOLO26n on this tiny COCO sample, but both miss phones at .25; low thresholds increase false positives. Keep the threshold/model choice experimental until the actual failing image and a representative labeled classroom test split have been evaluated.
