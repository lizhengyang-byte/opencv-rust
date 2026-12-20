# P2 · Module List & Priority

## Full module table (15 `main` modules)

| # | Module | Contents | Depends on | Milestone | Status |
|---|---|---|---|---|---|
| 1 | core | Types / basic ops / parallelism / SIMD | — | M1 | 🟡 |
| 2 | imgproc | Color / filtering / geometry / morphology / contours | core | M2 | ⬜ |
| 3 | imgcodecs | PNG/JPEG/… codecs | core(+imgproc) | M6 (track A) | ⬜ |
| 4 | videoio | Video containers / capture | core | M6 (track B) | ⬜ |
| 5 | highgui | Windows / events / UI | core | M6 (track C) | ⬜ |
| 6 | video | Optical flow / background subtraction / tracking | imgproc | M3 | ⬜ |
| 7 | calib3d | Calibration / stereo / solvePnP | imgproc | M3 | ⬜ |
| 8 | features2d | SIFT / ORB / matching | imgproc | M3 | ⬜ |
| 9 | objdetect | Cascades / HOG / QR | imgproc | M4 | ⬜ |
| 10 | dnn | Inference engine / ONNX | core | M5 | ⬜ |
| 11 | ml | SVM / KNN / decision trees | core | M4 | ⬜ |
| 12 | flann | KD-tree nearest neighbors | core | M4 | ⬜ |
| 13 | photo | Inpainting / denoising / HDR | imgproc | M4 | ⬜ |
| 14 | stitching | Panorama stitching | features2d+calib3d | M5 | ⬜ |
| 15 | gapi | Graph computation framework | core | M6 | ⬜ |

Status legend: ⬜ not started / 🟡 in progress / 🟢 verified

## Dependency graph

```
core → imgproc → { video, calib3d, features2d, objdetect, photo }
core → { ml, flann, dnn, gapi }
stitching → { features2d, calib3d }
imgcodecs / videoio / highgui → core（three self-built tracks）
```

## Three self-built tracks

| Track | Contents | Start time |
|---|---|---|
| A Codecs | PNG → JPEG → TIFF → WebP → JPEG2000 | After `core` stabilizes |
| B Video containers | AVI → MP4 → capture | Mid-to-late `imgproc` |
| C GUI | Headless → real windows | In sync with `highgui` |

## Priority principles

1. `core` + `imgproc` first (covers ~80% of everyday use).
2. Follow dependency order.
3. `dnn` / codecs are the largest single points of work — independent tracks, tackled last.
