# PageQ — Smart Document Scanner

A Python + OpenCV document scanner: it detects a sheet of paper in the webcam stream, flattens it to A4 and saves the best frame, guiding the user with real-time visual feedback.

## Features

- **Document detection:** HSV masks (bright, low-saturation paper) combined with Canny edges, isolation with a convex hull, and selection of the contour with paper-like proportions. If the contour does not yield 4 corners, a `HoughLinesP` fallback groups the lines into two direction families and takes the corners from the intersections of the outermost lines.
- **Perspective transform:** the sheet is flattened to A4 (700×990). A margin (4% by default) is cropped from each side so the fingers holding the sheet are removed.
- **Sharpness and R/Y/G state:** the Laplacian variance over the central ROI drives the state shown on the overlay: **Red** = sheet missing or blurry, **Yellow** = detected but not sharp, **Green** = optimal sharpness. Thresholds use hysteresis so the state does not flicker.
- **Conditions indicator** (separate from R/Y/G): the overlay shows "PREA INTUNERIC" (too dark) when the mean ROI brightness is below a threshold, and "PREA MULTA MISCARE" (too much motion) when the mean difference between consecutive frames (`cv2.absdiff`) is too high.
- **Unfiltered scans:** the saved page is the webcam's own pixels, only flattened and cropped. No contrast, sharpening or shadow filters are applied, because on a 720p webcam they amplify sensor noise more than they help.
- **Smart capture:** on capture, among the good frames from the last 1.2 s, the one with the highest `sharpness × (1 − skin_fraction)` is kept. Skin is detected in YCrCb (Cr 135–180, Cb 85–135), so a sharp frame with fingers over the text loses to a slightly softer, clean one.
- **Multi-page sessions and PDF export:** each capture becomes a page of the current session, kept in memory as a lossless PNG. Finishing the session writes a single A4 PDF, `scans/scan_<session>.pdf`, using `img2pdf` (pages are embedded without recompression). No other files are written. The overlay shows the current page number and the total pages in the session.
- **Rejecting false sheets:** a candidate is ignored if it is small (background objects are far away), spans two or more frame borders (walls, door frames), has no inner edges (blank walls), or is not clearly brighter than its immediate surroundings (a patch of wall or furniture). Skin is never taken for the sheet. Once a sheet is found, detection prefers to stay on it so the outline does not jump between objects.

## Usage

```
pip install -r req.txt
python main.py
```

| Key               | Action                                                     |
| ----------------- | ---------------------------------------------------------- |
| `Space` / `Enter` | capture the best recent frame as a new page                |
| `Backspace`       | delete the last page                                       |
| `S`               | finish the session, export the PDF and start a new session |
| `Esc`             | cancel the session and discard its pages                   |
| `Q`               | quit (pages of an unexported session are lost)             |

For good scans:

- keep the **whole sheet** in the frame, all four corners visible;
- hold it close enough to fill **at least a sixth of the frame**; smaller sheets are ignored as background, and a 720p webcam has few pixels to spare;
- use a **darker background** behind the sheet (a desk, dark clothing); white paper in front of a white wall or shirt has no edge to detect.

The on-screen interface is in Romanian, written without diacritics because `cv2.putText` cannot render them.

## Project structure

| File                   | Responsibility                                                                                                                                       |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `main.py`              | `ScannerApp`: camera loop, windows, key-to-action table, capture burst                                                                               |
| `document_dec.py`      | `DocumentScanner`: per-frame pipeline (find sheet → stabilize → warp → sharpness → R/Y/G → overlay), plus the geometry and detection helpers it uses |
| `session.py`           | `ScanSession`: pages of the current session and PDF export                                                                                           |
| `test_document_dec.py` | self-checks on synthetic images                                                                                                                      |

## Configuration

Parameters are constants at the top of `document_dec.py`:

| Constant                                      | Default              | Purpose                                                                                  |
| --------------------------------------------- | -------------------- | ---------------------------------------------------------------------------------------- |
| `BORDER_CROP`                                 | `0.04`               | fraction cropped from each side after the perspective transform                          |
| `DARK_THRESHOLD`                              | `70`                 | mean brightness (0–255) below which "too dark" is shown                                  |
| `MOTION_THRESHOLD`                            | `8.0`                | mean inter-frame difference above which "too much motion" is shown                       |
| `MIN_EDGE_DENSITY`                            | `0.01`               | minimum fraction of edge pixels inside a candidate; below it the region is a blank wall  |
| `MIN_SHEET_AREA`                              | `0.15`               | minimum sheet area (fraction of the frame); smaller candidates are treated as background |
| `MIN_SHEET_CONTRAST`                          | `30`                 | how much brighter (0–255) the sheet must be than the area around it                      |
| `MIN_RECTANGULARITY`, `ASPECT_RANGE`          | `0.72`, `(1.1, 2.1)` | how rectangular and how elongated a candidate must be                                    |
| `BLUR_RED`, `SHARP_GREEN`, `SHARP_GREEN_HOLD` | `12`, `35`, `25`     | sharpness thresholds for red / green, and the lower threshold to stay green              |
| `LOST_FRAMES_TOLERANCE`                       | `5`                  | frames the last sheet is kept when detection briefly loses it                            |

In `main.py`, `CAMERA_INDEX` selects the webcam and `BURST_WINDOW_S` sets the time window the saved frame is chosen from.

## Tests

```
python test_document_dec.py
```
