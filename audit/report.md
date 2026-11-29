# E-METRIX Dataset Audit

Read-only ZIP audit completed: 2026-11-29 00.15.26 +05:30. Source: `C:\Dev\projects\cv-ml\resources\eWaste PCBs Classification.v1i.yolo26.zip`. No archive members were changed.

## Summary

- Images: 275 (train 243, valid 22, test 10).
- Classes declared: 45. Valid annotation rows counted: 11582 (boxes and polygon segments treated as instances).
- Annotation formats are mixed: 8907 rows have 5-value bounding boxes and 2675 use polygon segmentation coordinates. 1 label file is empty. No other malformed rows, invalid coordinates, missing pairs, or unreadable images were found.
- Readable images: 275/275. Formats: JPG 275. Distinct resolutions: 512x512.
- Unusual aspect ratio (<0.5 or >2.0): 0.
- Cross-split exact duplicates and dHash near-duplicate candidates (Hamming distance <=4): 0. This is a practical screen, not proof that visually similar crops are absent.

## Readiness assessment

Not ready for the stated YOLO object detection setup until annotation format is resolved. The ZIP mixes five-value detection boxes (class, center x/y, width, height) with segmentation polygons (class followed by coordinate pairs). Choose whether the project should train segmentation, or create a separate derived detection dataset with polygon bounds; keep the source ZIP unchanged and validate the derived labels before training.

The empty label file can represent a true negative/background image; visually verify it rather than treating it automatically as an error. Validation (22 images) and test (10 images) are small for reliable performance estimates.

## Classes with scarce image coverage

- High power transformers: 3 images, 6 annotations.
- Fan: 3 images, 3 annotations.
- Contact Pads: 3 images, 6 annotations.
- MELF Resistors: 6 images, 372 annotations.
- LED: 6 images, 6 annotations.
- Relay: 8 images, 74 annotations.

## Class distribution

| ID | Class | Annotation rows | Images with class |
|---:|---|---:|---:|
| 0 | ATX Port | 116 | 74 |
| 1 | Air Core Inductor | 25 | 13 |
| 2 | Aluminium Capacitor | 879 | 69 |
| 3 | Bobbin inductor | 16 | 12 |
| 4 | Buzzer | 40 | 40 |
| 5 | CMOS Battery | 73 | 70 |
| 6 | CPU Slot | 90 | 90 |
| 7 | Ceramic capacitor | 87 | 16 |
| 8 | Chip Inductor | 179 | 66 |
| 9 | Clock Oscillator | 308 | 154 |
| 10 | Connector | 21 | 14 |
| 11 | Contact Pads | 6 | 3 |
| 12 | DIP Switch | 29 | 26 |
| 13 | Diode | 89 | 35 |
| 14 | Electrolytic Capacitor | 2121 | 155 |
| 15 | Expansion Port | 571 | 102 |
| 16 | Fan | 3 | 3 |
| 17 | Ferrite Core Inductor | 41 | 37 |
| 18 | Fuse | 41 | 17 |
| 19 | Heat Sink | 199 | 100 |
| 20 | High frequency transformer | 123 | 18 |
| 21 | High power transformers | 6 | 3 |
| 22 | IC | 2093 | 210 |
| 23 | ISA Slot | 100 | 30 |
| 24 | LAN Port | 102 | 63 |
| 25 | LED | 6 | 6 |
| 26 | MELF Resistors | 372 | 6 |
| 27 | MOSFET | 662 | 121 |
| 28 | Pin Header | 1016 | 149 |
| 29 | Polymer Capacitor | 80 | 29 |
| 30 | Potentiometer | 53 | 25 |
| 31 | RAM Slot | 236 | 80 |
| 32 | RCA Connector | 47 | 18 |
| 33 | RCA port | 142 | 18 |
| 34 | Relay | 74 | 8 |
| 35 | Resistor | 384 | 37 |
| 36 | SIMM Slot | 94 | 21 |
| 37 | Tantalum Capacitor | 285 | 22 |
| 38 | Toroidal inductor | 320 | 112 |
| 39 | Transformer | 37 | 23 |
| 40 | Transistor | 94 | 40 |
| 41 | USB port | 99 | 67 |
| 42 | VGA Port | 26 | 26 |
| 43 | VGA connector | 76 | 59 |
| 44 | Zener Diode | 121 | 15 |

## Visual samples

Annotated copies: `visual_samples/` (12 selected across train, validation, and test); see `sample_index.csv` for source split and overlaid classes. Dense scenes can make labels overlap visually. Original images in ZIP were not altered.
