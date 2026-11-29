# Mixed Annotation Overlap Audit

Read-only analysis of 82 mixed images. Polygon vertices were converted to temporary enclosing boxes in memory; no source files or annotations were changed.

## Summary

- Box/polygon pairs compared and recorded: 38318; 808 had positive-area overlap.
- IoU > 0.5: 3 (3 same class; 0 different classes).
- IoU > 0.75: 3 (3 same class; 0 different classes).
- Images with at least one pair above 0.5: 3.

High IoU means the rectangles cover much of the same area; it is only a duplicate candidate. It can also occur when separate objects are close or a polygon's enclosing rectangle includes nearby material. No labels were removed or merged.

See `overlap_pairs.csv` for pair details and `suspicious_examples/` for visual examples. Blue outlines show existing boxes; orange outlines show polygon-derived boxes.
