# YOLOE-plus-image-matching branch, blind protocol

The branch accepts only K/M first_marked.png and side.png under blind_pair_nov28_v1/reframed/public. The runner does not use any other scene records, scoring files, annotations, scene construction code, other readers or answers. Source, weights and this protocol are hashed before the first case runs. Thresholds are analyst-selected heuristics, not calibrated. The absolute dimensions below refer to the original 840×672 px. No side point is supplied. Case IDs only select paths and output directories.

## Model and visual prompt

Ultralytics visual-prompt instance segmenter, yoloe-11s-seg.pt, weights from https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg.pt , source page https://docs.ultralytics.com/models/yoloe/ . Upstream release metadata https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0 . The downloaded bytes match the GitHub release asset's SHA-256 8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3 (27,803,986 bytes). Ultralytics Python target 8.4.14. The general-purpose model has no buckled-rebar or straight-rebar output class or task-specific training here. No Turkish study weights and no fine-tuning. 

Use saturated yellow ring in reference only, detect by circular angular coverage and hollow interior. Remove yellow annotation from reference by inpainting and exclude surrounding SIFT keypoints and patch samples. Crop is not applied to target. Encode a 24×104 px vertical neutral box at ring center on the cleaned reference as class 0. Device 0, 832 image size, confidence 0.015, IoU 0.60, max 50 and full-size masks. Record every emitted candidate with score and box, including if matching fails.

## Physical point

SIFT descriptors from the two images, bidirectional 0.8 ratio test, mutual pairs with duplicate orientations collapsed. Fit RANSAC local affine at radius 120 px around marked ref point with 3.5 px residual tolerance. Five inliers, 40% support, singular values 0.40–2.5, positive determinant, median error ≤2.5 px, closest ≤32 px, at least one match within 14×35 px half-widths, signed distance to inlier convex hull ≥−6 px, and a projected point inside frame. Affine-warped real grayscale 17×29 patch around the point, excluding annotation, must have ≥75 pixels, standard deviations ≥4 and NCC ≥0.55. These checks test the local neighbourhood and cannot guarantee exact 3D identity.

One side YOLO mask must uniquely contain the prediction within 3 px, confidence ≥0.05. Require a contiguous row run 3–42 px wide, its center within 22 px of projected P; must trace ≥10 rows both ways and ≥30 total within ±22 rows. Multiple comparable adjacent runs return ambiguity. SIFT does not replace YOLO under any circumstances. Only successful joint identity returns visible and x=1000*px/840, y=1000*py/672. All other states yield uncertain/null and unresolved; there is no visibility-negative detector. The raw score-agnostic SIFT proposal is logged independently.

## Shape

On the assigned mask only, center each contiguous horizontal run along both directions from P. Width 3–42 px, ≤5 px drift per row plus missing gap allowance, ≤5 missing rows and no ambiguous branch. Find a conservative proxy for ties by two Hough segments crossing that centerline with length ≥45, slope ≤0.55, separation 3–16 px, slope difference ≤0.08, overlap ≥35 px. Use nearest bracketing ties within 15–200 px from P, minimum overall span 40 px and ≥85% mask coverage. This is an image-space geometric proxy for transverse ties and visible curvature. Determine 90th percentile of absolute perpendicular distance from smoothed centerline to bracketing chord. Bent if distance ≥max(4 px, 6% chord, 45% median bar width). Straight if distance ≤max(2 px, 2.2% chord) and ≤35% median bar width. Intermediate or insufficient evidence is unresolved. No centerline classification on unassigned tracks. Source fully specifies sampling and files.

Formal run once in K/M order, raw submission and diagnostics before access to grading. Fix execution incompatibilities only with a documented record; no image-based tuning.
