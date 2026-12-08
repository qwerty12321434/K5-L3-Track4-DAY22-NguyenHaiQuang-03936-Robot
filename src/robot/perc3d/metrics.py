"""Depth metrics (KITTI / monodepth2 protocol) and least-squares scale/shift alignment.

Same definitions as the Track 4 robot simulator `track4-sim-resources`
(labs/car_data/depth.py and labs/leg_g1/depth_metrics.py).
"""
import numpy as np

MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0


def valid_mask(gt, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    gt = np.asarray(gt, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)


def depth_metrics(pred, gt, median_scaling=True, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Compare a predicted depth map with ground truth on valid GT pixels.

    Valid GT pixel: finite and min_depth < gt < max_depth (0 or NaN = no GT).
    Steps (monodepth2): clip pred to >= min_depth; if median_scaling, multiply pred by
    scale = median(gt) / median(pred); clip pred to [min_depth, max_depth] AFTER scaling.
    Returns abs_rel, sq_rel, rmse, delta1, delta2, delta3 (ratio max(p/g, g/p) < 1.25**k),
    scale (1.0 when median_scaling is False) and pixels (number of valid pixels).
    Raises ValueError for shape mismatch, no valid pixel, or non-finite pred on a valid pixel.
    """
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)

    # 1. Check shape
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    # Get valid ground-truth pixels
    mask = valid_mask(gt, min_depth, max_depth)

    if not np.any(mask):
        raise ValueError("No valid ground-truth pixels")

    p = pred[mask]
    g = gt[mask]

    if not np.all(np.isfinite(p)):
        raise ValueError("Prediction contains non-finite values")

    # 2. Clip prediction from below
    p = np.maximum(p, min_depth)

    # Median scaling
    if median_scaling:
        scale = np.median(g) / np.median(p)
        p = p * scale
    else:
        scale = 1.0

    # Clip after scaling
    p = np.clip(p, min_depth, max_depth)

    # 3. Calculate depth errors
    err = p - g

    abs_rel = np.mean(np.abs(err) / g)
    sq_rel = np.mean(err ** 2 / g)
    rmse = np.sqrt(np.mean(err ** 2))

    # Calculate delta metrics
    ratio = np.maximum(p / g, g / p)

    delta1 = np.mean(ratio < 1.25 ** 1)
    delta2 = np.mean(ratio < 1.25 ** 2)
    delta3 = np.mean(ratio < 1.25 ** 3)

    return {
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "delta1": delta1,
        "delta2": delta2,
        "delta3": delta3,
        "scale": scale,
        "pixels": int(len(p))
    }


def fit_scale_shift(pred, gt, space="depth", min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Least-squares scale s and shift t on valid GT pixels, then return the aligned DEPTH map.

    space='depth':     minimise sum (s * pred + t - gt)^2;       aligned = s * pred + t
    space='disparity': minimise sum (s * pred + t - 1 / gt)^2;   aligned = 1 / (s * pred + t)
    (pred is then an affine-invariant inverse depth, the output of relative models such as
    MiDaS / Depth Anything V2 relative.)
    Aligned depth is clipped to [min_depth, max_depth] (disparity to [1/max_depth, 1/min_depth]).
    Returns (aligned, s, t). If pred is constant on valid pixels, s = 1 and t = mean(target - pred).
    Raises ValueError for an unknown space or no valid pixel.
    """
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)

    # Check shape
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    # Check alignment space
    if space not in ("depth", "disparity"):
        raise ValueError("space must be 'depth' or 'disparity'")

    # 1. Get valid GT pixels
    mask = valid_mask(gt, min_depth, max_depth)

    if not np.any(mask):
        raise ValueError("No valid ground-truth pixels")

    x = pred[mask]

    if not np.all(np.isfinite(x)):
        raise ValueError("Prediction contains non-finite values on valid pixels")

    if space == "depth":
        y = gt[mask]
    else:
        y = 1.0 / gt[mask]

    # 2. Fit s*x + t = y
    if np.all(x == x[0]):
        # Constant prediction: use the specified convention
        s = 1.0
        t = np.mean(y - x)
    else:
        A = np.column_stack((x, np.ones_like(x)))

        solution, _, _, _ = np.linalg.lstsq(A, y, rcond=None)

        s, t = solution

    # 3. Apply transformation to the entire prediction
    aligned = s * pred + t

    if space == "depth":
        aligned = np.clip(aligned, min_depth, max_depth)

    else:
        aligned = np.clip(
            aligned,
            1.0 / max_depth,
            1.0 / min_depth
        )

        aligned = 1.0 / aligned

    return aligned, float(s), float(t)


def evaluate_all(pred, gt, kind):
    """Score one prediction with every alignment rule (provided).

    kind='depth' (metric or depth-like output) or 'disparity' (relative inverse depth).
    A disparity output is first inverted (1 / pred) for the 'none' and 'median' rows.
    """
    if kind not in ("depth", "disparity"):
        raise ValueError("kind must be 'depth' or 'disparity'")
    pred = np.asarray(pred, float)
    inverted = 1 / np.clip(pred, 1e-6, None)
    as_depth = inverted if kind == "disparity" else pred
    as_disparity = pred if kind == "disparity" else inverted
    rows = {"none": depth_metrics(as_depth, gt, median_scaling=False),
            "median": depth_metrics(as_depth, gt, median_scaling=True)}
    for space, source in (("depth", as_depth), ("disparity", as_disparity)):
        aligned, scale, shift = fit_scale_shift(source, gt, space)
        row = depth_metrics(aligned, gt, median_scaling=False)
        row.update(scale=scale, shift=shift)
        rows[f"lsq_{space}"] = row
    return rows


def xyz_error(pred, gt, K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """3D Euclidean error (metres) between the points back-projected from pred and from gt.

    Both points of pixel (v, u) lie on the same ray r = ((u - cx) / fx, (v - cy) / fy, 1), so
    |P_pred - P_gt| = |pred - gt| * ||r||. Scored on valid GT pixels (see valid_mask) where pred is
    finite. Returns {"xyz_median_m", "xyz_p95_m", "pixels"}; raises ValueError for a shape
    mismatch or when no pixel can be scored.
    """
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)

    # 1. Check shape
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    # Keep valid GT pixels and finite predictions
    mask = valid_mask(gt, min_depth, max_depth) & np.isfinite(pred)

    if not np.any(mask):
        raise ValueError("No valid pixels for XYZ error")

    # Get row and column indices
    v, u = np.nonzero(mask)

    p = pred[mask]
    g = gt[mask]

    # 2. Calculate ray length
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    ray_length = np.sqrt(
        ((u - cx) / fx) ** 2 +
        ((v - cy) / fy) ** 2 +
        1.0
    )

    # Calculate 3D Euclidean error
    xyz_errors = np.abs(p - g) * ray_length

    # 3. Calculate statistics
    return {
        "xyz_median_m": float(np.median(xyz_errors)),
        "xyz_p95_m": float(np.percentile(xyz_errors, 95)),
        "pixels": int(len(xyz_errors))
    }
