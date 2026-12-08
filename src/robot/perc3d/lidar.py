"""LiDAR ground removal (seeded RANSAC + SVD refit), DBSCAN clusters, boxes and BEV evaluation.

Boxes are [x, y, z, length, width, height, yaw] in metres, z up, centre of the box.
Algorithms and metric definitions follow the Track 4 robot simulator `track4-sim-resources`
(labs/car_data/lidar_ground.py and geometry.py); DBSCAN is vectorised here so the sweep stays fast.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def ground_plane(points, seed=0, threshold=0.15, iterations=100, max_tilt=0.35):
    """Fit the ground plane n . p + d = 0 (n unit, n_z > 0) with seeded RANSAC, then refine by SVD.

    points: (N, 3) or (N, >=3), only x, y, z are used. Each iteration samples 3 distinct points
    with np.random.default_rng(seed), skips degenerate triples and planes tilted more than max_tilt
    radians from horizontal (|n_z| < cos(max_tilt)), and counts inliers |n . p + d| <= threshold.
    Keep the plane with the most inliers (first one wins ties). Refit with SVD on the best inliers
    (normal = last right-singular vector, flipped so n_z >= 0); accept the refit only if it still
    respects max_tilt, and then recompute the inlier mask.
    Returns (plane [nx, ny, nz, d], ground_mask (N,) bool).
    Raises ValueError for < 3 finite points, bad settings, or when no valid plane was found.
    """
    points = np.asarray(points, dtype=float)

    # 1. Validate input
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have at least 3 columns (XYZ)")

    if (not np.isfinite(threshold) or threshold <= 0 or
        not isinstance(iterations, (int, np.integer)) or iterations <= 0 or
        not np.isfinite(max_tilt) or not 0 <= max_tilt < np.pi / 2):
        raise ValueError("invalid RANSAC parameters")

    xyz = points[:, :3]

    # Preserve original point indices
    finite_mask = np.all(np.isfinite(xyz), axis=1)
    finite_points = xyz[finite_mask]

    if len(finite_points) < 3:
        raise ValueError("At least 3 finite points are required")

    # 2. Initialize random generator
    rng = np.random.default_rng(seed)
    min_nz = np.cos(max_tilt)

    best_plane = None
    best_mask = None
    best_count = 0

    # RANSAC iterations
    for _ in range(iterations):

        # Select 3 distinct points
        indices = rng.choice(len(finite_points), size=3, replace=False)
        p0, p1, p2 = finite_points[indices]

        # Calculate normal using cross product
        n = np.cross(p1 - p0, p2 - p0)

        norm = np.linalg.norm(n)

        # Skip degenerate planes
        if norm < 1e-10:
            continue

        n = n / norm

        # Orient normal upwards
        if n[2] < 0:
            n = -n

        # Reject planes with excessive tilt
        if n[2] < min_nz:
            continue

        # Calculate plane offset
        d = -np.dot(n, p0)

        # Calculate inliers
        distances = np.abs(finite_points @ n + d)
        inliers = distances <= threshold

        count = np.count_nonzero(inliers)

        # Keep the first candidate when counts are tied
        if count > best_count:
            best_count = count
            best_plane = np.append(n, d)
            best_mask = inliers.copy()

    if best_plane is None:
        raise ValueError("No valid ground plane found")

    # 3. Refine plane using SVD
    inlier_points = finite_points[best_mask]

    center = np.mean(inlier_points, axis=0)
    centered = inlier_points - center

    _, _, vh = np.linalg.svd(centered, full_matrices=False)

    n_refined = vh[-1]

    # Orient normal upwards
    if n_refined[2] < 0:
        n_refined = -n_refined

    n_refined = n_refined / np.linalg.norm(n_refined)
    d_refined = -np.dot(n_refined, center)

    # Accept refinement only if tilt is valid
    if n_refined[2] >= min_nz:
        best_plane = np.append(n_refined, d_refined)

        distances = np.abs(finite_points @ n_refined + d_refined)
        best_mask = distances <= threshold

    # 4. Restore mask to original input size and order
    ground_mask = np.zeros(len(points), dtype=bool)
    ground_mask[np.flatnonzero(finite_mask)] = best_mask

    return best_plane, ground_mask


def dbscan(points, eps=0.6, min_points=5):
    """DBSCAN labels (-1 = noise). Provided.

    Core point: at least min_points neighbours within eps (itself included). Clusters are the
    connected components of core points; a border point joins the cluster of one core neighbour.
    Cluster ids are numbered by their first point, so the result is deterministic.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    if eps <= 0 or min_points < 1:
        raise ValueError("invalid clustering settings")
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=int)
    tree = cKDTree(points)
    pairs = tree.query_pairs(eps, output_type="ndarray")
    counts = np.bincount(pairs.ravel(), minlength=n) + 1
    core = counts >= min_points
    labels = np.full(n, -1)
    both = core[pairs[:, 0]] & core[pairs[:, 1]]
    cp = pairs[both]
    graph = coo_matrix((np.ones(len(cp)), (cp[:, 0], cp[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    core_idx = np.nonzero(core)[0]
    # renumber components in order of first core point
    _, first = np.unique(comp[core_idx], return_index=True)
    order = np.argsort(first)
    remap = np.full(comp.max() + 1, -1)
    remap[np.unique(comp[core_idx])[order]] = np.arange(len(order))
    labels[core_idx] = remap[comp[core_idx]]
    # border points: take the label of the first core neighbour
    for i, j in ((0, 1), (1, 0)):
        sel = core[pairs[:, i]] & ~core[pairs[:, j]]
        border, src = pairs[sel, j], pairs[sel, i]
        if len(border):
            ordering = np.lexsort((src, border))
            border, src = border[ordering], src[ordering]
            unset = labels[border] == -1
            first_of = np.r_[True, border[1:] != border[:-1]] & unset
            labels[border[first_of]] = labels[src[first_of]]
    return labels


def cluster_boxes(points, labels):
    """One axis-aligned box per DBSCAN cluster (label -1 = noise is ignored).

    For cluster points with min corner lo and max corner hi (x, y, z):
    box = [centre_x, centre_y, centre_z, hi_x - lo_x, hi_y - lo_y, hi_z - lo_z, 0.0].
    Boxes are ordered by increasing label; returns a list of 7-float lists.
    """
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have at least 3 columns")

    if labels.ndim != 1 or len(labels) != len(points):
        raise ValueError("labels must have the same length as points")

    boxes = []

    # 1. Get cluster labels, sorted and excluding noise (-1)
    cluster_ids = np.unique(labels[labels != -1])

    # 2. Process each cluster
    for cluster_id in cluster_ids:

        cluster_points = points[labels == cluster_id, :3]

        # Get minimum and maximum XYZ
        lo = np.min(cluster_points, axis=0)
        hi = np.max(cluster_points, axis=0)

        # Calculate center and dimensions
        center = (lo + hi) / 2.0
        size = hi - lo

        cx, cy, cz = center
        length, width, height = size

        yaw = 0.0

        # Create bounding box
        box = [
            float(cx),
            float(cy),
            float(cz),
            float(length),
            float(width),
            float(height),
            yaw
        ]

        boxes.append(box)

    return boxes


def match(scores, threshold):
    """One-to-one matching: maximum number of pairs with score >= threshold, then maximum score.
    Provided (Hungarian algorithm). scores is (n_truth, n_pred); returns [(truth_i, pred_j)]."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return []
    valid = scores >= threshold
    bonus = min(scores.shape) + 1
    rows, cols = linear_sum_assignment(-(valid * bonus + np.where(valid, scores, 0)))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]


def _corners(box):
    x, y, _, length, width, _, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length / 2, width / 2]
    return local @ np.array([[c, s], [-s, c]]) + [x, y]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _clip(subject, clip):
    """Convex CCW polygon intersection (Sutherland-Hodgman)."""
    output = list(np.asarray(subject, float))
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        incoming, output = output, []
        if not incoming:
            break
        prev = incoming[-1]
        prev_side = _cross(b - a, prev - a)
        for point in incoming:
            side = _cross(b - a, point - a)
            if (side >= 0) != (prev_side >= 0):
                output.append(prev + (point - prev) * prev_side / (prev_side - side))
            if side >= 0:
                output.append(point)
            prev, prev_side = point, side
    return np.asarray(output).reshape(-1, 2)


def _area(poly):
    if len(poly) < 3:
        return 0.0
    return float(abs(sum(_cross(a, b) for a, b in zip(poly, np.roll(poly, -1, axis=0)))) / 2)


def bev_iou(a, b):
    """Bird's-eye-view IoU of two (possibly rotated) boxes. Provided."""
    if min(*a[3:5], *b[3:5]) <= 0:
        return 0.0
    # quick reject: circumscribed circles do not touch
    if np.hypot(a[0] - b[0], a[1] - b[1]) > (np.hypot(a[3], a[4]) + np.hypot(b[3], b[4])) / 2:
        return 0.0
    inter = _area(_clip(_corners(a), _corners(b)))
    return float(np.clip(inter / (a[3] * a[4] + b[3] * b[4] - inter), 0, 1))


def evaluate_boxes(pred, truth, iou_threshold=0.3):
    """Class-agnostic BEV evaluation of predicted boxes against ground-truth boxes.

    Build the (n_truth, n_pred) matrix of bev_iou, match one-to-one with match(scores, iou_threshold).
    tp = matched pairs, fp = n_pred - tp, fn = n_truth - tp,
    precision = tp / n_pred (0.0 if no prediction), recall = tp / n_truth (0.0 if no truth).
    Returns dict tp, fp, fn, precision, recall, mean_iou (mean IoU of matched pairs, 0.0 if none).
    """
    n_pred = len(pred)
    n_truth = len(truth)

    # 1. Build IoU matrix (n_truth, n_pred)
    scores = np.zeros((n_truth, n_pred), dtype=float)

    for i in range(n_truth):
        for j in range(n_pred):
            scores[i, j] = bev_iou(truth[i], pred[j])

    # 2. Match boxes using Hungarian algorithm
    pairs = match(scores, iou_threshold)

    tp = len(pairs)

    # 3. Calculate false positives and false negatives
    fp = n_pred - tp
    fn = n_truth - tp

    # 4. Calculate precision and recall
    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_truth if n_truth > 0 else 0.0

    # 5. Calculate mean IoU of matched pairs
    if tp > 0:
        mean_iou = np.mean([
            scores[i, j] for i, j in pairs
        ])
    else:
        mean_iou = 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "mean_iou": float(mean_iou)
    }


def detect(points, seed=0, threshold=0.15, eps=0.6, min_points=5, max_range=40.0, ground="ransac"):
    """Full pipeline (provided): crop to max_range in BEV, remove ground, cluster, box.

    ground='ransac' uses ground_plane (TODO 5); ground='patchwork' uses the optional
    pypatchworkpp package (Patchwork++) and raises RuntimeError if it is not installed.
    Returns dict with plane (or None), ground mask over the cropped points, kept index, boxes.
    """
    points = np.asarray(points, float)
    keep = np.nonzero(np.hypot(points[:, 0], points[:, 1]) <= max_range)[0]
    cropped = points[keep]
    if ground == "patchwork":
        try:
            import pypatchworkpp
        except ImportError as exc:
            raise RuntimeError("--ground patchwork needs the optional package: pip install pypatchworkpp") from exc
        xyzi = np.c_[cropped[:, :3], cropped[:, 3] if cropped.shape[1] > 3 else np.zeros(len(cropped))]
        pp = pypatchworkpp.patchworkpp(pypatchworkpp.Parameters())
        pp.estimateGround(xyzi.astype(np.float32))
        mask = np.zeros(len(cropped), bool)
        mask[np.asarray(pp.getGroundIndices(), int)] = True
        plane = None
    elif ground == "ransac":
        plane, mask = ground_plane(cropped[:, :3], seed, threshold)
        plane = [float(v) for v in plane]
    else:
        raise ValueError("ground must be ransac or patchwork")
    objects = cropped[~mask, :3]
    boxes = cluster_boxes(objects, dbscan(objects, eps, min_points)) if len(objects) else []
    return {"plane": plane, "ground": mask, "keep": keep, "boxes": boxes}
