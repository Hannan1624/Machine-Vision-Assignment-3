"""Comparing our blobs with the answer key (ground-truth masks).

Used for: labelling training blobs, tuning on validation, and scoring the test set.
"""
import cv2
import numpy as np


def _overlap_boxes(a, b, tol):
    ar0, ac0, ar1, ac1 = a["bbox"]
    br0, bc0, br1, bc1 = b["bbox"]
    return not (ar1 + tol <= br0 or br1 + tol <= ar0 or ac1 + tol <= bc0 or bc1 + tol <= ac0)


def iou(a, b, tol=0):
    """Intersection over union of two blobs. Both are grown by `tol` px first,
    so a thin scratch that is 1 px off still counts as overlapping."""
    if not _overlap_boxes(a, b, 2 * tol):
        return 0.0
    r0 = min(a["bbox"][0], b["bbox"][0]) - tol
    c0 = min(a["bbox"][1], b["bbox"][1]) - tol
    r1 = max(a["bbox"][2], b["bbox"][2]) + tol
    c1 = max(a["bbox"][3], b["bbox"][3]) + tol
    A = np.zeros((r1 - r0, c1 - c0), np.uint8)
    B = np.zeros_like(A)
    for blob, canvas in ((a, A), (b, B)):
        br0, bc0, br1, bc1 = blob["bbox"]
        canvas[br0 - r0:br1 - r0, bc0 - c0:bc1 - c0] = blob["crop"]
    if tol > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        A = cv2.dilate(A, k)
        B = cv2.dilate(B, k)
    A = A > 0
    B = B > 0
    union = np.logical_or(A, B).sum()
    return float(np.logical_and(A, B).sum() / union) if union else 0.0


def match(preds, gts, iou_thr, tol):
    """Greedy one-to-one matching by IoU.

    Returns (pairs, unmatched_pred_idx, unmatched_gt_idx) where pairs = [(pred_i, gt_j, iou)].
      pairs              -> caught
      unmatched gts      -> missed
      unmatched preds    -> false alarms
    """
    cand = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            v = iou(p, g, tol)
            if v >= iou_thr:
                cand.append((v, i, j))
    cand.sort(reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for v, i, j in cand:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j, v))
    return (pairs,
            [i for i in range(len(preds)) if i not in used_p],
            [j for j in range(len(gts)) if j not in used_g])


def _covered(a, b, tol):
    """Number of b's pixels that lie under a (a grown by tol px)."""
    if not _overlap_boxes(a, b, 2 * tol):
        return 0
    r0 = min(a["bbox"][0], b["bbox"][0]) - tol
    c0 = min(a["bbox"][1], b["bbox"][1]) - tol
    r1 = max(a["bbox"][2], b["bbox"][2]) + tol
    c1 = max(a["bbox"][3], b["bbox"][3]) + tol
    A = np.zeros((r1 - r0, c1 - c0), np.uint8)
    B = np.zeros_like(A)
    for blob, canvas in ((a, A), (b, B)):
        br0, bc0, br1, bc1 = blob["bbox"]
        canvas[br0 - r0:br1 - r0, bc0 - c0:bc1 - c0] = blob["crop"]
    if tol > 0:
        A = cv2.dilate(A, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1)))
    return int(((A > 0) & (B > 0)).sum())


def match_coverage(preds, gts, cover, tol):
    """Coverage rule (like the per-region overlap used in the MVTec AD / VisA papers).

    A real defect is CAUGHT when at least `cover` of its pixels lie under our blobs (all blobs together),
    so one blob over three neighbouring melt spots catches all three, and a blob that found only the
    core of a defect still counts. A blob is a FALSE ALARM when it neither covers `cover` of some real
    defect nor has `cover` of its own pixels on one.
    Returns (pairs, unmatched_pred_idx, unmatched_gt_idx) like match(); a pair links each caught defect
    to the blob covering most of it (one blob can be paired with several defects).
    """
    if not preds or not gts:
        return [], list(range(len(preds))), list(range(len(gts)))
    hit = np.array([[_covered(p, g, tol) for g in gts] for p in preds], float)        # preds x gts
    g_area = np.array([max(int(g["crop"].sum()), 1) for g in gts], float)
    p_area = np.array([max(int(p["crop"].sum()), 1) for p in preds], float)
    on_gt = np.array([[_covered(g, p, tol) for g in gts] for p in preds], float)      # pred px on each gt
    caught = hit.sum(0) >= cover * g_area
    pairs = [(int(hit[:, j].argmax()), j, float(hit[:, j].sum() / g_area[j])) for j in np.flatnonzero(caught)]
    useful = (hit >= cover * g_area[None]).any(1) | (on_gt.max(1) >= cover * p_area)
    useful |= np.isin(np.arange(len(preds)), [i for i, _, _ in pairs])
    return (pairs, [i for i in range(len(preds)) if not useful[i]],
            [j for j in range(len(gts)) if not caught[j]])


def match_cfg(preds, gts, m):
    """Score with the rule chosen in config.yaml (match.rule: iou | coverage)."""
    if m.get("rule", "iou") == "coverage":
        return match_coverage(preds, gts, m.get("cover_fraction", 0.3), m["tolerance_px"])
    return match(preds, gts, m["iou_threshold"], m["tolerance_px"])


def overlap_fraction(blob, gt_mask, tol):
    """Fraction of the blob's pixels that sit on the (slightly grown) answer key."""
    r0, c0, r1, c1 = blob["bbox"]
    g = gt_mask.astype(np.uint8)
    if tol > 0:
        pad = tol
        rr0, cc0 = max(r0 - pad, 0), max(c0 - pad, 0)
        rr1, cc1 = min(r1 + pad, g.shape[0]), min(c1 + pad, g.shape[1])
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        gd = cv2.dilate(g[rr0:rr1, cc0:cc1], k)
        g_crop = gd[r0 - rr0:r1 - rr0, c0 - cc0:c1 - cc0]
    else:
        g_crop = g[r0:r1, c0:c1]
    px = blob["crop"]
    n = px.sum()
    return float((g_crop[px] > 0).sum() / n) if n else 0.0
