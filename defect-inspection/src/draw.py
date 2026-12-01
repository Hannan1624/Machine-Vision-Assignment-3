"""Pictures for the GUI and for `--inspect`: one image per pipeline step, and the result view."""
import cv2
import numpy as np


def hex_to_bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


CLASS_HEX = {"scratch": "#3d8bff", "crack": "#ff8c1a", "missing": "#b06cff", "bent": "#ff6fb5",
             "melt": "#ffb020", "combined": "#e8eef5", "noise": "#7b8794"}
CLASS_BGR = {k: hex_to_bgr(v) for k, v in CLASS_HEX.items()}
GT_BGR = hex_to_bgr("#2ecc71")
BOX_BGR = hex_to_bgr("#ffd23f")
PASS_BGR, FAIL_BGR = hex_to_bgr("#2ecc71"), hex_to_bgr("#ff4d5a")
MISSING_EDGE_BGR, EXTRA_EDGE_BGR = (0, 0, 255), (255, 255, 0)     # red, cyan
PC_BGR = hex_to_bgr("#2ee6d6")                                       # PatchCore regions (turquoise)

STEPS = [
    ("Grayscale", "Step 1: convert to grey and resize to 512x512."),
    ("Contrast", "Step 2: contrast stretch (1st to 99th percentile)."),
    ("Median", "Step 3: 3x3 median filter to remove noise."),
    ("Align", "Step 4: SIFT + RANSAC align the photo to the golden template (cyan = template edges)."),
    ("Subtract", "Step 5: difference from the golden template. Bright = different. Turquoise = PatchCore region. "
                 "Boxes = presence check (green ok, yellow changed, red missing/bent)."),
    ("Threshold", "Step 6: threshold |I - mean| > k*std, OR'd with the PatchCore mask."),
    ("Clean", "Step 7: opening, closing, small blobs removed."),
    ("Measure", "Step 8: length, width and area of each blob in mm."),
    ("Name", "Step 9: SVM names each blob (grey dashed = noise)."),
    ("Verdict", "Step 10: compare with the spec. Any reject = FAIL."),
]

# same 10 steps for the part-based method (transistor, src/parts.py)
PARTS_STEPS = [
    ("Grayscale", "Step 1: grey image (not used by the part-based method, it uses colour)."),
    ("Contrast", "Step 2: contrast stretch (not used here)."),
    ("Median", "Step 3: median filter (not used here)."),
    ("Align", "Step 4: no alignment, the part is measured where it is."),
    ("Subtract", "Step 5: template difference from v0. The board moves, so all the holes light up."),
    ("Foreground", "Step 6: Lab chroma < 10 = transistor. 61x61 opening keeps the body, leads are added back."),
    ("Check parts", "Step 7: body and lead measurements compared with the good-part ranges. White = failed."),
    ("Measure", "Step 8: failed regions measured in mm (body = 4.8 mm wide)."),
    ("Name", "Step 9: rules: body moved -> misplaced, surface/outline -> damaged case, "
             "short lead -> cut lead, other lead change -> bent lead."),
    ("Verdict", "Step 10: compare with the spec. Any reject = FAIL."),
]


def gray3(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def dashed_rect(img, p1, p2, color, thickness=2, dash=7):
    (x1, y1), (x2, y2) = p1, p2
    for (xa, ya, xb, yb) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = int(np.hypot(xb - xa, yb - ya))
        for s in range(0, max(length, 1), dash * 2):
            e = min(s + dash, length)
            t0, t1 = s / max(length, 1), e / max(length, 1)
            cv2.line(img, (int(xa + (xb - xa) * t0), int(ya + (yb - ya) * t0)),
                     (int(xa + (xb - xa) * t1), int(ya + (yb - ya) * t1)), color, thickness, cv2.LINE_AA)


def label(img, text, x, y, color, scale=0.45):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = int(np.clip(x, 0, img.shape[1] - tw - 6))
    y = int(np.clip(y, th + 6, img.shape[0] - 2))
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (20, 20, 20) if lum > 150 else (255, 255, 255), 1, cv2.LINE_AA)


def size_text(b):
    """Defect size for labels: length x width in mm (length = longest side of the blob)."""
    return f"{b['length_mm']:.1f}x{b['width_mm']:.1f}mm"


def _box(b, pad=3):
    r0, c0, r1, c1 = b["bbox"]
    return (c0 - pad, r0 - pad), (c1 + pad, r1 + pad)


def banner(img, verdict):
    col = PASS_BGR if verdict == "PASS" else FAIL_BGR
    h, w = img.shape[:2]
    cv2.rectangle(img, (w // 2 - 70, h - 44), (w // 2 + 70, h - 8), col, -1)
    cv2.putText(img, verdict, (w // 2 - 42, h - 16), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)


def render_step(res, step):
    """Image for step 1..10."""
    s = res["stages"]
    if step == 1:
        return gray3(s["gray"])
    if step == 2:
        return gray3(s["equalized"])
    if step == 3:
        return gray3(s["median"])
    if step == 4:
        img = gray3(s["aligned"])
        edges = cv2.Canny(s["template"], 60, 160)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        img[edges > 0] = (255, 220, 0)
        a = res["align"]
        if res.get("part_based"):              # part-based method: the photo is used as taken, no alignment
            label(img, "no alignment (part-based)", 6, 22, (255, 220, 0))
            return img
        status = "OK" if a["ok"] else "FAILED"
        label(img, f"rotated {a['rotation_deg']:+.1f} deg | {a['inliers']} pairs agree | {status}",
              6, 22, (255, 220, 0) if a["ok"] else FAIL_BGR)
        return img
    if step == 5:
        d = np.clip(s["diff"] * (255.0 / 80.0), 0, 255).astype(np.uint8)
        img = cv2.applyColorMap(d, cv2.COLORMAP_INFERNO)
        if s.get("edge_missing") is not None:
            img[s["edge_extra"]] = EXTRA_EDGE_BGR
            img[s["edge_missing"]] = MISSING_EDGE_BGR
            label(img, f"edges: missing {int(s['edge_missing'].sum())} px (red) | "
                       f"extra {int(s['edge_extra'].sum())} px (cyan)", 6, 22, (255, 255, 255))
        if s.get("pc_map") is not None and s.get("pc_threshold") is not None:   # step 5b: PatchCore regions
            pm = (s["pc_map"] > s["pc_threshold"]).astype(np.uint8)
            cnt, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnt, -1, PC_BGR, 2, cv2.LINE_AA)
        for c in s.get("presence") or []:                    # step 5c: component boxes
            x0, y0, x1, y1 = c["box"]
            col = FAIL_BGR if c.get("label") else (BOX_BGR if c["missing"] else PASS_BGR)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2 if c["missing"] else 1, cv2.LINE_AA)
            if c["missing"]:
                text = c["label"].upper() if c.get("label") else "changed"
                label(img, f"{c['name']} {text} ({c['score']:.2f})", x0, y0 - 2, col, 0.4)
        return img
    if step == 6:
        return gray3(s["threshold"])
    if step == 7:
        return gray3(s["cleaned"])
    if step == 8:
        img = gray3((s["cleaned"] * 0.85).astype(np.uint8))
        for i, b in enumerate(res["candidates"], 1):
            p1, p2 = _box(b)
            cv2.rectangle(img, p1, p2, BOX_BGR, 1, cv2.LINE_AA)
            label(img, f"#{i} {size_text(b)}", p1[0], p1[1] - 2, BOX_BGR, 0.4)
        return img
    if step == 9:
        img = res["color_aligned"].copy()
        for b in res["candidates"]:
            p1, p2 = _box(b)
            col = CLASS_BGR.get(b["name"], (255, 255, 255))
            if b["name"] == "noise":
                dashed_rect(img, p1, p2, col, 1, 4)
            else:
                cv2.rectangle(img, p1, p2, col, 2, cv2.LINE_AA)
                label(img, f"{b['name']} {b['confidence'] * 100:.0f}% {size_text(b)}", p1[0], p1[1] - 2, col)
        return img
    img = res["color_aligned"].copy()
    for b in res["defects"]:
        p1, p2 = _box(b)
        col = CLASS_BGR.get(b["name"], (255, 255, 255))
        cv2.rectangle(img, p1, p2, col, 2, cv2.LINE_AA)
        label(img, f"{b['name']} {size_text(b)} {b['result']}", p1[0], p1[1] - 2, col)
    banner(img, res["verdict"])
    return img


def render_result(res, score=None):
    """Answer key (solid green) vs our result (dashed, coloured by defect type)."""
    img = res["color_aligned"].copy() if "color_aligned" in res else gray3(res["stages"]["aligned"])
    if score is not None:
        for g in score["gts"]:
            p1, p2 = _box(g, 1)
            cv2.rectangle(img, p1, p2, GT_BGR, 2, cv2.LINE_AA)
    for b in res["defects"]:
        p1, p2 = _box(b, 5)
        col = CLASS_BGR.get(b["name"], (255, 255, 255))
        dashed_rect(img, p1, p2, col, 2, 6)
        label(img, f"{b['name']} {size_text(b)}", p1[0], p1[1] - 2, col)
    return img
