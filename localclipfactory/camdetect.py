"""Facecam detection worker.  Run as:  python -m localclipfactory.camdetect --src VIDEO --ffmpeg EXE --out FILE.json ...

Needs numpy and OpenCV (installed on demand into tools/pylibs). It runs in its own process so the ~100 MB OpenCV
needs are freed as soon as detection finishes. The analysis itself (`analyse`) is pure numpy and takes face boxes as
input, so it can be tested without OpenCV.

Method: sample frames across the video, find faces in each, and look for a face that stays at the same place
(a streamer's webcam overlay is static; faces inside the game move). The overlay rectangle is then found from the
temporal *median* image, in which moving game content disappears and the overlay's border remains: for each side we take
the nearest line that is a strong edge along most of its length (or the frame border). If that fails we fall back to
an expanded face box. Everything is returned in coordinates relative to the frame (0..1)."""
import argparse
import json
import subprocess
import sys

P = {"min_hit_rate": 0.3, "min_hits": 3, "max_spread": 0.04, "edge_threshold": 14.0, "persistence": 0.7,
     "talking_min_hit": 0.6, "talking_min_width": 0.12, "full_frame_area": 0.55, "full_frame_face_w": 0.30}


# ---------------------------------------------------------------- clustering (numpy)
def cluster_faces(boxes_per_frame, w, params=P):
    import numpy as np
    n = len(boxes_per_frame)
    clusters = []
    for i, boxes in enumerate(boxes_per_frame):
        for (x, y, bw, bh) in boxes:
            cx, cy = x + bw / 2, y + bh / 2
            for c in clusters:
                ref = max(bw, c["bw"])
                if abs(cx - c["cx"]) <= 0.5 * ref and abs(cy - c["cy"]) <= 0.5 * ref and 0.6 <= bw / c["bw"] <= 1.6:
                    c["m"].append((i, x, y, bw, bh)); k = len(c["m"])
                    c["cx"] += (cx - c["cx"]) / k; c["cy"] += (cy - c["cy"]) / k; c["bw"] += (bw - c["bw"]) / k
                    break
            else:
                clusters.append({"cx": cx, "cy": cy, "bw": float(bw), "m": [(i, x, y, bw, bh)]})
    out = []
    for c in clusters:
        arr = np.array(c["m"], dtype=float)
        frames = len(set(arr[:, 0].astype(int)))
        med = np.median(arr[:, 1:], axis=0)
        cxs, cys = arr[:, 1] + arr[:, 3] / 2, arr[:, 2] + arr[:, 4] / 2
        dist = np.hypot(cxs - np.median(cxs), cys - np.median(cys))
        out.append({"box": tuple(float(v) for v in med), "frames": frames, "hit_rate": frames / max(n, 1),
                    "spread": float(np.percentile(dist, 90)) / w})
    return out


# ---------------------------------------------------------------- rectangle search (numpy)
def _guess_rect(face, w, h):
    fx, fy, fw, fh = face
    cw = 3.0 * fw; ch = cw * 0.75
    x0 = fx + fw / 2 - cw / 2; y0 = fy + fh / 2 - 0.45 * ch
    x0 = min(max(0.0, x0), w - cw); y0 = min(max(0.0, y0), h - ch)
    x1, y1 = x0 + cw, y0 + ch
    if x0 < 0.05 * w: x0 = 0.0
    if x1 > 0.95 * w: x1 = float(w)
    if y0 < 0.05 * h: y0 = 0.0
    if y1 > 0.95 * h: y1 = float(h)
    return [x0, y0, x1, y1]


def _persistence(grad, lo, hi, thr):
    """grad: strip of gradient magnitudes; returns, per column, the share of rows with an edge there (+-1 px)."""
    import numpy as np
    m = grad[lo:hi] > thr
    m3 = m.copy(); m3[:, 1:] |= m[:, :-1]; m3[:, :-1] |= m[:, 1:]
    return m3.mean(axis=0)


def _find_side(prof, start, stop, step_sign, limit, pthr):
    """Look between `start` and `stop` for a line that is a strong edge along most of its length. Among all such local
    peaks take the strongest one (a real border is an edge along its whole length, picture content is not); if several
    are about equally strong take the outermost, so a drawn border is included. Returns (position, 'edge'|None)."""
    n = len(prof)
    lo, hi = (stop, start) if step_sign < 0 else (start, stop)
    peaks = [p for p in range(max(lo, 1), min(hi, n - 2) + 1)
             if prof[p] >= pthr and prof[p] >= prof[p - 1] and prof[p] >= prof[p + 1]]
    if not peaks:
        return None, None
    top = max(prof[p] for p in peaks)
    good = [p for p in peaks if prof[p] >= top - 0.05]
    return (min(good) if step_sign < 0 else max(good)), "edge"


def find_rect(median, face, params=P):
    import numpy as np
    h, w = median.shape
    fx, fy, fw, fh = face
    gx = np.abs(np.diff(median.astype(np.float32), axis=1))          # (h, w-1): vertical lines
    dy_all = np.abs(np.diff(median.astype(np.float32), axis=0))
    # grainy / noisy picture: the median image still has gradients everywhere, so raise the bar relative to that texture
    texture = max(float(np.median(gx)), float(np.median(dy_all)))
    thr, pthr = max(params["edge_threshold"], 3.0 * texture), params["persistence"]
    g = _guess_rect(face, w, h)
    sides, methods = {}, {}
    rows = (int(g[1] + 0.12 * (g[3] - g[1])), int(g[3] - 0.12 * (g[3] - g[1])))
    cols = (int(g[0] + 0.12 * (g[2] - g[0])), int(g[2] - 0.12 * (g[2] - g[0])))
    pv = _persistence(gx, rows[0], rows[1], thr)                      # per x column: share of rows with a vertical edge
    dy = dy_all                                                       # (h-1, w): horizontal lines
    ph = (dy[:, cols[0]:cols[1]] > thr).mean(axis=1)                  # per y row: share of columns with a horizontal edge
    ph3 = ph.copy(); ph3[1:] = np.maximum(ph3[1:], ph[:-1]); ph3[:-1] = np.maximum(ph3[:-1], ph[1:]); ph = ph3

    def side(name, start, stop, sign, prof, frame_edge, border_range):
        pos, how = _find_side(prof, int(start), int(stop), sign, 0, pthr)
        if pos is None:
            if abs(frame_edge - start) <= border_range:
                pos, how = frame_edge, "border"
            else:
                pos, how = {"left": g[0], "right": g[2], "top": g[1], "bottom": g[3]}[name], "guess"
        sides[name], methods[name] = float(pos), how

    side("left", fx - 0.25 * fw, max(0, fx - 2.6 * fw), -1, pv, 0.0, 2.6 * fw)
    side("right", fx + 1.25 * fw, min(w - 2, fx + 3.6 * fw), 1, pv, float(w), 2.6 * fw)
    side("top", fy - 0.3 * fh, max(0, fy - 2.2 * fh), -1, ph, 0.0, 2.2 * fh)
    side("bottom", fy + 1.5 * fh, min(h - 2, fy + 3.8 * fh), 1, ph, float(h), 2.8 * fh)
    r = [sides["left"], sides["top"], sides["right"], sides["bottom"]]
    rw, rh = r[2] - r[0], r[3] - r[1]
    ok = rw > fw * 1.3 and rh > fh * 1.2 and 0.55 <= rw / max(rh, 1) <= 2.6 and r[0] <= fx and r[2] >= fx + fw and r[1] <= fy and r[3] >= fy + fh
    if not ok:
        r, methods = g, {k: "guess" for k in methods}
    return r, methods


# ---------------------------------------------------------------- full analysis
def analyse(frames, boxes_per_frame, params=P):
    """frames: numpy uint8 array (n, h, w) grayscale; boxes_per_frame: list of (x, y, w, h) lists in pixels."""
    import numpy as np
    n, h, w = frames.shape
    clusters = cluster_faces(boxes_per_frame, w, params)
    static = [c for c in clusters if c["hit_rate"] >= params["min_hit_rate"] and c["frames"] >= params["min_hits"]
              and c["spread"] <= params["max_spread"]]
    base = {"found": False, "frames": n, "source": [w, h]}
    if static:
        c = max(static, key=lambda c: c["hit_rate"] - 5 * c["spread"])
        face = c["box"]
        med = np.median(frames, axis=0)
        r, methods = find_rect(med, face, params)
        area = (r[2] - r[0]) * (r[3] - r[1]) / (w * h)
        edges = sum(1 for m in methods.values() if m in ("edge", "border"))
        mode = "full_frame" if area > params["full_frame_area"] or face[2] / w > params["full_frame_face_w"] else "overlay"
        base.update(found=True, mode=mode, rect=[round(r[0] / w, 4), round(r[1] / h, 4), round((r[2] - r[0]) / w, 4), round((r[3] - r[1]) / h, 4)],
                    face=[round(face[0] / w, 4), round(face[1] / h, 4), round(face[2] / w, 4), round(face[3] / h, 4)],
                    hit_rate=round(c["hit_rate"], 2), spread=round(c["spread"], 4), sides=methods,
                    confidence=round(c["hit_rate"] * (0.4 + 0.15 * edges), 2), method="edges" if edges >= 3 else "guess")
        return base
    talk = [c for c in clusters if c["hit_rate"] >= params["talking_min_hit"] and c["box"][2] / w >= params["talking_min_width"]]
    if talk:
        c = max(talk, key=lambda c: c["hit_rate"])
        f = c["box"]
        base.update(found=True, mode="full_frame", rect=[0.0, 0.0, 1.0, 1.0],
                    face=[round(f[0] / w, 4), round(f[1] / h, 4), round(f[2] / w, 4), round(f[3] / h, 4)],
                    hit_rate=round(c["hit_rate"], 2), spread=round(c["spread"], 4), sides={}, confidence=round(c["hit_rate"] * 0.7, 2),
                    method="talking_head")
        return base
    best = max(clusters, key=lambda c: c["hit_rate"], default=None)
    base["reason"] = ("no face stayed in the same place" if best else "no faces found") + \
                     (f" (best candidate seen in {best['hit_rate']:.0%} of frames)" if best else "")
    return base


# ---------------------------------------------------------------- OpenCV part
def detect_boxes(cv2, gray):
    h, w = gray.shape
    if not hasattr(detect_boxes, "cc"):
        detect_boxes.cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
        if detect_boxes.cc.empty():
            raise RuntimeError("This OpenCV build has no face-detector data. Install OpenCV 4.x (opencv-python-headless>=4.8,<5).")
    eq = cv2.equalizeHist(gray)
    m = int(0.03 * w)
    found = detect_boxes.cc.detectMultiScale(eq, scaleFactor=1.08, minNeighbors=5, minSize=(m, m))
    return [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in found if bw < 0.6 * w]


def grab_frame(ffmpeg, src, t, width):
    r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{t:.2f}", "-i", src, "-frames:v", "1",
                        "-vf", f"scale={width}:-2", "-f", "image2pipe", "-c:v", "png", "pipe:1"], capture_output=True)
    return r.stdout if r.returncode == 0 and r.stdout else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--ffmpeg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, required=True); ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--width", type=int, default=960)
    a = ap.parse_args(argv)
    import cv2
    import numpy as np
    n = max(3, min(a.samples, int(a.duration // 2) or 3))
    grays, boxes = [], []
    for i in range(n):
        t = a.duration * (0.05 + 0.90 * i / max(n - 1, 1))
        png = grab_frame(a.ffmpeg, a.src, t, a.width)
        if png is None:
            continue
        g = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if grays and g.shape != grays[0].shape:
            g = cv2.resize(g, (grays[0].shape[1], grays[0].shape[0]))
        grays.append(g); boxes.append(detect_boxes(cv2, g))
        print(f"camdetect: frame {i + 1}/{n}, faces: {len(boxes[-1])}", flush=True)
    if len(grays) < 3:
        res = {"found": False, "reason": "could not read enough frames from the video"}
    else:
        res = analyse(np.stack(grays), boxes)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("camdetect: " + ("camera found, mode " + res["mode"] if res["found"] else "no camera found: " + res.get("reason", "")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
