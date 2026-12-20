import cv2 as cv
import numpy as np

from measure import skeleton

cv.setNumThreads(1)
K = np.ones((3, 3), np.uint8)


def features(a, x):
    "Find pairs of endpoints and score the image contrast along each gap."
    n, labels, st, _ = cv.connectedComponentsWithStats(a, connectivity=8)
    tips = []
    for j in range(1, n):
        X, Y, W, H, area = map(int, st[j])
        if area < 12:
            continue
        u = np.pad((labels[Y : Y + H, X : X + W] == j).astype("uint8"), 1)
        sk = skeleton(u)
        degree = cv.filter2D(sk.astype("uint8"), -1, K)
        for y, z in zip(*np.where(sk & (degree == 2))):
            # local orthogonal least squares tangent
            top = max(y - 8, 0)
            left = max(z - 8, 0)
            dy, dx = np.where(sk[top : y + 9, left : z + 9])
            pts = np.float32(np.stack([dx + left - z, dy + top - y], 1))
            if len(pts) < 4:
                continue
            v = cv.fitLine(pts, cv.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
            if v @ pts.mean(0) > 0:
                v = -v
            tips.append((np.array([X + z - 1, Y + y - 1]), v, j))
    xy = np.array([t[0] for t in tips])
    edges = []
    for i, (p, v, j) in enumerate(tips):
        for h in np.where((np.abs(xy - p) <= 32).all(1) & (np.arange(len(tips)) > i))[
            0
        ]:
            q, w, k = tips[h]
            if j == k:
                continue
            dist = np.linalg.norm(q - p)
            if dist > 32:
                continue
            unit = (q - p) / dist
            align = min(unit @ v, -unit @ w)
            if align < 0.5:
                continue
            lo = np.maximum(np.minimum(p, q) - 3, 0)
            hi = np.maximum(p, q) + 4
            a0, b0 = lo
            sl = np.s_[b0 : hi[1], a0 : hi[0]]
            u = np.zeros_like(a[sl])
            cv.line(u, tuple(p - lo), tuple(q - lo), 1, 1)
            if set(np.unique(labels[sl][cv.dilate(u, K) > 0])) != {0, j, k}:
                continue
            yy, xx = np.where((u > 0) & (a[sl] == 0))
            yy += b0
            xx += a0
            if len(xx) == 0:
                continue
            normal = np.array([-unit[1], unit[0]])

            def sample(t, normal=normal, yy=yy, xx=xx):
                dx, dy = np.rint(t * normal).astype(int)
                return x[
                    (yy + dy).clip(0, len(x) - 1), (xx + dx).clip(0, x.shape[1] - 1)
                ].astype(float)

            contrast = np.median(
                np.minimum(sample(6), sample(-6))
                - np.minimum.reduce([sample(-1), sample(0), sample(1)])
            )
            edges.append((dist, align, contrast, i, h, j, k, yy, xx, p, q))
    return labels, st[:, 4], sorted(edges, key=lambda e: e[0])


def apply(feat, area, gap, cos, contrast):
    labels, size, edges = feat
    keep = size >= area
    keep[0] = False
    u = keep[labels].astype("uint8")
    m = u.copy()
    used = set()
    roots = {}
    accepted = []

    def root(j):
        while j in roots:
            j = roots[j]
        return j

    for d, c, s, i, h, j, k, y, x, p, q in edges:
        if d > gap or c < cos or s < contrast or not keep[j] or not keep[k]:
            continue
        if i in used or h in used or root(j) == root(k):
            continue
        sl = np.s_[max(0, y.min() - 1) : y.max() + 2, max(0, x.min() - 1) : x.max() + 2]
        if np.any(m[sl] != u[sl]):
            continue
        m[y, x] = 1
        used.update([i, h])
        roots[root(j)] = root(k)
        accepted.append((j, k, y, x, p, q))
    return u, m, accepted
