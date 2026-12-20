import cv2 as cv
import numpy as np

cv.setNumThreads(1)


def skeleton(m):
    return cv.ximgproc.thinning(m * 255, thinningType=cv.ximgproc.THINNING_GUOHALL) > 0


def length(s):
    a, b, c, d = s[:-1, :-1], s[:-1, 1:], s[1:, :-1], s[1:, 1:]
    return float(
        (a & b).sum()
        + (a & c).sum()
        + np.sqrt(2) * ((a & d & ~b & ~c).sum() + (b & c & ~a & ~d).sum())
    )


def widths(u, s):
    "Estimate widths and arc length for one zero-padded component."
    # 중심선의 국소 좌표 공분산으로 접선 방향 추정
    y, x = np.where(s)
    dist = cv.distanceTransform(u, cv.DIST_L2, 5)[s]
    dt = 2 * dist - 1
    if len(x) < 3:
        return dt, dt, length(s)
    # 반경 5 px 이웃의 좌표를 중심점 기준으로 집계
    grid = np.arange(-5, 6)
    I, J = np.meshgrid(grid, grid, indexing="ij")
    mask = I**2 + J**2 <= 25
    i = I[mask]
    j = J[mask]
    features = np.array([i * 0 + 1, j, i, j * j, i * i, i * j], np.float32)
    n, X, Y, XX, YY, XY = features @ np.pad(s, 5)[
        y[:, None] + 5 + i, x[:, None] + 5 + j
    ].T.astype(np.float32)
    a = XX - X * X / n
    b = YY - Y * Y / n
    c = 2 * (XY - X * Y / n)
    alpha = 0.5 * np.arctan2(c, a - b)
    dx = -np.sin(alpha)
    dy = np.cos(alpha)
    ok = (n >= 3) & (np.hypot(a - b, c) > 0.55 * (a + b))
    cross = np.zeros(len(x), np.float32)
    # 양방향으로 첫 0.5 마스크 등고선까지 0.5px 간격 선형 보간
    for sign in (-1, 1):
        idx = np.where(ok)[0]
        prev = np.ones(len(x), np.float32)
        for k in range(1, 257):
            if not len(idx):
                break
            t = k * 0.5
            xx = (x[idx] + dx[idx] * sign * t).astype("float32")
            yy = (y[idx] + dy[idx] * sign * t).astype("float32")
            j = xx.astype(int)
            i = yy.astype(int)
            j = np.clip(j, 0, u.shape[1] - 2)
            i = np.clip(i, 0, u.shape[0] - 2)
            fx = np.clip(xx - j, 0, 1)
            fy = np.clip(yy - i, 0, 1)
            v = (1 - fy) * ((1 - fx) * u[i, j] + fx * u[i, j + 1]) + fy * (
                (1 - fx) * u[i + 1, j] + fx * u[i + 1, j + 1]
            )
            hit = v <= 0.5
            h = idx[hit]
            cross[h] += t - 0.5 + 0.5 * (prev[h] - 0.5) / (prev[h] - v[hit])
            prev[idx] = v
            idx = idx[~hit]
        ok[idx] = False
    ok &= cross <= 2.5 * dist + 2
    width = np.where(ok, cross, dt)
    # 중심선 간선을 국소 접선으로 사영해 계단 형태의 길이 과대 측정 완화
    idxmap = np.zeros(s.shape, np.int32)
    idxmap[y, x] = np.arange(len(x))
    deg = np.zeros(len(x), int)
    arc = 0.0
    for i, j in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        link = s[y + i, x + j]
        if i * j:
            link &= ~(s[y + i, x] | s[y, x + j])
        src = np.flatnonzero(link)
        dst = idxmap[y[src] + i, x[src] + j]
        deg[src] += 1
        deg[dst] += 1
        projection = np.abs(j * dy - i * dx)
        arc += np.where(
            ok[src] & ok[dst], 0.5 * (projection[src] + projection[dst]), np.hypot(i, j)
        ).sum()
    # 세선화로 소실된 끝단은 접선 방향으로 마스크 안에서만 연장
    ends = np.where((deg == 1) & ok)[0]
    for k in ends:
        yi, xi = y[k], x[k]
        yn, xn = np.where(s[yi - 1 : yi + 2, xi - 1 : xi + 2])
        sign = -np.sign(np.sum((xn - 1) * dy[k] - (yn - 1) * dx[k]))
        if not sign:
            continue
        t = np.arange(0.5, min(128.0, width[k] + 2), 0.5)
        yy = np.clip(np.rint(yi - sign * dx[k] * t).astype(int), 0, len(u) - 1)
        xx = np.clip(np.rint(xi + sign * dy[k] * t).astype(int), 0, u.shape[1] - 1)
        stop = np.flatnonzero(u[yy, xx] == 0)
        if len(stop):
            arc += max(0.0, float(t[stop[0]]) - 0.75)
    return width, dt, float(arc)


def measure(m, method="normal"):
    # 입력은 0/1. 8방향으로 이어진 모든 가지를 한 ID로 유지
    assert m.ndim == 2 and m.dtype == np.uint8 and m.max() <= 1
    num, labels, stat, cent = cv.connectedComponentsWithStats(m, connectivity=8)
    rows = []
    for i in range(1, num):
        x, y, w, h, area = map(int, stat[i])
        u = np.pad((labels[y : y + h, x : x + w] == i).astype("uint8"), 1)
        s = skeleton(u)
        if not s.any():
            s[tuple(np.argwhere(u)[0])] = True
        if method == "normal":
            width, dt, arc = widths(u, s)
        else:
            arc = length(s)
            width = dt = 2 * cv.distanceTransform(u, cv.DIST_L2, 5)[s] - 1
        rows.append(
            {
                "id": i,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "cx": cent[i, 0],
                "cy": cent[i, 1],
                "area_px2": area,
                "length_px": length(s),
                "arc_px": arc,
                "mean_px": float(width.mean()),
                "median_px": float(np.median(width)),
                "max_px": float(width.max()),
                "dt_mean_px": float(dt.mean()),
                "clipped": int(
                    x == 0 or y == 0 or x + w == m.shape[1] or y + h == m.shape[0]
                ),
            }
        )
    assert sum(r["area_px2"] for r in rows) == int(m.sum())
    return labels, rows
