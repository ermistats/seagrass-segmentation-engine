r"""Bundle adjustment over water: camera positions, angles, the lens and the seabed points, all at once.

Unknown are for each photograph the centre and a small rotation, for all photographs one lens (focal length and two
radial terms), and for each tie point its place in space. Points below the sea surface are seen along bent rays.
Minimised is the sum of

* reprojection errors in pixels over ``sigma_px``,
* camera centres against GPS and barometer, angles against the gimbal,
* point heights against a prior level, weakly: a point seen from nearly one direction has no depth of its own.

Gauss-Newton steps with Levenberg damping. Each point appears only in its own observations, so the points are
eliminated block by block (Schur complement) and a dense system of the size of the cameras remains. Observations with a
residual beyond ``reject`` robust standard deviations are dropped between rounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import N_WATER, Camera, Lens, air_angle


@dataclass
class Priors:
    """Standard deviations of what is known before."""

    horizontal: float = 2.0  # m, GPS of one photograph against the others of a flight
    height: float = 0.5  # m, barometer
    angle: float = 0.5  # degrees, pitch and roll
    yaw: float = 3.0  # degrees
    focal: float = 0.01  # relative
    k1: float = 0.02
    k2: float = 0.05
    level: float = 4.0  # m, height of a tie point against its starting value


@dataclass
class Solution:
    cameras: list[Camera]
    points: np.ndarray  # (N, 3)
    lens: Lens
    residual: np.ndarray  # pixels, one per observation
    used: np.ndarray  # bool, one per observation
    history: list[float] = field(default_factory=list)  # median residual after each step


def _rodrigues(w: np.ndarray) -> np.ndarray:
    """Rotation matrices of small rotation vectors (N, 3)."""
    t = np.linalg.norm(w, axis=1)
    k = w / np.maximum(t, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K -= np.transpose(K, (0, 2, 1))
    s, c = np.sin(t)[:, None, None], np.cos(t)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * K @ K


def _project(C, R, P, lens3, centre):
    """One observation per row: centres (M, 3), rotations (M, 3, 3), points (M, 3) -> pixels (M, 2)."""
    d = P - C
    depth = np.maximum(-P[:, 2], 0)
    rho = np.hypot(d[:, 0], d[:, 1])
    sea = depth > 0
    s = np.ones(len(P))
    t = air_angle(rho[sea], C[sea, 2], depth[sea])
    near = rho[sea] < 1e-6
    H = C[sea, 2]
    s[sea] = np.where(near, H / (H + depth[sea] / N_WATER), H * np.tan(t) / np.where(near, 1, rho[sea]))
    q = np.c_[d[:, :2] * s[:, None], np.where(sea, -C[:, 2], d[:, 2])]
    x = np.einsum("mij,mj->mi", R, q)
    z = np.maximum(x[:, 2], 1e-6)
    a, b = x[:, 0] / z, x[:, 1] / z
    r2 = a * a + b * b
    g = lens3[0] * (1 + lens3[1] * r2 + lens3[2] * r2 * r2)
    return np.c_[centre[0] + g * a, centre[1] + g * b]


def solve(
    cameras: list[Camera],
    points: np.ndarray,
    cam: np.ndarray,
    pt: np.ndarray,
    uv: np.ndarray,
    *,
    priors: Priors | None = None,
    sigma_px: float = 0.5,
    reject: float = 4.0,
    rounds: int = 4,
    steps: int = 8,
    log=lambda *_: None,
) -> Solution:
    """Adjust ``cameras`` and ``points`` to observations: photograph ``cam``, point ``pt``, pixel ``uv`` (one row each).

    All cameras must share one lens (same width). A point needs two observations; others are ignored.
    """
    pr = priors or Priors()
    lens = cameras[0].lens
    C0 = np.array([c.centre for c in cameras], float)
    R = np.array([c.R for c in cameras], float)
    R0 = R.copy()
    C, P = C0.copy(), np.array(points, float)
    level = P[:, 2].copy()
    origin = C0.mean(0) * [1, 1, 0]  # small numbers keep the normal equations accurate
    C, C0, P = C - origin, C0 - origin, P - origin
    L0 = np.array([lens.focal, lens.k1, lens.k2])
    L = L0.copy()
    L_scale = np.array([lens.focal * pr.focal, pr.k1, pr.k2])
    n_cam, n_pt = len(C), len(P)
    used = np.isfinite(uv).all(1)
    history: list[float] = []

    # weights of the priors on a camera, in the order centre (3), rotation about right, down, forward (3)
    deg = np.pi / 180
    w_cam = 1 / np.array([pr.horizontal, pr.horizontal, pr.height, pr.angle * deg, pr.angle * deg, pr.yaw * deg]) ** 2

    def errors(C, R, P, L, keep):
        return (_project(C[cam[keep]], R[cam[keep]], P[pt[keep]], L, lens.centre) - uv[keep]) / sigma_px

    def turned(R):  # rotation away from the start, as a vector in the camera's axes
        D = R @ np.transpose(R0, (0, 2, 1))
        return np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1) / 2

    def cost(C, R, P, L, keep):
        e = errors(C, R, P, L, keep)
        c = np.sum(np.where(np.abs(e) < 2, e * e, 4 * np.abs(e) - 4))  # Huber: one bad match must not lead
        c += (np.c_[C - C0, turned(R)] ** 2 * w_cam).sum() + (((L - L0) / L_scale) ** 2).sum()
        return c + (((P[:, 2] - level) / pr.level) ** 2)[seen].sum()

    damping = 1e-3
    for r in range(rounds):
        count = np.bincount(pt[used], minlength=n_pt)
        used &= count[pt] >= 2
        seen = np.bincount(pt[used], minlength=n_pt) >= 2
        now = cost(C, R, P, L, used)
        for _ in range(steps):
            i, j = cam[used], pt[used]
            e = errors(C, R, P, L, used)
            w = np.where(np.abs(e) < 2, 1, 2 / np.maximum(np.abs(e), 1e-9))
            # derivatives by differences, one observation at a time: 6 camera, 3 point and 3 lens parameters
            J = np.empty((len(e), 2, 12))
            base = e * sigma_px + uv[used]
            for k in range(3):
                h = 1e-4
                d = np.zeros(3)
                d[k] = h
                J[:, :, k] = (_project(C[i] + d, R[i], P[j], L, lens.centre) - base) / h
                J[:, :, 6 + k] = (_project(C[i], R[i], P[j] + d, L, lens.centre) - base) / h
                turn = _rodrigues(np.eye(3)[k : k + 1] * 1e-6)[0]
                J[:, :, 3 + k] = (_project(C[i], turn @ R[i], P[j], L, lens.centre) - base) / 1e-6
                step = np.zeros(3)
                step[k] = 1e-5 * L_scale[k]
                J[:, :, 9 + k] = (_project(C[i], R[i], P[j], L + step, lens.centre) - base) / 1e-5
            J /= sigma_px
            Jw = J * w[..., None]
            A = np.einsum("mki,mkj->mij", Jw, J)
            b = -np.einsum("mki,mk->mi", Jw, e)
            size = 6 * n_cam + 3
            # cameras and lens
            N, g = np.zeros((size, size)), np.zeros(size)
            blocks = np.zeros((n_cam, 6, 6))
            np.add.at(blocks, i, A[:, :6, :6])
            for c in range(n_cam):
                N[6 * c : 6 * c + 6, 6 * c : 6 * c + 6] = blocks[c]
            side = np.zeros((n_cam, 6, 3))
            np.add.at(side, i, A[:, :6, 9:])
            N[: 6 * n_cam, -3:] = side.reshape(-1, 3)
            N[-3:, : 6 * n_cam] = N[: 6 * n_cam, -3:].T
            N[-3:, -3:] = A[:, 9:, 9:].sum(0)
            gc = np.zeros((n_cam, 6))
            np.add.at(gc, i, b[:, :6])
            g[: 6 * n_cam], g[-3:] = gc.ravel(), b[:, 9:].sum(0)
            away = np.c_[C - C0, turned(R)]
            N[np.arange(6 * n_cam), np.arange(6 * n_cam)] += np.tile(w_cam, n_cam)
            g[: 6 * n_cam] -= (away * w_cam).ravel()
            N[-3:, -3:] += np.eye(3)
            g[-3:] -= (L - L0) / L_scale
            # points
            V, gp = np.zeros((n_pt, 3, 3)), np.zeros((n_pt, 3))
            np.add.at(V, j, A[:, 6:9, 6:9])
            np.add.at(gp, j, b[:, 6:9])
            V[:, 2, 2] += 1 / pr.level**2
            gp[:, 2] -= (P[:, 2] - level) / pr.level**2
            V[:, range(3), range(3)] += 1e-6
            better = False
            for _ in range(6):
                Vi = np.linalg.inv(V + damping * V * np.eye(3))
                M = N + damping * np.diag(np.diag(N))
                rhs = g.copy()
                # Schur complement: every pair of observations of one point couples two cameras
                W = np.concatenate([A[:, :6, 6:9], A[:, 9:, 6:9]], 1)  # camera and lens against point
                WV = np.einsum("mij,mjk->mik", W, Vi[j])
                order = np.argsort(j, kind="stable")
                E = np.zeros((n_pt, 3, 3))
                np.add.at(E, j, W[:, 6:])  # lens against point, summed over the point's observations
                EV = np.einsum("nij,njk->nik", E, Vi)
                M[-3:, -3:] -= np.einsum("nij,nkj->ik", EV, E)
                rhs[-3:] -= np.einsum("nij,nj->i", EV, gp)
                rhs[: 6 * n_cam] -= _sum_rows(np.einsum("mij,mj->mi", WV[:, :6], gp[j]), i, n_cam).ravel()
                cross = np.zeros((n_cam, 6, 3))
                np.add.at(cross, i, np.einsum("mij,mkj->mik", WV[:, :6], E[j]))
                M[: 6 * n_cam, -3:] -= cross.reshape(-1, 3)
                M[-3:, : 6 * n_cam] = M[: 6 * n_cam, -3:].T
                a1, a2 = _pairs(j[order])
                a1, a2 = order[a1], order[a2]
                Q = np.einsum("mij,mkj->mik", WV[a1, :6], W[a2, :6])
                flat = np.zeros((n_cam * n_cam, 6, 6))
                np.add.at(flat, i[a1] * n_cam + i[a2], Q)
                M[: 6 * n_cam, : 6 * n_cam] -= (
                    flat.reshape(n_cam, n_cam, 6, 6).transpose(0, 2, 1, 3).reshape(6 * n_cam, -1)
                )
                x = np.linalg.solve(M, rhs)
                dc, dl = x[: 6 * n_cam].reshape(-1, 6), x[-3:]
                back = gp - _sum_rows(np.einsum("mji,mj->mi", W[:, :6], dc[i]), j, n_pt) - np.einsum("nji,j->ni", E, dl)
                dp = np.einsum("nij,nj->ni", Vi, back)
                new = (C + dc[:, :3], _rodrigues(dc[:, 3:]) @ R, P + dp * seen[:, None], L + dl * L_scale)
                then = cost(*new, used)
                if then < now:
                    better, gain = True, (now - then) / now
                    C, R, P, L = new
                    now, damping = then, max(damping / 5, 1e-9)
                    break
                damping *= 10
            px = np.hypot(*(errors(C, R, P, L, used) * sigma_px).T)
            history.append(float(np.median(px)))
            log(f"round {r + 1}: median residual {history[-1]:.3f} px, {int(used.sum())} observations")
            if not better or gain < 1e-5:
                break
        full = np.full(len(uv), np.inf)
        ok = np.isfinite(uv).all(1) & seen[pt]
        full[ok] = np.hypot(*(errors(C, R, P, L, ok) * sigma_px).T)
        limit = max(reject * 1.4826 * np.median(full[used]), 2 * sigma_px)
        fresh = full <= limit
        if (fresh == used).all():
            break
        used = fresh
    out = Lens(float(L[0]), lens.width, lens.height, float(L[1]), float(L[2]))
    U = np.linalg.svd(R)
    R = U[0] @ U[2]
    cams = [Camera(out, c + origin, q) for c, q in zip(C, R)]
    return Solution(cams, P + origin, out, full, used, history)


def _sum_rows(values, index, n):
    out = np.zeros((n, values.shape[1]))
    np.add.at(out, index, values)
    return out


def _pairs(sorted_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All ordered pairs of positions that hold the same value in a sorted array, each position with itself included."""
    _, start, count = np.unique(sorted_index, return_index=True, return_counts=True)
    first, second = [], []
    for c in np.unique(count):
        s = start[count == c]
        a, b = np.meshgrid(np.arange(c), np.arange(c), indexing="ij")
        first.append((s[:, None] + a.ravel()).ravel())
        second.append((s[:, None] + b.ravel()).ravel())
    return np.concatenate(first), np.concatenate(second)


def triangulate(
    cameras: list[Camera], cam: np.ndarray, pt: np.ndarray, uv: np.ndarray, n: int, level: float = -4.0
) -> np.ndarray:
    """Starting values of the points: the mean of their rays' landing places on one level."""
    P, m = np.zeros((n, 3)), np.zeros(n)
    for k in np.unique(cam):
        s = cam == k
        q = cameras[k].ground(uv[s], level)
        ok = np.isfinite(q).all(1)
        np.add.at(P, pt[s][ok], q[ok])
        np.add.at(m, pt[s][ok], 1)
    P /= np.maximum(m, 1)[:, None]
    P[:, 2] = level
    return P


def heading_offset(
    cameras: list[Camera], cam: np.ndarray, pt: np.ndarray, uv: np.ndarray, level: float = -4.0
) -> float:
    """Common error of the recorded headings of a flight, in degrees (add it to the recorded values).

    A compass can be off by a constant angle, and by much more than its noise. For every pair of photographs the shared
    points, laid on one level with the recorded pose, are rotated against each other only by the difference of the two
    errors; a common error instead turns every photograph about its own centre. The pairs then disagree in position, in
    proportion to the distance between the photographs. The angle that removes most of the disagreement is found by
    trying all, first in steps of 5 degrees, then finer.
    """
    ground = np.full((len(uv), 2), np.nan)
    centre = np.array([c.centre[:2] for c in cameras])
    for k in np.unique(cam):
        s = cam == k
        ground[s] = cameras[k].ground(uv[s], level)[:, :2] - centre[k]
    order = np.argsort(pt, kind="stable")
    same = pt[order][1:] == pt[order][:-1]
    a, b = order[:-1][same], order[1:][same]
    apart = centre[cam[a]] - centre[cam[b]]
    ok = np.isfinite(ground[a]).all(1) & np.isfinite(ground[b]).all(1) & (np.hypot(*apart.T) > 3)
    a, b, apart = a[ok], b[ok], apart[ok]
    if len(a) < 20:
        return 0.0

    def miss(degrees):
        t = np.radians(degrees)  # clockwise, like a heading
        turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        d = apart + (ground[a] - ground[b]) @ turn
        return np.median(np.hypot(*d.T))

    best, span = 0.0, 180.0
    for step in (5.0, 1.0, 0.2):
        tries = best + np.arange(-span, span + step / 2, step)
        best, span = float(tries[np.argmin([miss(q) for q in tries])]), step
    return (best + 180) % 360 - 180


def turned(camera: Camera, degrees: float) -> Camera:
    """The camera with its heading changed, clockwise."""
    t = np.radians(degrees)
    Z = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]])
    return Camera(camera.lens, camera.centre, camera.R @ Z.T)
