r"""All photographs placed together: a network of similarities on a plane.

Every photograph k gets a shift, a turn and a scale, :math:`X_k = (a, b, t_x, t_y)`, which take a point (U, V) in metres
around the point below the drone (:meth:`~posimap.photos.metadata.Photo.level_matrix`) to the map:

.. math::  E = a U - b V + t_x, \qquad N = b U + a V + t_y .

The unknowns enter linearly, so the whole survey is one weighted least-squares problem without starting values. What two
photographs share must fall on one spot; each photograph stays near its recorded position and direction. Heading errors
of a compass belong to a whole flight: each flight has one more unknown, its heading correction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from .match import Band, candidate_pairs, match_seabed, project
from .metadata import Photo

# Standard deviations, in metres unless noted. They weigh the observations against each other.
SIGMA_POINT = 0.3  # point features
SIGMA_LAND = 3.0  # point features on land, once the seabed is used: cliffs and trees do not lie on the plane
SIGMA_GNSS = 2.5  # recorded position
SIGMA_SHAPE = 0.05  # turn and scale while the matches are being checked (3 degrees, 5 %)
SIGMA_TURN = 0.02  # turn about the corrected heading (1 degree)
SIGMA_FLIGHT = 0.02  # heading correction of a flight against its first estimate: a matched group 100 m long turns by
#                      about 1 degree with positions that are off by SIGMA_GNSS
SIGMA_SCALE = 0.10  # loose: seabed at depth d looks smaller by 1 + d / (1.34 H)
SIGMA_NEIGHBOUR = 0.03  # difference of scale between photographs that may overlap: similar depth
#: Neighbouring pieces of seabed err together; those of one pair weigh at most as much as this many independent ones.
PIECES_PER_PAIR = 6.0
MAX_POINTS_PER_PAIR = 40

#: A pair of photographs whose point features disagree by more than this after the solution is dropped, metres.
MAX_PAIR_ERROR = 2.5
#: Rounds of seabed matching: search distance, tolerance between pieces, their standard deviation, and the error at
#: which a pair is dropped (metres). Each round starts from the placement of the one before, so it can be stricter.
ROUNDS = ((6.0, 1.0, 1.0, np.inf), (3.0, 0.6, 0.5, 2.0), (3.0, 0.6, 0.5, 1.0))
MAX_PIECE_ERROR = 1.5
#: What the seabed may do to a photograph before its seabed matches are distrusted as a whole.
SCALE_RANGE = (0.90, 1.25)
MAX_TURN = 6.0  # degrees from the corrected heading
MAX_MOVE = 10.0  # metres from where point features and position put it


@dataclass
class Placement:
    """Where one photograph lies on the map."""

    photo: Photo
    origin: tuple[float, float]  # shared by all photographs of a survey; keeps the numbers in ``matrix`` small
    matrix: np.ndarray  # (3, 3): image coordinates from 0 to 1 -> metres east and north of the origin
    how: str = "position"  # "points", "seabed", or "position" when only GNSS and corrected heading place it
    points: int = 0  # photographs it is tied to by point features
    seabed: int = 0  # and by seabed
    error: float | None = None  # median disagreement with the photographs it is tied to, metres

    @classmethod
    def from_corners(cls, photo: Photo, corners, origin=None, **kw) -> Placement:
        """From the map positions of the corners: upper left, upper right, lower right, lower left."""
        c = np.asarray(corners, float)
        origin = tuple(np.round(c.mean(0))) if origin is None else origin
        rows, right = [], []
        for (u, v), (x, y) in zip([(0, 0), (1, 0), (1, 1), (0, 1)], c - origin):
            rows += [[u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]]
            right += [x, y]
        return cls(photo, origin, np.append(np.linalg.solve(rows, right), 1).reshape(3, 3), **kw)

    def to_map(self, uv) -> np.ndarray:
        return project(self.matrix, uv) + self.origin

    @property
    def corners(self) -> np.ndarray:
        return self.to_map([(0, 0), (1, 0), (1, 1), (0, 1)])

    @property
    def centre(self) -> np.ndarray:
        """Mean of the corners: the middle of the photograph on the map."""
        return self.corners.mean(0)

    @property
    def size(self) -> tuple[float, float]:
        """Length of the upper and of the left edge on the map, metres."""
        c = self.corners
        return float(np.hypot(*(c[1] - c[0]))), float(np.hypot(*(c[3] - c[0])))

    @property
    def heading(self) -> float:
        """Direction of the upper edge, degrees clockwise from north."""
        e, n = self.corners[1] - self.corners[0]
        return float(np.degrees(np.arctan2(-n, e)) % 360)

    @property
    def scale(self) -> float:
        """Size on the map relative to height and lens; above 1 over deep seabed."""
        return self.size[0] / float(np.hypot(*np.diff(project(self.photo.level_matrix(), [(0, 0), (1, 0)]), axis=0)[0]))


@dataclass
class Tie:
    """Points that photographs i and j share, in metres around the points below the drone, with their errors."""

    i: int
    j: int
    p: np.ndarray
    q: np.ndarray
    sigma: np.ndarray


@dataclass
class Network:
    """The survey as a least-squares problem.

    ``prior`` holds the expected (a, b) of every photograph. With ``flight`` (0, 1, ... for every photograph) the
    photographs of a flight may turn together at almost no cost, and every solution moves ``prior`` along.
    """

    position: np.ndarray  # (n, 2) recorded, relative to the origin
    prior: np.ndarray
    neighbours: list[tuple[int, int]] = field(default_factory=list)
    flight: np.ndarray | None = None

    def solve(
        self, ties: list[Tie], sigma_scale: float, sigma_turn: float, sigma_neighbour: float | None = None
    ) -> np.ndarray:
        """Unknowns (n, 4) that minimise the sum of squared errors, each divided by its standard deviation."""
        n = len(self.position)
        flights = 0 if self.flight is None else int(self.flight.max()) + 1
        rows, right = [], []

        def add(columns, values, target, sigma):
            """Equations sum(values * X[columns]) = target; one row per line of ``values``."""
            m, k = values.shape
            r = np.repeat(np.arange(m), k)
            v = (values / np.broadcast_to(sigma, m)[:, None]).ravel()
            rows.append(sparse.csr_matrix((v, (r, np.broadcast_to(columns, (m, k)).ravel())), (m, 4 * n + flights)))
            right.append(np.broadcast_to(target, m) / sigma)

        for t in ties:
            (U, V), (S, T), one, nil = t.p.T, t.q.T, np.ones(len(t.p)), np.zeros(len(t.p))
            c = [4 * t.i, 4 * t.i + 1, 4 * t.i + 2, 4 * t.i + 3, 4 * t.j, 4 * t.j + 1, 4 * t.j + 2, 4 * t.j + 3]
            add(c, np.stack([U, -V, one, nil, -S, T, -one, nil], 1), 0.0, t.sigma)
            add(c, np.stack([V, U, nil, one, -T, -S, nil, -one], 1), 0.0, t.sigma)
        k = 4 * np.arange(n)
        for axis in (0, 1):
            add((k + 2 + axis)[:, None], np.ones((n, 1)), self.position[:, axis], SIGMA_GNSS)
        length = np.hypot(*self.prior.T)
        along = self.prior / length[:, None]
        ab = np.c_[k, k + 1]
        add(ab, along, length, sigma_scale)
        across = np.c_[-along[:, 1], along[:, 0]]
        if flights:  # turn of a photograph = turn of its flight
            add(np.c_[ab, 4 * n + self.flight], np.c_[across, -np.ones(n)], 0.0, sigma_turn)
            add(4 * n + np.arange(flights)[:, None], np.ones((flights, 1)), 0.0, SIGMA_FLIGHT)
        else:
            add(ab, across, 0.0, sigma_turn)
        if sigma_neighbour and self.neighbours:
            i, j = np.array(self.neighbours).T
            add(np.c_[4 * i, 4 * i + 1, 4 * j, 4 * j + 1], np.c_[along[i], -along[j]], 0.0, sigma_neighbour)
        A, b = sparse.vstack(rows).tocsr(), np.concatenate(right)
        x = spsolve((A.T @ A).tocsc(), A.T @ b)
        if flights:
            z = (self.prior[:, 0] + 1j * self.prior[:, 1]) * np.exp(1j * x[4 * n :][self.flight])
            self.prior = np.c_[z.real, z.imag]
        return x[: 4 * n].reshape(n, 4)

    def turn(self, X: np.ndarray) -> np.ndarray:
        """Turn of every photograph away from its prior, degrees."""
        z = (X[:, 0] + 1j * X[:, 1]) / (self.prior[:, 0] + 1j * self.prior[:, 1])
        return np.degrees(np.angle(z))


def similarity(x: np.ndarray) -> np.ndarray:
    a, b, tx, ty = x
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])


def errors(X: np.ndarray, t: Tie) -> np.ndarray:
    """Distance on the map between the two views of every shared point."""
    return np.hypot(*(project(similarity(X[t.i]), t.p) - project(similarity(X[t.j]), t.q)).T)


def _wrap(degrees):
    return (np.asarray(degrees) + 180) % 360 - 180


def direction(heading) -> np.ndarray:
    """(a, b) of a photograph whose upper edge points to ``heading``, at scale 1."""
    h = np.radians(np.asarray(heading, float))
    return np.stack([np.cos(h), -np.sin(h)], -1)


# ---------------------------------------------------------------------------------------------- what the matches tell


def water_level(photos: list[Photo], matches: dict, min_baseline: float = 15.0) -> tuple[float | None, int]:
    """Altitude of the water, worked out from the photographs, and the number of pairs behind it.

    Seen from the height H, the same points shift by B / H between two photographs taken B metres apart. B is known from
    the recorded positions, so every matched pair gives H, and the altitude of the drone minus H is that of the water.
    The median over all pairs is returned; None if fewer than five pairs lie ``min_baseline`` metres apart.
    """
    levels = []
    for (i, j), (a, b) in matches.items():
        A, B = photos[i], photos[j]
        base = np.hypot(A.x - B.x, A.y - B.y)
        if base < min_baseline:
            continue
        # rays at unit height; one similarity takes those of i to those of j, and the point below i to its image in j
        p, q = (project(_unit(P), uv) @ (1, 1j) for P, uv in ((A, a), (B, b)))
        pc, qc = p.mean(), q.mean()
        s = (np.conj(p - pc) * (q - qc)).sum() / (np.abs(p - pc) ** 2).sum()
        shift = abs(qc - s * pc)
        if shift > 0.05:
            levels.append(B.altitude - base / shift)
    return (float(np.median(levels)), len(levels)) if len(levels) >= 5 else (None, len(levels))


def _unit(p: Photo) -> np.ndarray:
    M = p.level_matrix()
    return np.diag([1 / p.above_water, 1 / p.above_water, 1]) @ M


def on_map(p: Photo, source: str = "yaw") -> float | None:
    """A recorded heading, which counts from true north, as a direction on the map."""
    return None if getattr(p, source) is None else getattr(p, source) + p.north


def heading_corrections(photos: list[Photo], X: np.ndarray, matched: set, min_extent: float = 40.0) -> list[dict]:
    """First estimate of how far the recorded headings of each flight are off, from a solution with free turns.

    Only connected groups that reach over ``min_extent`` metres count: their positions, not their headings, fix their
    direction. A group of that size still turns by a few degrees with the errors of its positions, so the network
    keeps the correction as an unknown until all groups are tied together. The compass of the gimbal can fail when it
    points straight down, so the heading of the drone body is tried as well, and the one that scatters less is used.
    """
    n = len(photos)
    i, j = np.array(sorted(matched)).T if matched else (np.zeros(0, int), np.zeros(0, int))
    label = connected_components(sparse.csr_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)[1]
    good = np.zeros(n, bool)
    xy = np.array([(p.x, p.y) for p in photos])
    for c in np.unique(label):
        k = np.flatnonzero(label == c)
        good[k] = len(k) >= 3 and np.hypot(*np.ptp(xy[k], axis=0)) > min_extent
    found = np.degrees(np.arctan2(-X[:, 1], X[:, 0]))
    out = []
    for f in sorted({p.flight for p in photos}):
        k = [m for m in range(n) if photos[m].flight == f and good[m]]
        best = dict(flight=f, source="yaw", correction_deg=0.0, spread_deg=None, photographs=len(k))
        if len(k) >= 3:
            for source in ("yaw", "yaw_body"):
                recorded = [on_map(photos[m], source) for m in k]
                if None in recorded:
                    continue
                d = _wrap(found[k] - recorded)
                centre = d[np.abs(_wrap(d[:, None] - d[None])).sum(1).argmin()]  # median on a circle
                spread = float(np.median(np.abs(_wrap(d - centre))))
                if best["spread_deg"] is None or spread < 0.5 * best["spread_deg"]:
                    best.update(source=source, correction_deg=float(centre), spread_deg=spread)
        out.append(best)
    return out


# ---------------------------------------------------------------------------------------------- the whole survey


def place(
    photos: list[Photo],
    matches: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    bands: list[Band] | None = None,
    *,
    workers: int = 4,
    log=lambda *_: None,
) -> tuple[list[Placement], dict]:
    """Place photographs whose positions, heights and headings are known roughly.

    ``matches`` are the point features of :func:`~posimap.photos.match.match_all`. With ``bands``, the seabed of every
    pair that may overlap is compared as well (:func:`~posimap.photos.match.match_seabed`). Returns the placements in
    the order of ``photos``, and a report.
    """
    n = len(photos)
    xy = np.array([(p.x, p.y) for p in photos])
    origin = np.round(xy.mean(0))
    level = [p.level_matrix() for p in photos]
    pairs = candidate_pairs(xy, np.array([p.ground_width for p in photos]))
    points = {}
    for (i, j), (a, b) in matches.items():
        s = np.full(len(a), SIGMA_POINT)
        points[i, j] = Tie(i, j, project(level[i], a), project(level[j], b), s)

    def thinned(land_sigma=None):
        """At most ``MAX_POINTS_PER_PAIR`` points of every pair, spread over its list."""
        for (i, j), t in points.items():
            k = np.linspace(0, len(t.p) - 1, min(len(t.p), MAX_POINTS_PER_PAIR)).astype(int)
            s = t.sigma[k]
            if land_sigma:
                a, b = matches[i, j]
                s = np.where(_on(bands[i], a[k]) & _on(bands[j], b[k]), s, land_sigma)
            yield Tie(i, j, t.p[k], t.q[k], s)

    # 1. turns and scales free: which way did each flight really point?
    net = Network(xy - origin, direction([on_map(p) or 0.0 for p in photos]))
    X = net.solve(list(thinned()), 1e3, 1e3)
    flights = heading_corrections(photos, X, set(points))
    use = {f["flight"]: f for f in flights}
    recorded = np.array([on_map(p, use[p.flight]["source"]) or 0.0 for p in photos])
    expected = recorded + [use[p.flight]["correction_deg"] for p in photos]
    of = np.unique([p.flight for p in photos], return_inverse=True)[1]
    net = Network(net.position, direction(expected), pairs, of)

    # 2. near the corrected heading: drop pairs of photographs that do not fit into the network
    matched = len(points)
    for _ in range(4):
        X = net.solve(list(thinned()), SIGMA_SHAPE, SIGMA_SHAPE)
        bad = [p for p, t in points.items() if np.median(errors(X, t)) > MAX_PAIR_ERROR]
        if not bad:
            break
        for p in bad:
            del points[p]
    report = dict(pairs=len(pairs), pairs_by_points=matched, pairs_by_points_kept=len(points), flights=flights)

    # 3. the seabed
    seabed: dict[tuple[int, int], Tie] = {}
    if bands is not None:
        X, seabed, more = _refine(net, X, list(thinned(SIGMA_LAND)), bands, level, pairs, workers, log)
        report.update(more)

    # 4. what holds each photograph, and how well
    expected = np.degrees(np.arctan2(-net.prior[:, 1], net.prior[:, 0]))
    for k, f in enumerate(flights):
        f["first_estimate_deg"] = f["correction_deg"]
        f["correction_deg"] = float(_wrap(expected - recorded)[of == k][0])
        log(f"flight {f['flight']}: heading off by {f['correction_deg']:.1f} degrees")
    near, count = [[] for _ in photos], np.zeros((n, 2), int)
    for kind, group in enumerate((points, seabed)):
        for (i, j), t in group.items():
            for k in (i, j):
                count[k, kind] += 1
                near[k].append(float(np.median(errors(X, t))))
    report["error_points_m"] = _spread([np.median(errors(X, t)) for t in points.values()])
    report["error_seabed_m"] = _spread([e for t in seabed.values() for e in errors(X, t)])
    out = []
    for k, p in enumerate(photos):
        how = "points" if count[k, 0] else "seabed" if count[k, 1] else "position"
        out.append(
            Placement(
                p,
                tuple(origin),
                similarity(X[k]) @ level[k],
                how,
                int(count[k, 0]),
                int(count[k, 1]),
                float(np.median(near[k])) if near[k] else None,
            )
        )
        p.heading = (out[-1].heading - p.north) % 360
    report["placed_by"] = {h: sum(q.how == h for q in out) for h in ("points", "seabed", "position")}
    report["moved_m_median"] = float(np.median(np.hypot(*(X[:, 2:] - net.position).T)))
    return out, report


def _spread(values) -> dict | None:
    return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90))) if len(values) else None


def _on(band: Band, uv: np.ndarray) -> np.ndarray:
    """Whether image coordinates fall on usable water."""
    h, w = band.usable.shape
    c = np.clip((uv * (w, h)).astype(int), 0, (w - 1, h - 1))
    return band.usable[c[:, 1], c[:, 0]]


def _refine(net: Network, X, points: list[Tie], bands, level, pairs, workers: int, log):
    """Rounds of seabed matching and solving, with three tests that keep wrong matches out."""
    start, banned, dropped = X, set(), 0
    ties: dict[tuple[int, int], Tie] = {}

    def solve():
        return net.solve(points + list(ties.values()), SIGMA_SCALE, SIGMA_TURN, SIGMA_NEIGHBOUR)

    for number, (search, tolerance, sigma, worst) in enumerate(ROUNDS, 1):
        last = number == len(ROUNDS)
        to_map = [similarity(x) @ m for x, m in zip(X, level)]
        back = [np.linalg.inv(similarity(x)) for x in X]
        todo = [p for p in pairs if not banned & set(p)]

        def compare(pair, to_map=to_map, search=search, tolerance=tolerance):
            i, j = pair
            return match_seabed(bands[i], to_map[i], bands[j], to_map[j], search=search, tolerance=tolerance)

        with ThreadPoolExecutor(workers) as pool:
            found = list(pool.map(compare, todo))
        ties = {}
        for (i, j), m in zip(todo, found):
            if m is not None:  # kept as points of the photographs, so that they stay valid when the placement moves
                s = np.full(len(m[0]), sigma * np.sqrt(max(1.0, len(m[0]) / PIECES_PER_PAIR)))
                ties[i, j] = Tie(i, j, project(back[i], m[0]), project(back[j], m[1]), s)
        log(f"seabed, round {number} of {len(ROUNDS)}: {len(ties)} of {len(todo)} pairs share shapes")
        for _ in range(4):
            X = solve()
            bad = {p for p, t in ties.items() if np.median(errors(X, t)) > worst}
            odd = set()
            if last:  # the ties have settled: is any photograph pulled where it cannot be?
                scale = np.hypot(*X[:, :2].T)
                wrong = (scale < SCALE_RANGE[0]) | (scale > SCALE_RANGE[1]) | (np.abs(net.turn(X)) > MAX_TURN)
                wrong |= np.hypot(*(X[:, 2:] - start[:, 2:]).T) > MAX_MOVE
                odd = set(np.flatnonzero(wrong).tolist()) - banned
            if not bad and not odd:
                break
            dropped += len(bad)
            banned |= odd
            ties = {p: t for p, t in ties.items() if p not in bad and not banned & set(p)}
        X = solve()
    for p, t in list(ties.items()):
        keep = errors(X, t) < MAX_PIECE_ERROR
        if keep.sum() >= 3:
            ties[p] = Tie(t.i, t.j, t.p[keep], t.q[keep], t.sigma[keep])
        else:
            del ties[p]
    X = solve()
    report = dict(
        pairs_by_seabed=len(ties),
        pieces_of_seabed=int(sum(len(t.p) for t in ties.values())),
        pairs_by_seabed_dropped=dropped,
        photographs_kept_off_seabed=len(banned),
    )
    return X, ties, report
