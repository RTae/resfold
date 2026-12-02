"""Count geometry defects against a fixed heavy-atom restraint universe."""

import math
from collections import defaultdict
from itertools import product
from numbers import Real

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or np.ma.isMaskedArray(values):
        raise ValueError(f"{name} must contain real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(float, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _restraints(rows, n, arity, name):
    if np.ma.isMaskedArray(rows):
        raise ValueError(f"{name} must not be masked")
    rows = np.asarray(rows, dtype=object)
    if rows.ndim != 2 or rows.shape[1] != arity + 2 or not len(rows):
        raise ValueError(f"{name} must be a nonempty table of width {arity + 2}")
    seen = set()
    for row in rows:
        indices = []
        for index in row[:arity]:
            if (isinstance(index, (bool, np.bool_)) or not isinstance(index, Real)
                    or not 0 <= index < n or index != int(index)):
                raise ValueError(f"invalid {name} index")
            indices.append(int(index))
        key = tuple(indices)
        key = min(key, key[::-1])
        if len(set(key)) != arity or key in seen:
            raise ValueError(f"repeated atom or duplicate row in {name}")
        seen.add(key)
        ideal, esd = row[arity:]
        for value in (ideal, esd):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"invalid {name} parameter")
        try:
            ideal, esd = float(ideal), float(esd)
        except OverflowError as exc:
            raise ValueError(f"invalid {name} parameter") from exc
        if not (0 < ideal < math.inf and 0 < esd < math.inf) or (arity == 3 and ideal > 180):
            raise ValueError(f"invalid {name} parameter")
        yield key, ideal, esd


def _angle(a, center, b):
    def scaled_vector(endpoint):
        vector = [x - y for x, y in zip(endpoint, center, strict=True)]
        scale = max(map(abs, vector))
        if not 0 < scale < math.inf:
            raise ValueError("degenerate or nonfinite angle vector")
        return [value / scale for value in vector]

    ux, uy, uz = scaled_vector(a)
    vx, vy, vz = scaled_vector(b)
    cross = math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
    return math.degrees(math.atan2(cross, ux * vx + uy * vy + uz * vz))


def _cell_neighbors(points, width):
    # Exact floor keeps bins valid even for negative coordinates and large offsets.
    width_num, width_den = width.as_integer_ratio()

    def cell(point):
        ratios = (value.as_integer_ratio() for value in point)
        return tuple((num * width_den) // (den * width_num) for num, den in ratios)

    cells = defaultdict(list)
    keys = [cell(point) for point in points]
    for i, key in enumerate(keys):
        cells[key].append(i)
    offsets = tuple(product((-1, 0, 1), repeat=3))

    def neighbors(i):
        x, y, z = keys[i]
        for dx, dy, dz in offsets:
            yield from cells.get((x + dx, y + dy, z + dz), ())

    return neighbors


def _pair_counts(xyz, points, radii, graph):
    n = len(points)
    eligible = n * (n - 1) // 2
    affected = 0
    width = 2 * max(radii)
    if not math.isfinite(width):
        raise ValueError("radii exceed the supported range")
    if width <= 0.8:
        neighbors = lambda i: ()  # noqa: E731
    elif cKDTree is not None and np.abs(xyz).max() < np.finfo(float).max / 2:
        tree = cKDTree(xyz)

        def neighbors(i):
            return tree.query_ball_point(xyz[i], width, p=math.inf)
    else:
        neighbors = _cell_neighbors(points, width)

    for i in range(n):
        # Retain only this atom's graph neighborhood, not a global pair set.
        excluded = frontier = {i}
        for _ in range(3):
            frontier = {j for k in frontier for j in graph[k]} - excluded
            excluded = excluded | frontier
            if not frontier:
                break
        eligible -= sum(j > i for j in excluded)
        for j in neighbors(i):
            if j > i and j not in excluded:
                cutoff = radii[i] + radii[j] - 0.8
                if cutoff > 0 and math.dist(points[i], points[j]) < cutoff:
                    affected += 1
    return affected, eligible


def _counts(affected, eligible):
    if not eligible:
        raise ValueError("geometry metric has no eligible observations")
    return {"affected": affected, "eligible": eligible, "fraction": affected / eligible}


def score_geometry(xyz, radii, bonds, angles):
    """Return severe clash, bond-distance, and bond-angle counts and fractions.

    Coordinates and radii are in angstroms. Restraint rows use zero-based atom
    indices, then an ideal and ESD (angstroms for bonds, degrees for angles).
    Bond order and angle endpoint order do not change row identity. Invalid
    inputs or empty metric denominators raise ValueError.
    """
    xyz = _real_array(xyz, "xyz")
    radii = _real_array(radii, "radii")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("xyz must have shape (N, 3) for N > 0")
    n = len(xyz)
    if radii.shape != (n,) or not (radii > 0).all():
        raise ValueError("radii must have shape (N,) and be positive")

    points = xyz.tolist()
    graph = [[] for _ in points]
    bond_affected = bond_eligible = angle_affected = angle_eligible = 0
    for (i, j), ideal, esd in _restraints(bonds, n, 2, "bonds"):
        graph[i].append(j)
        graph[j].append(i)
        distance = math.dist(points[i], points[j])
        if not math.isfinite(distance):
            raise ValueError("nonfinite bond distance")
        bond_affected += abs(distance - ideal) > 5 * esd
        bond_eligible += 1
    for (i, j, k), ideal, esd in _restraints(angles, n, 3, "angles"):
        angle_affected += abs(_angle(points[i], points[j], points[k]) - ideal) > 5 * esd
        angle_eligible += 1
    return {
        "atom_pair_clashes": _counts(*_pair_counts(xyz, points, radii.tolist(), graph)),
        "bond_distance_outliers": _counts(bond_affected, bond_eligible),
        "bond_angle_outliers": _counts(angle_affected, angle_eligible),
    }
