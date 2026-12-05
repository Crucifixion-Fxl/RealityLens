"""Boundary-constrained surface inference and camera-guided marking geometry."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from path3_v2_ground import CELL, REACH, SIZE


def sample(grid, points):
    cell = ((np.asarray(points) + REACH) / CELL - .5).astype(np.float32)
    # OpenCV rows are ego forward and columns are ego left.
    return cv2.remap(grid, cell[:, 1, None], cell[:, 0, None], cv2.INTER_LINEAR)[:, 0]


def unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-7)


def segments(lines):
    return np.concatenate([np.stack((p[:-1], p[1:]), axis=1) for p in lines]) if lines else np.empty((0, 2, 2))


def camera_edge(signed, starts, ends):
    delta = ends - starts
    side = np.column_stack((-delta[:, 1], delta[:, 0])) / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-7)
    a, b = (starts + ends) / 2 + .45 * side, (starts + ends) / 2 - .45 * side
    left, right = sample(signed, a), sample(signed, b)
    return ((left > .2) & (right < -.2)) | ((right > .2) & (left < -.2))


def boundaries(vectors, signed):
    lines = [p for label, score, p in vectors if label == "boundary" and score >= .30]
    if not lines:
        return lines, np.empty((0, 2, 2))
    end = [(i, j, p[j], unit(p[j] - p[1 if j == 0 else -2]))
           for i, p in enumerate(lines) for j in (0, -1)]
    used = set()
    for distance, i, j in sorted((np.linalg.norm(a[2] - b[2]), i, j)
                                 for i, a in enumerate(end) for j, b in enumerate(end[:i]) if a[0] != b[0]):
        if distance > 1.0:
            break
        if distance < .05 or i in used or j in used:
            continue
        _, _, a, da = end[i]
        _, _, b, db = end[j]
        direction = unit(b - a)
        if da @ direction < .84 or db @ -direction < .84:
            continue
        if camera_edge(signed, a[None], b[None])[0]:
            lines.append(np.array([a, b]))
            used.update((i, j))
    pairs = segments(lines)
    return lines, pairs[camera_edge(signed, pairs[:, 0], pairs[:, 1])]


def bracketed_road(road, other, support, wall):
    """Support short occlusions only where road is directly observed on both sides."""
    size = len(road)
    axis = (np.arange(size) + .5) * CELL - REACH
    reach = np.maximum(np.abs(axis[:, None]), np.abs(axis[None, :]))
    ego_gap = (np.abs(axis[:, None]) < 7.5) & (np.abs(axis[None, :]) < 5.0)
    seeds = (road >= .64) & support & (wall == 0)
    events = seeds | (other >= .34) | (wall > 0)
    coords = np.arange(size)[:, None]

    def opposing(anchors, stops, limit):
        low = np.maximum.accumulate(np.where(stops, coords, -size), axis=0)
        high = np.minimum.accumulate(np.where(stops, coords, 2 * size)[::-1], axis=0)[::-1]
        a = np.take_along_axis(anchors, low.clip(0, size - 1), axis=0)
        b = np.take_along_axis(anchors, high.clip(0, size - 1), axis=0)
        return a & b & (low >= 0) & (high < size) & ((high - low) * CELL <= limit)

    along = opposing(seeds, events, np.where(ego_gap, 13., 2.4))
    across = opposing(seeds.T, events.T, 2.4).T
    return (along | across) & ~support & (wall == 0) & (reach <= 30)


def surface(evidence, vectors):
    road, other, _ = np.moveaxis(evidence["posterior"].astype(np.float32), -1, 0)
    known = road + other
    axis = np.abs((np.arange(len(road)) + .5) * CELL - REACH)
    extent = np.maximum(axis[:, None], axis[None, :])
    far = np.clip((extent - 30) / (REACH - 30), 0, 1)
    observed = (known >= .33) & (evidence["weight"] >= .012) & (extent < REACH - .3)
    paintable = road > .45
    signed = road - other
    lines, snap = boundaries(vectors, signed)
    barrier = np.zeros_like(road, dtype=np.uint8)
    for line in lines:
        raster = np.rint(((line + REACH) / CELL - .5)[:, ::-1]).astype(np.int32)
        cv2.polylines(barrier, [raster], False, 1, thickness=1)
    bridged = bracketed_road(road, other, observed, barrier)
    support = observed | bridged
    probability = np.where(bridged, .91, road / np.maximum(known, 1e-7))
    known[bridged] = .48
    # The far edge requires direct camera support.
    eligible = support & ((far == 0) | (road >= .53 + .30 * far))

    ids = np.full(road.shape, -1, np.int32)
    vertices = np.arange(support.sum(), dtype=np.int32)
    ids[support] = vertices
    source, sink = len(vertices), len(vertices) + 1
    zero = np.zeros_like(vertices)
    p = np.clip(probability[support], .01, .99)
    confidence = .6 + .65 * known[support]
    nonroad = -np.log1p(-p) * confidence
    asphalt = -np.log(p) * confidence + .5 * far[support] + 8 * ~eligible[support]
    starts, ends = [source + zero, vertices], [vertices, sink + zero]
    capacities = [nonroad, asphalt]

    for grid, cost, wall in ((ids, known, barrier), (ids.T, known.T, barrier.T)):
        valid = (grid[:-1] >= 0) & (grid[1:] >= 0)
        a, b = grid[:-1][valid], grid[1:][valid]
        edge = (.30 + .45 * np.minimum(cost[:-1], cost[1:]))[valid]
        edge[(wall[:-1] | wall[1:])[valid] > 0] *= .025
        starts.extend((a, b))
        ends.extend((b, a))
        capacities.extend((edge, edge))
    shape = (sink + 1, sink + 1)
    graph = coo_matrix((np.rint(np.concatenate(capacities) * 1024).astype(np.int32),
                        (np.concatenate(starts), np.concatenate(ends))), shape=shape).tocsr()
    graph.eliminate_zeros()
    residual = graph - maximum_flow(graph, source, sink).flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, source, return_predecessors=False)
    labels = np.zeros(sink + 1, dtype=bool)
    labels[reachable] = True
    asphalt_mask = np.zeros_like(support)
    asphalt_mask[support] = labels[vertices]
    assert not (asphalt_mask & ~eligible).any()
    return asphalt_mask, support, snap, paintable


def polygons(mask, snap):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    tree = cKDTree(snap.mean(axis=1)) if len(snap) else None

    def metric(index):
        return (contours[index][:, 0, ::-1] + .5) * CELL - REACH

    def aligned(ring):
        vertices = np.asarray(ring.coords)
        if tree is None:
            return vertices
        _, candidates = tree.query(vertices, k=min(5, len(snap)))
        near = snap[candidates.reshape(len(vertices), -1)]
        start, end = near[:, :, 0], near[:, :, 1]
        vector = end - start
        offset = vertices[:, None] - start
        fraction = (offset * vector).sum(-1) / np.maximum((vector ** 2).sum(-1), 1e-8)
        hits = start + vector * fraction.clip(0, 1)[..., None]
        distances = np.linalg.norm(hits - vertices[:, None], axis=-1)
        index = distances.argmin(axis=1)
        close = distances.min(axis=1) < .39
        return np.where(close[:, None], hits[np.arange(len(vertices)), index], vertices)

    result = []
    for i, (_, _, child, parent) in enumerate(hierarchy):
        if parent >= 0 or len(contours[i]) < 3:
            continue
        holes = []
        while child >= 0:
            if len(contours[child]) >= 3:
                holes.append(metric(child))
            child = hierarchy[child, 0]
        shape = Polygon(metric(i), holes).buffer(0)
        for polygon in parts(shape):
            if polygon.area < .28:
                continue
            polygon = polygon.simplify(.13, preserve_topology=True)
            shell = aligned(polygon.exterior)
            inside = [aligned(ring) for ring in polygon.interiors]
            candidate = Polygon(shell, inside)
            if candidate.is_valid and candidate.area >= .65 * polygon.area and candidate.area <= 1.35 * polygon.area:
                polygon = candidate
            result.append(orient(polygon))
    return result


def parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if hasattr(geometry, "geoms"):
        return [polygon for child in geometry.geoms for polygon in parts(child)]
    return []


def paint_profile(points, paint):
    # Measure the line against its shoulders and allow a small localization error.
    tangent = np.gradient(points, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-6)
    near = np.stack([sample(paint, points + d * normal) for d in (-.14, 0, .14)], axis=1)
    shoulders = np.stack([sample(paint, points + d * normal) for d in (-.55, -.38, .38, .55)], axis=1)
    background = np.median(shoulders[..., 0], axis=1)
    best = near[np.arange(len(points)), np.argmax(near[..., 0], axis=1)]
    visible = (best[:, 2] > .045) & ((shoulders[..., 2] > .045).sum(axis=1) >= 2)
    white = (best[:, 0] > .46) & (best[:, 0] - background > .095)
    yellow = (best[:, 1] > .11) & (best[:, 0] > .35) & (best[:, 0] - background > .045)
    return visible, white | yellow, yellow


def divider(points, paint):
    line = LineString(points)
    distance = np.linspace(0, line.length, max(2, int(line.length / .15) + 1))
    points = np.array([line.interpolate(d).coords[0] for d in distance])
    visible, bright, yellow = paint_profile(points, paint)
    observed_paint = bright & visible
    is_yellow = observed_paint.sum() >= 5 and yellow[observed_paint].mean() > .5
    if visible.sum() >= 9 and observed_paint.sum() >= .72 * visible.sum():
        return [(line, is_yellow)]
    if observed_paint.sum() >= 4:
        # Visible dashes keep their measured phase across ticks. A one-cell gap is aliasing.
        connected = cv2.morphologyEx(observed_paint.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                                     np.ones((1, 3), np.uint8))[0].astype(bool)
        edges = np.flatnonzero(np.diff(np.r_[False, connected, False]))
        runs = [(lo, hi) for lo, hi in edges.reshape(-1, 2) if hi - lo >= 4]
        if runs and (visible & ~bright).sum() >= 5:
            return [(LineString(points[lo:hi]), is_yellow) for lo, hi in runs]
    # Unobservable dividers default to white, 3 m on / 3 m off, anchored in local metric axes.
    from shapely.ops import substring

    axis = np.argmax(np.abs(points[-1] - points[0]))
    if points[-1, axis] < points[0, axis]:
        line = LineString(points[::-1])
    offset = line.coords[0][axis] % 6
    return [(substring(line, max(start, 0), min(start + 3, line.length)), is_yellow)
            for start in np.arange(-offset, line.length, 6) if start + 3 > 0]


def crossing_axis(polygon, paint):
    coords = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(coords[:3], axis=0)
    ordered = sorted(edges, key=np.linalg.norm, reverse=True)
    center = np.array(polygon.centroid.coords[0])
    strengths = []
    for along, across in (ordered, ordered[::-1]):
        x = np.linspace(-.45, .45, max(6, int(np.linalg.norm(along) / .15)))
        y = np.linspace(-.35, .35, 7)
        points = center + x[:, None, None] * along + y[None, :, None] * across
        probe = sample(paint, points.reshape(-1, 2)).reshape(len(x), len(y), 3)
        profile = np.mean(probe[..., 0], axis=1)
        support = (probe[..., 2] > .04).mean()
        strengths.append(float(np.abs(np.diff(profile)).mean() * support))
    return unit(ordered[int(strengths[1] > max(.025, strengths[0] * 1.25))])


def markings(vectors, road, paint, paintable):
    if not road or not vectors:
        return []
    asphalt = unary_union(road)
    paint = paint.copy()
    paint[~paintable, 2] = 0
    result = []
    for label, score, points in vectors:
        if label == "divider" and score >= .30 and LineString(points).length > .75:
            for line, yellow in divider(points, paint):
                if line.length == 0:
                    continue
                ribbon = line.buffer(.075, cap_style=2, join_style=2).intersection(asphalt)
                result.extend((poly, "yellow" if yellow else "white", None) for poly in parts(ribbon))
        if label == "ped_crossing" and score >= .30:
            shape = Polygon(points).buffer(0).intersection(asphalt)
            for part in parts(shape):
                if part.area >= 1.5:
                    result.append((part, "zebra", crossing_axis(part, paint)))
    return result


def self_check():
    # A grass island and an open junction survive regularization, while the unsupported rim stays unknown.
    posterior = np.zeros((60, 60, 3), np.float16)
    posterior[:] = (0, .9, .1)
    posterior[2:-2, 15:40] = (.95, .03, .02)
    posterior[20:30, 37:57] = (.9, .05, .05)
    posterior[35:44, 22:30] = (.04, .90, .06)
    posterior[13:17, 22:30] = (0, 0, 1)
    posterior[[0, -1]] = (0, 0, 1)
    offset = (SIZE - 60) // 2
    fixture = np.pad(posterior, ((offset, offset), (offset, offset), (0, 0)))
    mask, supported, snap, _ = surface({"posterior": fixture, "weight": np.ones(fixture.shape[:2])}, [])
    mask = mask[offset:-offset, offset:-offset]
    supported = supported[offset:-offset, offset:-offset]
    assert mask[25, 45] and mask[15, 25] and not mask[38, 25] and not supported[0, 30]
    assert len(snap) == 0 and any(poly.interiors for poly in polygons(mask, snap))
