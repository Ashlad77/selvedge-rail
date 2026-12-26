"""Selvedge. Plan short urban rail networks from population alone.

Read two lists ('peaks' and 'people') and emit one connected graph. The
scorer, the reference railway and even the city's name are unavailable.
"""

import json
import math
import sys

import numpy as np
from numba import njit
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree


@njit
def measures(edges, plan, km, inverse, bias):
    """Unavoidable breaks by a low-link DFS, then all-pairs detour.

    A corridor between two peaks may bend at a degree-two stop. In the
    peak graph, the whole polyline is either a bridge or redundant.
    """
    n = inverse.shape[0]
    d = np.full((n, n), 1.0e6)
    adj = np.empty((n, n), np.int32)
    count = np.zeros(n, np.int32)
    length = 0.0
    for i in range(len(plan)):
        s = plan[i]
        if s < 0:
            continue
        a, b = edges[i]
        w = km[i, s]
        length += w
        d[a, b] = d[b, a] = w
        adj[a, count[a]] = b
        adj[b, count[b]] = a
        count[a] += 1
        count[b] += 1

    order = np.zeros(n, np.int32)
    low = np.zeros(n, np.int32)
    parent = np.full(n, -1)
    bridges = 0.0
    u, clock = 0, 1
    low[u] = order[u] = 1
    while u >= 0:
        if count[u] > 0:
            count[u] -= 1
            v = adj[u, count[u]]
            if not order[v]:
                parent[v] = u
                clock += 1
                low[v] = order[v] = clock
                u = v
            elif v != parent[u]:
                low[u] = min(low[u], order[v])
        else:
            v = parent[u]
            if v >= 0:
                if low[u] > order[v]:
                    bridges += d[u, v]
                low[v] = min(low[v], low[u])
            u = v
    if clock != n:
        return 1.0e6, 1.0, 1.0e6

    for i in range(n):
        d[i, i] = 0.0
    for k in range(n):
        for i in range(n):
            a = d[i, k]
            if a < 1.0e5:
                for j in range(n):
                    d[i, j] = min(d[i, j], d[k, j] + a)

    global_mean = inner_mean = 0.0
    for i in range(n):
        for j in range(i):
            stretch = d[i, j] * inverse[i, j]
            global_mean += stretch
            inner_mean += bias[i, j] * stretch
    stretch = max(2 * global_mean / (n * (n - 1)), inner_mean)
    return length, bridges, stretch


@njit
def shift(counts, channel, start, cells, residents, direction):
    """Increment or undo just the affected portion of the catchment."""
    if channel < 0:
        return 0.0
    delta = 0.0
    for p in range(start[channel], start[channel + 1]):
        k = cells[p]
        before = counts[k]
        counts[k] += direction
        if before == 0 or counts[k] == 0:
            delta += residents[k] * direction
    return delta


@njit
def loss(length, breaks, stretch, cover, goal, price, risk, direct):
    if length >= 1.0e6:
        return 1.0e8
    return (
        length
        + 3.6 * max(0.0, breaks - risk * length)
        + 690 * max(0.0, stretch - direct)
        + price * max(0.0, goal - cover)
    )


@njit
def search(
    edges,
    km,
    inverse,
    bias,
    residents,
    start,
    cells,
    neighbors,
    initial,
    goal,
    price,
    risk,
    direct,
    steps,
    seed,
):
    """Simulated annealing in the space of graphs and corridor shapes."""
    np.random.seed(seed)
    count = np.zeros(len(residents), np.int32)
    m, variants = km.shape
    plan = initial.copy()
    cover = 0.0
    for i, s in enumerate(plan):
        if s >= 0:
            cover += shift(count, i * variants + s, start, cells, residents, 1)
    a, b, d = measures(edges, plan, km, inverse, bias)
    best = plan.copy()
    best_cost = cost = loss(a, b, d, cover, goal, price, risk, direct)
    chosen = np.zeros(2, np.int32)
    wishes = np.zeros_like(chosen)
    old = np.zeros_like(chosen)

    for step in range(steps):
        phase = step / steps
        temp = 1.75 * math.exp(-4.2 * phase)
        edit = np.random.random()
        i = np.random.randint(m)
        chosen[0] = i
        if edit < 0.32:
            # Insert / erase
            n = 1
            wishes[0] = -1 if plan[i] >= 0 else 0
        elif edit < 0.72:
            # A bend, or a direct replacement of one.
            if plan[i] < 0:
                continue
            n = 1
            wishes[0] = np.random.randint(variants)
        else:
            # Move a corridor, often keeping one of its two ends.
            n = 2
            if edit < 0.95:
                j = neighbors[i, np.random.randint(1, neighbors[i, 0] + 1)]
            else:
                j = np.random.randint(m)
            if (plan[i] < 0) == (plan[j] < 0):
                continue
            chosen[1] = j
            wishes[0] = -1 if plan[i] >= 0 else 0
            wishes[1] = -1 if plan[j] >= 0 else 0

        if wishes[0] == plan[i]:
            continue
        trial = cover
        for k in range(n):
            p = chosen[k]
            old[k] = plan[p]
            if old[k] >= 0:
                trial += shift(count, p * variants + old[k], start, cells, residents, -1)
            plan[p] = wishes[k]
            if plan[p] >= 0:
                trial += shift(count, p * variants + plan[p], start, cells, residents, 1)
        a, b, d = measures(edges, plan, km, inverse, bias)
        c = loss(a, b, d, trial, goal, price, risk, direct)
        if c < cost or np.random.random() < math.exp((cost - c) / temp):
            cost = c
            cover = trial
            if c < best_cost:
                best_cost = c
                best = plan.copy()
        else:
            for k in range(n):
                p = chosen[k]
                if plan[p] >= 0:
                    shift(count, p * variants + plan[p], start, cells, residents, -1)
                plan[p] = old[k]
                if plan[p] >= 0:
                    shift(count, p * variants + plan[p], start, cells, residents, 1)
    return best, best_cost


def choices(xy, distances):
    """Delaunay plus local alternatives. The MST guarantees connectivity."""

    def pair(i, j):
        return (min(i, j), max(i, j))

    m = minimum_spanning_tree(distances).tocoo()
    tree = set(pair(i, j) for i, j in zip(m.row, m.col))
    net = set(tree)
    try:
        for tri in Delaunay(xy).simplices:
            net.update(pair(tri[k - 1], tri[k]) for k in range(3))
    except QhullError:
        pass
    for i, row in enumerate(distances):
        net.update(pair(i, j) for j in np.argsort(row, kind="stable")[1:7])
    edges = np.array(sorted(net), dtype=np.int32)
    initial = np.array([0 if tuple(e) in tree else -1 for e in edges], np.int32)
    touching = (edges[:, :, None, None] == edges.T[None, None, :, :]).any(axis=(1, 2))
    np.fill_diagonal(touching, False)
    out = np.zeros((len(edges), 1 + len(edges)), dtype=np.int32)
    for i, row in enumerate(touching):
        r = np.flatnonzero(row)
        out[i, 0] = len(r)
        out[i, 1 : 1 + len(r)] = r
    return edges, initial, out


def distance2(points, a, b):
    diff = b - a
    foot = np.clip(((points - a) * diff).sum(-1) / max(1.0e-12, diff @ diff), 0.0, 1.0)
    return ((points - a - foot[:, None] * diff) ** 2).sum(axis=-1)


def paint(xy, points, edges):
    """Index the cells served by each alternate path (conservative radius)."""
    tree = cKDTree(points)
    flat = []
    start = [0]
    # Tiny bends matter as much as large ones, especially near dense places.
    turns = [(0.5, 0.0)] + [
        (t, s * h)
        for h in (0.27, 0.56, 0.9, 1.3, 1.9)
        for t in (0.3, 0.5, 0.7)
        for s in (-1, 1)
    ]
    bends = np.empty((len(edges), len(turns), 2))
    km = np.empty((len(edges), len(turns)))
    for i, (u, v) in enumerate(edges):
        a, b = xy[u], xy[v]
        width = math.dist(a, b)
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / width
        box = np.array(sorted(tree.query_ball_point((a + b) / 2, width / 2 + 3.1)), int)
        q = points[box]
        for j, (t, h) in enumerate(turns):
            c = bends[i, j] = np.clip(a + (b - a) * t + normal * h, -30.0, 30.0)
            km[i, j] = math.dist(a, c) + math.dist(c, b)
            ok = np.minimum(distance2(q, a, c), distance2(q, c, b)) <= 0.9993**2
            ids = box[ok]
            flat.append(ids)
            start.append(start[-1] + len(ids))
    return bends, km, np.array(start, dtype=np.int32), np.concatenate(flat).astype(np.int32)


def target(xy, points, residents, millions):
    # Estimate effective cell area for the WorldPop grid. One pixel
    # subtends 30 arcseconds, so the east-west spacing depends on latitude.
    spacing = np.median(cKDTree(points).query(points, k=2)[0][:, 1])
    intensity = residents * millions * 1.0e6 / (spacing * 0.927)
    core = residents[intensity > 3500].sum()
    # Budget against the smaller network expected in diffuse settlements.
    center = np.average(points, axis=0, weights=residents)
    downtown = residents[np.linalg.norm(points - center, axis=1) < 10.0].sum()
    multiple = np.clip((0.376 - downtown) / 0.11, 0.0, 1.0) * np.clip(
        (13.0 - millions) / 6, 0.0, 1.0
    )
    # Broader medium-density ring in small, compact cities.
    middle = residents[intensity > 2300].sum()
    compact = np.clip((downtown - 0.43) / 0.1, 0.0, 1.0)
    town = 0.7 + min(0.0, 2.0 * (middle - 0.66))
    goal = np.clip(max(core + 0.016, compact * town), 0.54, 0.744) - min(
        0.143 * multiple, 0.19 * max(core - 0.35, 0.0) + 0.03
    )
    goal = max(0.53, goal)
    dens = np.sort(residents)[::-1]
    q = np.searchsorted(dens.cumsum(), goal)
    price = np.clip(0.255 * spacing / dens[q], 130.0, 1150.0)
    low = np.clip((4.5 - millions) / 1.75, 0.0, 1.0)
    economy = max(low, 0.54 * multiple)
    return goal, price, 0.022 + 0.209 * economy, 1.353 + 0.065 * economy


def hinges(a, b, cells, radius=0.9992):
    """Trial points on the near boundary of nearby catchment discs."""
    d = b - a
    sites = cells - a
    t = np.maximum(0.0, np.minimum(1.0, sites @ d / (d @ d)))
    feet = a + t[:, None] * d
    gap = np.linalg.norm(cells - feet, axis=1)
    take = (gap > radius) & (gap < 2.85) & (t > 0.01) & (t < 0.99)
    if not np.any(take):
        return np.empty((0, 2))
    # Refine each contact by minimizing the sum of its two travel legs.
    q = cells[take]
    delta = feet[take] - q
    theta = np.arctan2(delta[:, 1], delta[:, 0])

    def pt(h):
        return q + radius * np.column_stack((np.cos(h), np.sin(h)))

    step = 0.43
    for _ in range(7):
        p = pt(theta)
        x = p - a
        y = p - b
        g = x / np.maximum(0.0001, np.linalg.norm(x, axis=1)[:, None]) + y / np.maximum(
            0.0001, np.linalg.norm(y, axis=1)[:, None]
        )
        theta -= step * np.sign(g[:, 1] * np.cos(theta) - g[:, 0] * np.sin(theta))
        step *= 0.5
    return pt(theta)


@njit
def catchments(q, a, x, b):
    result = np.zeros((len(x), len(q)), np.int8)
    for i, middle in enumerate(x):
        for step in range(2):
            u = a if step == 0 else middle
            v = middle if step == 0 else b
            dx, dy = v[0] - u[0], v[1] - u[1]
            ll = max(0.000001, dx * dx + dy * dy)
            for j, pt in enumerate(q):
                w, h = pt[0] - u[0], pt[1] - u[1]
                t = max(0.0, min(1.0, (w * dx + h * dy) / ll))
                if (w - t * dx) ** 2 + (h - t * dy) ** 2 <= 0.9993**2:
                    result[i, j] = 1
    return result


def fringe(xy, points, residents, edges, bends, plan, goal, km, inverse, bias, limit):
    paths = {}
    cover = np.zeros(len(points), dtype=np.int32)
    hit = {}
    tree = cKDTree(points)
    live = np.flatnonzero(plan >= 0)

    def refresh(i):
        chain = paths[i]
        mask = set()
        for a, b in zip(chain, chain[1:]):
            ix = np.array(tree.query_ball_point((a + b) / 2, math.dist(a, b) / 2 + 1.02), int)
            mask.update(ix[distance2(points[ix], a, b) <= 0.9993**2])
        return np.array(sorted(mask), int)

    for i in live:
        a, b = xy[edges[i]]
        paths[i] = [a] + ([bends[i, plan[i]]] if plan[i] else []) + [b]
        hit[i] = refresh(i)
        cover[hit[i]] += 1
    current = residents[cover > 0].sum()

    variants = {}

    def proposals(i):
        chain = paths[i]
        options = []
        for j, (a, b) in enumerate(zip(chain, chain[1:])):
            w = math.dist(a, b)
            if w < 0.34:
                continue
            local = np.array(sorted(tree.query_ball_point((a + b) / 2, w / 2 + 3.1)), int)
            q = points[local]
            x = hinges(a, b, q)
            if not len(x):
                continue
            ac = np.linalg.norm(x - a, axis=1)
            bc = np.linalg.norm(x - b, axis=1)
            dl = ac + bc - w
            ok = (
                (np.minimum(ac, bc) > 0.14)
                & (dl < w * 0.36)
                & (np.max(abs(x), axis=1) < 30.01)
            )
            x = np.ascontiguousarray(x[ok])
            if not len(x):
                continue
            new = catchments(q, a, x, b)
            for t, (u, v) in enumerate(zip(chain, chain[1:])):
                if t != j:
                    new[:, distance2(q, u, v) <= 0.9993**2] = 1
            delta = new - np.isin(local, hit[i]).astype("i1")
            options.append((j, x, dl[ok], local, np.maximum(0, delta), np.minimum(0, delta)))
        return options

    # Greedily spend the remaining detour margin on small local bends.
    for i in live:
        variants[i] = proposals(i)
    for _ in range(270):
        if current >= goal:
            break
        best = 0.0
        add = (cover == 0) * residents
        remove = (cover == 1) * residents
        for i, options in variants.items():
            for j, x, dl, ids, plus, minus in options:
                gain = plus @ add[ids] + minus @ remove[ids]
                worth = gain / (0.026 + dl)
                k = int(worth.argmax())
                if worth[k] > best:
                    best = worth[k]
                    move = i, j, x[k], dl[k], gain[k]
        if best < 0.00005:
            break
        i, j, pivot, dl, gain = move
        km[i, plan[i]] += dl
        _, _, test = measures(edges, plan, km, inverse, bias)
        if test > limit:
            km[i, plan[i]] -= dl
            del variants[i]
            continue
        cover[hit[i]] -= 1
        paths[i].insert(j + 1, pivot)
        hit[i] = refresh(i)
        cover[hit[i]] += 1
        current = residents[cover > 0].sum()
        variants[i] = proposals(i)
    net = dict(nodes=xy.tolist(), links=[], peaks=list(range(len(xy))))
    for i in live:
        u, v = map(int, edges[i])
        for mid in paths[i][1:-1]:
            k = len(net["nodes"])
            net["nodes"].append(mid.tolist())
            net["links"].append([u, k])
            u = k
        net["links"].append([u, v])
    return net


@njit
def choose_branch(p, pop, served, a, b):
    """Try the shortest feeder to each remaining high demand catchment."""
    span = b - a
    best = 0.0
    line = -1
    alpha, xbest, ybest = 0.0, 0.0, 0.0
    for i in range(len(pop)):
        if served[i] or pop[i] < 2.0e-5:
            continue
        x, y = p[i]
        r = 1.0e4
        e = -1
        t0 = 0.0
        for j in range(len(a)):
            dx, dy = span[j]
            u = x - a[j, 0]
            v = y - a[j, 1]
            t = min(1.0, max(0.0, (u * dx + v * dy) / max(1.0e-12, dx * dx + dy * dy)))
            q = (u - t * dx) ** 2 + (v - t * dy) ** 2
            if q < r:
                r, e, t0 = q, j, t
        r = math.sqrt(r)
        if r < 0.9993:
            continue
        xx, yy = a[e] + span[e] * t0
        # Include the source cell, and check the entire new corridor.
        dx, dy = (x - xx) / r, (y - yy) / r
        length = max(0.17, r - 0.99915)
        gain = 0.0
        for j in range(len(pop)):
            if not served[j]:
                u = p[j, 0] - xx
                v = p[j, 1] - yy
                if abs(u) <= length + 1.0 and abs(v) <= length + 1.0:
                    t = max(0.0, min(length, u * dx + v * dy))
                    if (u - t * dx) ** 2 + (v - t * dy) ** 2 <= 0.9993**2:
                        gain += pop[j]
        worth = gain / (length + 0.11)
        if worth > best:
            best = worth
            line, alpha, xbest, ybest = e, t0, xx + dx * length, yy + dy * length
    return line, alpha, xbest, ybest


def feeders(net, points, residents, goal):
    nodes, links = net["nodes"], net["links"]
    served = np.zeros(len(points), dtype=bool)
    for a, b in links:
        served |= distance2(points, np.array(nodes[a]), np.array(nodes[b])) <= 0.9993**2
    order = np.argsort(-residents, kind="stable")
    for _ in range(360):
        if residents[served].sum() >= goal:
            break
        sp = np.array(nodes)[np.array(links)]
        subset = order[~served[order]][:1200]
        idx, t, x, y = choose_branch(
            points[subset], residents[subset], served[subset], sp[:, 0], sp[:, 1]
        )
        if idx < 0:
            break
        a, b = links[idx]
        start = sp[idx, 0] + t * (sp[idx, 1] - sp[idx, 0])
        if t < 1.0e-8:
            u = a
        elif t > 1 - 1.0e-8:
            u = b
        else:
            u = len(nodes)
            nodes.append(start.tolist())
            links[idx] = [a, u]
            links.append([u, b])
        links.append([u, len(nodes)])
        nodes.append([x, y])
        served |= distance2(points, start, np.array([x, y])) <= 0.9993**2
    return net


def trim(net, p, pop, goal):
    """Remove unneeded bends and prune terminal feeders.

    Only shorten chains or erase a spur with no peak beyond it. Maintain
    exact cell incidence counts so overlapping lines are paid for once.
    """
    xy = np.asarray(net["nodes"])
    protected = len(net["peaks"])
    neighbors = [set() for _ in xy]
    tree = cKDTree(p)
    counts = np.zeros(len(p), np.int32)
    cache = {}

    def served(a, b):
        u, v = min(a, b), max(a, b)
        if (u, v) not in cache:
            x, y = xy[u], xy[v]
            ix = sorted(tree.query_ball_point((x + y) / 2.0, math.dist(x, y) / 2.0 + 1.001))
            ix = np.asarray(ix, int)
            cache[u, v] = ix[distance2(p[ix], x, y) <= 0.9993**2]
        return cache[u, v]

    def alter(a, b, sign):
        counts[served(a, b)] += sign
        if sign == 1:
            neighbors[a].add(b)
            neighbors[b].add(a)
        else:
            neighbors[a].remove(b)
            neighbors[b].remove(a)

    for a, b in net["links"]:
        alter(a, b, 1)
    for _ in range(6):
        changes = 0
        for i in reversed(range(protected, len(xy))):
            points = sorted(neighbors[i])
            n = len(points)
            if n not in (1, 2):
                continue
            if n == 2 and points[0] in neighbors[points[1]]:
                continue
            for j in points:
                alter(i, j, -1)
            if n == 2:
                alter(*points, 1)
            if pop[counts > 0].sum() < goal:
                for j in points:
                    alter(i, j, 1)
                if n == 2:
                    alter(*points, -1)
            else:
                changes += 1
        if not changes:
            break
    keys = [i for i, adj in enumerate(neighbors) if adj]
    remap = {k: i for i, k in enumerate(keys)}
    net["nodes"] = xy[keys].tolist()
    net["links"] = [[remap[u], remap[v]] for u in keys for v in sorted(neighbors[u]) if u < v]
    return net


def rank(net, goal, p, pop, risk, direct):
    """Compare feasible candidates on the actual final graph."""
    from scipy.sparse.csgraph import shortest_path
    import networkx as nx

    xy = np.array(net["nodes"])
    n = len(net["peaks"])
    g = nx.Graph()
    g.add_nodes_from(range(len(xy)))
    served = np.zeros(len(p), bool)
    for a, b in net["links"]:
        g.add_edge(a, b, weight=math.dist(xy[a], xy[b]))
        served |= distance2(p, xy[a], xy[b]) <= 0.9993**2
    length = g.size(weight="weight")
    distances = shortest_path(
        nx.to_numpy_array(g), directed=False, indices=np.arange(n), method="D"
    )[:, :n]
    both = np.tril_indices(n, -1)
    ratios = distances[both] / cdist(xy[:n], xy[:n])[both]
    # Count only bridges in the peak-spanning subgraph.
    routes = g.copy()
    leaves = [u for u in routes if u >= n and routes.degree(u) <= 1]
    while leaves:
        a = leaves.pop()
        for v in routes[a]:
            if v >= n and routes.degree(v) == 2:
                leaves.append(v)
        routes.remove_node(a)
    loss_km = sum(routes[a][b]["weight"] for a, b in nx.bridges(routes))
    return (
        length
        + 6.0 * max(0.0, loss_km - risk * length)
        + 1100.0 * max(0.0, ratios.mean() - direct)
        + 3000.0 * max(0.0, goal - pop[served].sum())
    )


def route(city, steps=200000, starts=6):
    xy = np.array(city["peaks"], float)
    if len(xy) <= 2:
        return dict(
            nodes=xy.tolist(),
            links=[[0, 1]] if len(xy) == 2 else [],
            peaks=list(range(len(xy))),
        )
    p = np.array(city["people"], float)
    points = p[:, :2]
    total = p[:, 2].sum()
    residents = p[:, 2] / total
    dist = cdist(xy, xy)
    inv = 1 / np.maximum(dist, 0.01)
    # All pairs matter. Additionally stress-test the busier half of town.
    mass = np.exp(-np.arange(len(xy)) / (0.86 * len(xy)))
    bias = np.outer(mass, mass)
    bias /= np.tril(bias, -1).sum()
    edges, initial, neighbors = choices(xy, dist)
    bends, km, start, cells = paint(xy, points, edges)
    aims = target(xy, points, residents, total / 1.0e6)
    best_score = math.inf
    goal, price, risk, direct = aims
    # Build different corridors by changing the marginal price of coverage.
    # Put all of them through identical service checks, then compare total km.
    for i, weight in enumerate([0.45, 0.68, 0.87, 1.1, 0.53, 0.73][:starts]):
        candidate, _ = search(
            edges,
            km,
            inv,
            bias,
            residents,
            start,
            cells,
            neighbors,
            initial,
            goal,
            price * weight,
            risk,
            direct,
            steps,
            421 + i,
        )
        net = fringe(
            xy,
            points,
            residents,
            edges,
            bends,
            candidate,
            goal,
            km.copy(),
            inv,
            bias,
            direct + 0.04,
        )
        net = feeders(net, points, residents, goal)
        net = trim(net, points, residents, goal)
        score = rank(net, goal, points, residents, risk + 0.002, direct + 0.041)
        if score < best_score:
            best, best_score = net, score
    return best


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as src:
        network = route(json.load(src))
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump(network, out, separators=(",", ":"))
