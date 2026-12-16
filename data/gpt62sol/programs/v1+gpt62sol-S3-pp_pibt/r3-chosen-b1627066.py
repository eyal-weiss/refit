memory = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    order = state["order"]
    poses = state["poses"]
    at_goal = state["at_goal"]
    planned = state["planned"]
    active = [i for i in order if not at_goal[i]]
    if not active:
        return None

    fresh = t == 0 or not memory
    off = set(state["off_plan"])
    pending = [i for i in active if i in off or planned.get(i, 0) <= 0]
    healthy = len(active) - len(pending)
    retry = max(1, state["retry"])
    used = state["time_used"]

    if not fresh:
        if not pending and not off:
            return None
        if off:
            gap = min(6, 1 + n // 8)
            if healthy and len(off) >= 4:
                gap += 1
        else:
            gap = max(2, retry)
        if not healthy:
            gap = min(gap, 6)
        if used >= 0.72:
            gap += 2 + n // 12
        if t - state["last_plan"] < gap:
            return None

    inf = view.INF
    distance = [0 if at_goal[i] else view.dist(i, poses[i]) for i in range(n)]
    if fresh:
        memory.clear()
        memory.update(
            best=distance[:],
            progress=[t] * n,
            was_goal=list(at_goal),
            attempts=[0] * n,
            tried=[-1] * n,
            led=[-1] * n,
            last_full=t,
            full_round=0,
            last_probe=-1000,
            pair_cache={},
            area=[agent["area"] for agent in view.agents],
        )

    progress = memory["progress"]
    attempts = memory["attempts"]
    tried = memory["tried"]
    best = memory["best"]
    was_goal = memory["was_goal"]
    for i in order:
        if at_goal[i] or was_goal[i] or distance[i] < best[i]:
            best[i] = distance[i]
            progress[i] = t
            attempts[i] = 0
        was_goal[i] = at_goal[i]

    rank = {i: k for k, i in enumerate(order)}
    stalled = sorted(
        (
            i for i in pending
            if distance[i] < inf and attempts[i] >= 1
            and t - progress[i] >= max(4, min(12, retry))
        ),
        key=lambda i: (-attempts[i], progress[i], rank[i]),
    )

    full_gap = max(12, 2 * retry, 8 + n // 3)
    oldest = max((t - progress[i] for i in stalled), default=0)
    full = fresh or (
        bool(stalled)
        and t - memory["last_full"] >= full_gap
        and (
            (not healthy and oldest >= full_gap)
            or (healthy <= len(pending) and oldest >= 2 * full_gap)
            or oldest >= 3 * full_gap
        )
    )

    lead = None
    if full:
        selected = list(order)
        if not fresh:
            led = memory["led"]
            lead = min(stalled, key=lambda i: (led[i], -attempts[i], progress[i], rank[i]))
            led[lead] = t
    else:
        waiting = sorted(
            (i for i in pending if i not in off),
            key=lambda i: (distance[i] >= inf, tried[i], progress[i], rank[i]),
        )
        batch = min(5, 2 + n // 8)
        selected = [i for i in order if i in off]
        selected.extend(waiting[:max(1, batch - len(selected))])

    chosen = set(selected)
    roots = {i for i in stalled if i in chosen and attempts[i] >= 2}
    root_order = [i for i in stalled if i in roots][:2]
    roots = set(root_order)
    if lead is not None:
        roots.add(lead)

    def preferences():
        horizon = 72 if full else 48
        routes = {}
        cell_users = {}
        encounters = {}
        area = memory["area"]

        for i in order:
            d = distance[i]
            if d > horizon or d >= inf:
                continue

            route = [poses[i]]
            while d:
                pose = route[-1]
                nxt = next(
                    (
                        p for p in view.neighbours(i, pose)
                        if p != pose and view.dist(i, p) == d - 1
                    ),
                    None,
                )
                if nxt is None:
                    break
                route.append(nxt)
                d -= 1
            if d:
                continue
            routes[i] = route

            spans = {}

            def mark(cell, start, end):
                old = spans.get(cell)
                if old is not None:
                    start = min(start, old[0])
                    end = max(end, old[1])
                spans[cell] = (start, end)

            previous = []
            for k, pose in enumerate(route):
                cells = view.cells(i, pose)
                end = horizon + 1 if k == len(route) - 1 else k
                for cell in cells:
                    mark(cell, k, end)

                if k and pose[2] != route[k - 1][2]:
                    # Screen around the turn, then let the table check its sweep.
                    corners = previous + cells
                    xs, ys = zip(*corners)
                    for x in range(min(xs) - 1, max(xs) + 2):
                        for y in range(min(ys) - 1, max(ys) + 2):
                            mark((x, y), k - 1, k)
                previous = cells

            for cell, (start, end) in spans.items():
                users = cell_users.setdefault(cell, [])
                for j, other_start, other_end in users:
                    if not full and i not in roots and j not in roots:
                        continue
                    if start > other_end + 1 or other_start > end + 1:
                        continue
                    pair = (min(i, j), max(i, j))
                    first = max(start, other_start)
                    if first < encounters.get(pair, horizon + 2):
                        encounters[pair] = first
                users.append((i, start, end))

        pairs = sorted(
            encounters,
            key=lambda pair: (
                pair[0] not in roots and pair[1] not in roots,
                encounters[pair],
                -area[pair[0]] - area[pair[1]],
                pair,
            ),
        )
        tables = {}
        cache = memory["pair_cache"]
        if len(cache) > 256:
            cache.clear()
        cap = 1800 if n <= 8 else 1150
        budget = 7 if full and n <= 8 else 4
        searches = 0
        edges = []

        def reservations(i):
            if i not in tables:
                table = view.toolbox.new_table()
                table.add_path(i, routes[i])
                tables[i] = table
            return tables[i]

        def delay(i, table):
            path = table.path(i, poses[i], cap=cap)
            if path is None:
                return 20
            return min(12, max(0, len(path) - 1 - distance[i]))

        for i, j in pairs[:6 * budget]:
            key = (i, j, poses[i], poses[j])
            weight = cache.get(key)
            if weight is None:
                if searches >= budget:
                    continue
                first_table = reservations(i)
                route = routes[j]
                last_j = len(route) - 1
                end = max(len(routes[i]), len(route)) - 1
                conflict = any(
                    not first_table.step_ok(
                        j, route[min(k, last_j)], route[min(k + 1, last_j)], k
                    )
                    for k in range(end)
                )
                weight = 0
                if conflict:
                    searches += 1
                    weight = delay(i, reservations(j)) - delay(j, first_table)
                cache[key] = weight

            if weight > 0:
                edges.append((i, j, weight))
            elif weight < 0:
                edges.append((j, i, -weight))

        return edges

    edges = []
    if used < 0.76 and (
        full or (roots and t - memory["last_probe"] >= max(4, retry))
    ):
        memory["last_probe"] = t
        edges = preferences()

    if not full and roots:
        releases = sorted(
            (
                (i, j, weight) for i, j, weight in edges
                if i in roots and j not in chosen and j in planned and weight >= 2
            ),
            key=lambda edge: (-edge[2], -attempts[edge[0]], rank[edge[1]]),
        )
        added = 0
        for _, j, _ in releases:
            if j in chosen:
                continue
            chosen.add(j)
            selected.append(j)
            added += 1
            if added == 2:
                break

    links = {i: {} for i in selected}
    balance = dict.fromkeys(selected, 0)
    for i, j, weight in edges:
        if i in chosen and j in chosen:
            links[i][j] = weight
            links[j][i] = -weight
            balance[i] += weight
            balance[j] -= weight

    result = []
    if lead is not None:
        memory["full_round"] += 1
        if memory["full_round"] % 2 == 0:
            result.append(lead)
            selected.remove(lead)
            for j, weight in links[lead].items():
                balance[j] += weight
        else:
            balance[lead] += 4

    while selected:
        i = min(
            selected,
            key=lambda j: (
                distance[j] >= inf,
                -balance[j],
                at_goal[j],
                tried[j] if not full else 0,
                rank[j],
            ),
        )
        selected.remove(i)
        result.append(i)
        for j, weight in links[i].items():
            balance[j] += weight

    if full:
        memory["last_full"] = t
    for i in result:
        tried[i] = t
        if not at_goal[i]:
            attempts[i] += 1
    return {"order": result, "keep": not full}
