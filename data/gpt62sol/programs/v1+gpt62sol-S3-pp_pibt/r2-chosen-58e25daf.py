from itertools import permutations

memory = {}


def replan(view, state) -> dict | None:
    t = state["time"]
    poses = state["poses"]
    at_goal = state["at_goal"]
    current = state["order"]
    planned = state["planned"]
    active = [i for i in current if not at_goal[i]]
    if not active:
        return None

    n = view.n_agents
    first = t == 0 or not memory
    if first:
        distances = [view.dist(i, pose) for i, pose in enumerate(poses)]
        memory.clear()
        memory.update(
            poses=list(poses),
            at_goal=list(at_goal),
            distance=distances,
            best=list(distances),
            area=[agent["area"] for agent in view.agents],
            moved=[t] * n,
            gained=[t] * n,
            tried=[-1] * n,
            focused=[-1] * n,
            attempts=[0] * n,
            progress=t,
            last_move=t,
            last_full=t,
            full_count=0,
            churn=0,
            history=[],
        )

    distances = memory["distance"]
    area = memory["area"]
    moved = memory["moved"]
    gained = memory["gained"]
    tried = memory["tried"]
    focused = memory["focused"]
    attempts = memory["attempts"]

    for i, pose in enumerate(poses):
        if pose != memory["poses"][i]:
            memory["poses"][i] = pose
            moved[i] = memory["last_move"] = t
            distance = view.dist(i, pose)
            distances[i] = distance
            if distance < memory["best"][i]:
                memory["best"][i] = distance
                gained[i] = memory["progress"] = t
                attempts[i] = 0
        if memory["at_goal"][i] and not at_goal[i]:
            gained[i] = t
            attempts[i] = 0
        memory["at_goal"][i] = at_goal[i]

    retry = max(1, state["retry"])
    patience = max(9, min(22, 2 * retry + 2))
    quiet = t - memory["progress"]
    still = t - memory["last_move"]
    elapsed = t - state["last_plan"]
    used = state["time_used"]
    dirty = set(state["off_plan"])
    troubled = {i for i in active if i in dirty or planned.get(i, 0) <= 0}
    following = len(active) - len(troubled)
    if quiet >= 2 * patience:
        troubled.update(i for i in active if t - moved[i] >= patience)

    if not first and not troubled and not dirty:
        return None

    delay = retry
    if dirty and following:
        delay = min(retry, (1 if n <= 8 else 3) + memory["churn"] // 2)
    if n <= 4 and not following and used < 0.75:
        delay = min(delay, 6)
    if not first and elapsed < delay:
        return None

    rank = {i: k for k, i in enumerate(current)}
    reachable = [i for i in troubled if distances[i] < view.INF]

    def repair_key(i):
        return at_goal[i], tried[i], gained[i], -area[i], rank[i]

    def focus_key(i):
        return focused[i], -area[i], gained[i], rank[i]

    focus = min(
        (
            i for i in reachable
            if t - gained[i] >= patience and t - focused[i] >= patience
        ),
        key=focus_key,
        default=None,
    )
    since_full = t - memory["last_full"]
    full = first or (
        bool(reachable)
        and since_full >= 2 * patience
        and (
            following == 0
            or (2 * len(troubled) >= len(active) and quiet >= patience)
            or quiet >= 3 * patience
        )
    )
    if reachable and n <= 7:
        if n <= 4:
            full = full or (
                since_full >= max(6, min(patience, retry + 4))
                and (
                    following == 0
                    or (quiet >= patience and still >= 4)
                    or (dirty and memory["churn"] >= 3 and quiet >= patience)
                )
            )
        else:
            full = full or (since_full >= patience and following == 0 and still >= 5)
    if full and not first and focus is None and reachable:
        focus = min(reachable, key=focus_key)

    def submit(order, keep):
        if keep:
            for i in order:
                tried[i] = t
        else:
            memory["last_full"] = t
            memory["full_count"] += 1
            if n <= 7:
                history = memory["history"]
                history.append((t, tuple(poses), tuple(order)))
                if len(history) > 12:
                    history.pop(0)
        if dirty and elapsed <= retry + 1:
            memory["churn"] += 1
        else:
            memory["churn"] = 0
        return {"order": list(order), "keep": keep}

    batch = min(6, max(2, 1 + n // 6))
    if not following:
        batch = min(10, batch + 4)
    elif used >= 0.75 or len(dirty) >= batch:
        batch = 1
    waiting = sorted((i for i in reachable if i not in dirty), key=repair_key)
    selected = dirty | set(waiting[:batch])

    if not full and focus is None:
        return submit(sorted(selected, key=repair_key), True) if selected else None

    if focus is not None:
        focused[focus] = t
        attempts[focus] += 1

    tb = view.toolbox
    standing = tb.new_table()
    for i in current:
        standing.add_path(i, [poses[i]])
    single = {}
    links = {}

    def can_release(i):
        return at_goal[i] or i in troubled or i in dirty or t - moved[i] >= patience // 2

    def blockers(i, a, b, eligible=None):
        body = view.cells(i, a) + view.cells(i, b)
        turning = a[2] != b[2]
        cells = body
        if turning:
            agent = view.agents[i]
            pad = max(agent["length"], agent["width"])
            x0 = max(0, min(x for x, y in body) - pad)
            x1 = min(view.width - 1, max(x for x, y in body) + pad)
            y0 = max(0, min(y for x, y in body) - pad)
            y1 = min(view.height - 1, max(y for x, y in body) + pad)
            cells = ((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))

        hits = {standing.occupant(0, x, y) for x, y in cells}
        hits.discard(None)
        hits.discard(i)
        if eligible is not None:
            hits.intersection_update(eligible)
        if not turning:
            return hits

        swept = set()
        for j in sorted(hits, key=rank.get):
            if j not in single:
                single[j] = tb.new_table()
                single[j].add_path(j, [poses[j]])
            if not single[j].step_ok(i, a, b, 0):
                swept.add(j)
        return swept

    def downhill(i, pose, distance):
        return [
            p for p in view.neighbours(i, pose)
            if p != pose and view.dist(i, p) < distance
        ]

    def dependencies(i):
        if i in links:
            return links[i]
        links[i] = ()
        if at_goal[i] or distances[i] >= view.INF:
            return ()

        groups = []
        for p in downhill(i, poses[i], distances[i]):
            hits = blockers(i, poses[i], p)
            if not hits:
                return ()
            groups.append(tuple(sorted(hits, key=rank.get)))
        if groups:
            links[i] = min(
                groups,
                key=lambda group: (
                    sum(not can_release(j) for j in group),
                    len(group),
                    sum(at_goal[j] for j in group),
                    tuple(rank[j] for j in group),
                ),
            )
        return links[i]

    def clearance_order(priority):
        eligible = {i for i in priority if not at_goal[i]}
        seen = set()
        order = []
        for root in priority:
            if root not in eligible or root in seen:
                continue
            stack = [(root, False)]
            while stack:
                i, finish = stack.pop()
                if finish:
                    order.append(i)
                elif i not in seen:
                    seen.add(i)
                    stack.append((i, True))
                    for j in reversed(dependencies(i)):
                        if j in eligible and j not in seen:
                            stack.append((j, False))
        order.extend(i for i in priority if at_goal[i])
        return order

    if not full:
        limit = min(7, max(3, 2 + n // 6))
        group = [focus]
        members = {focus}
        parked = [i for i in current if at_goal[i] and i not in dirty]

        if parked and used < 0.85:
            parked_set = set(parked)
            table = tb.new_table()
            for i in parked:
                table.add_path(i, [poses[i]])

            distance = distances[focus]
            route = table.path(focus, poses[focus], 750)
            if route is None or len(route) - 1 > distance + max(7, distance // 3):
                options = []
                for prefer_turn in (False, True):
                    a = poses[focus]
                    remaining = distance
                    touched = {}
                    for k in range(min(distance, 64)):
                        choices = []
                        for b in downhill(focus, a, remaining):
                            hits = ()
                            if not table.step_ok(focus, a, b, 0):
                                hits = blockers(focus, a, b, parked_set)
                            key = (
                                sum(j not in touched for j in hits),
                                len(hits),
                                (b[2] != a[2]) != prefer_turn,
                                b,
                            )
                            choices.append((key, b, hits))
                        if not choices:
                            break
                        _, b, hits = min(choices, key=lambda choice: choice[0])
                        for j in hits:
                            touched.setdefault(j, k)
                        a = b
                        remaining -= 1
                    if touched or remaining == 0:
                        release = sorted(touched, key=lambda j: (touched[j], rank[j]))
                        options.append((remaining, len(release), release))

                if options:
                    _, _, release = min(options)
                    release = release[:limit - 2]
                    group.extend(release)
                    members.update(release)

        cursor = 0
        while cursor < len(group) and len(group) < limit:
            i = group[cursor]
            cursor += 1
            for j in dependencies(i):
                if j not in members and can_release(j):
                    group.append(j)
                    members.add(j)
                    if len(group) == limit:
                        break

        priority = group + sorted(selected - members, key=repair_key)
        if attempts[focus] % 3 == 0:
            order = [focus] + clearance_order(priority[1:])
        else:
            order = clearance_order(priority)
        return submit(order, True)

    hard_first = sorted(
        current,
        key=lambda i: (
            at_goal[i], distances[i] >= view.INF, i not in troubled,
            -area[i], -distances[i], rank[i],
        ),
    )
    if focus is None:
        primary = clearance_order(hard_first)
    else:
        primary = [focus] + clearance_order([i for i in hard_first if i != focus])

    if used >= 0.78 or n == 1:
        return submit(primary, False)

    small = n <= 7
    paths = {}

    def probe(priority, cap):
        table = tb.new_table()
        reserved = []
        missed = []
        total = detour = latest = moving = advance = 0

        for i in priority:
            if distances[i] >= view.INF:
                missed.append(i)
                continue
            if small:
                key = (cap, tuple(reserved), i)
                if key not in paths:
                    paths[key] = table.path(i, poses[i], cap)
                path = paths[key]
            else:
                path = table.path(i, poses[i], cap)
            if path is None:
                missed.append(i)
                continue

            table.add_path(i, path)
            arrival = len(path) - 1
            total += arrival
            detour += arrival - distances[i]
            if small:
                reserved.append(i)
                latest = max(latest, arrival)
                if arrival and not at_goal[i]:
                    moving += 1
                    advance += distances[i] - view.dist(i, path[min(arrival, 10)])

        trapped = forced = 0
        if small:
            for i in missed:
                pose = poses[i]
                if table.step_ok(i, pose, pose, 0):
                    continue
                forced += 1
                if not any(
                    p != pose and table.step_ok(i, pose, p, 0)
                    for p in view.neighbours(i, pose)
                ):
                    trapped += 1

        return missed, total, detour, latest, moving, advance, trapped, forced

    def promote(missed):
        missed = set(missed)
        order = sorted(
            current,
            key=lambda i: (
                at_goal[i], distances[i] >= view.INF, i not in missed,
                distances[i], rank[i],
            ),
        )
        if focus is not None and focus not in missed:
            order = [focus] + [i for i in order if i != focus]
        return order

    if not small:
        cap = min(650, max(220, 12500 // n))
        if used >= 0.55:
            cap = max(160, cap // 2)

        def dense_score(result):
            missed, _, detour, _, _, _, _, _ = result
            return len(missed), focus in missed, sum(area[i] for i in missed), detour

        result = probe(primary, cap)
        alternate = promote(result[0])
        if alternate != primary and dense_score(probe(alternate, cap)) < dense_score(result):
            primary = alternate
        return submit(primary, False)

    shape = tuple(poses)
    repeats = {}
    if quiet >= patience or still >= 5:
        for stamp, old_shape, order in memory["history"]:
            if t - stamp <= 5 * patience and old_shape == shape:
                repeats[order] = repeats.get(order, 0) + 1

    def small_score(order, result):
        missed, total, _, latest, moving, advance, trapped, forced = result
        return (
            bool(missed) and moving == 0,
            len(missed),
            trapped,
            focus in missed,
            forced,
            repeats.get(order, 0),
            -advance if missed else 0,
            total,
            latest,
        )

    cap = min(1400, max(500, view.width * view.height))
    primary = tuple(primary)
    result = probe(primary, cap)
    best_order = primary
    best_score = small_score(primary, result)
    lower_bound = sum(distances[i] for i in active)
    if not result[0] and not repeats.get(primary, 0) and result[1] <= lower_bound + 1:
        return submit(primary, False)

    base = active + [i for i in current if at_goal[i]]
    candidates = []
    seen = {primary}

    def add_candidate(order):
        order = tuple(order)
        if order not in seen:
            seen.add(order)
            candidates.append(order)

    add_candidate(promote(result[0]))
    add_candidate(base)
    add_candidate(sorted(base, key=lambda i: (at_goal[i], -distances[i], -area[i], rank[i])))
    add_candidate(hard_first)
    offset = memory["full_count"] % len(active)
    for root in active[offset:] + active[:offset]:
        add_candidate([root] + [i for i in base if i != root])
    add_candidate(sorted(base, key=lambda i: (at_goal[i], distances[i], rank[i])))
    if n <= 4:
        for order in permutations(base):
            add_candidate(order)

    candidates.sort(key=lambda order: repeats.get(order, 0))
    if n <= 4 and first and used < 0.45:
        limit = len(candidates)
    elif used < 0.62:
        limit = 11 if n <= 4 else 5
    else:
        limit = 4 if n <= 4 else 3

    evaluated = [(best_score, primary)]
    for order in candidates[:limit]:
        result = probe(order, cap)
        score = small_score(order, result)
        evaluated.append((score, order))
        if score < best_score:
            best_score, best_order = score, order
        if not result[0] and not repeats.get(order, 0) and result[1] <= lower_bound + 1:
            break

    if best_score[1] and used < 0.52 and (first or quiet >= patience):
        for _, order in sorted(evaluated)[:2]:
            result = probe(order, 3 * cap)
            score = small_score(order, result)
            if score < best_score:
                best_score, best_order = score, order
            if not result[0] and result[1] <= lower_bound + 1:
                break

    return submit(best_order, False)
