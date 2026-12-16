from itertools import permutations


memory = {}


def replan(view, state) -> dict | None:
    t = state["time"]
    n = view.n_agents
    poses = state["poses"]
    at_goal = state["at_goal"]
    current = list(state["order"])
    planned = state["planned"]
    unfinished = [i for i in current if not at_goal[i]]
    if not unfinished:
        return None

    first = t == 0 or not memory
    if first:
        distances = [view.dist(i, pose) for i, pose in enumerate(poses)]
        goal_masks = []
        goal_users = {}
        for i, agent in enumerate(view.agents):
            x, y, heading = agent["goal"]
            if heading is not None:
                headings = (heading,)
            elif agent["motion"] == "translate4":
                headings = (agent["start"][2],)
            else:
                headings = range(4)
            masks = {
                frozenset(view.cells(i, (x, y, h)))
                for h in headings
                if view.fits(i, (x, y, h))
            }
            goal_masks.append(masks)
            for cell in set().union(*masks):
                goal_users.setdefault(cell, []).append(i)

        before = [set() for _ in range(n)]
        pairs = {
            (i, j)
            for users in goal_users.values()
            for k, i in enumerate(users)
            for j in users[k + 1:]
        }
        for i, j in pairs:
            i_blocks = any(all(a & b for b in goal_masks[j]) for a in goal_masks[i])
            j_blocks = any(all(a & b for a in goal_masks[i]) for b in goal_masks[j])
            if i_blocks and not j_blocks:
                before[i].add(j)
            elif j_blocks and not i_blocks:
                before[j].add(i)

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
            goal_before=before,
            progress=t,
            last_move=t,
            last_full=t,
            full_count=0,
            churn=0,
            history=[],
        )

    distance = memory["distance"]
    moved = memory["moved"]
    gained = memory["gained"]
    tried = memory["tried"]
    focused = memory["focused"]
    attempts = memory["attempts"]
    area = memory["area"]

    for i, pose in enumerate(poses):
        if pose != memory["poses"][i]:
            memory["poses"][i] = pose
            moved[i] = memory["last_move"] = t
            distance[i] = view.dist(i, pose)
            if distance[i] < memory["best"][i]:
                memory["best"][i] = distance[i]
                gained[i] = memory["progress"] = t
                attempts[i] = 0
        if memory["at_goal"][i] and not at_goal[i]:
            memory["best"][i] = distance[i]
            gained[i] = t
            attempts[i] = 0
        memory["at_goal"][i] = at_goal[i]

    dirty = set(state["off_plan"])
    missing = set(state["unplanned"])
    troubled = {
        i for i in unfinished
        if i in dirty or i in missing or planned.get(i, 0) <= 0
    }
    following = len(unfinished) - len(troubled)
    if not first and not troubled and not dirty:
        return None

    retry = max(1, state["retry"])
    patience = max(9, min(22, 2 * retry + 2))
    quiet = t - memory["progress"]
    still = t - memory["last_move"]
    elapsed = t - state["last_plan"]
    used = state["time_used"]
    delay = retry
    if dirty and following:
        delay = min(retry, (1 if n <= 8 else 3) + memory["churn"] // 2)
    if n <= 4 and not following and used < 0.75:
        delay = min(delay, 6)
    if not first and elapsed < delay:
        return None

    rank = {i: k for k, i in enumerate(current)}
    reachable = [i for i in unfinished if i in troubled and distance[i] < view.INF]

    def repair_key(i):
        return at_goal[i], tried[i], gained[i], -area[i], rank[i]

    def focus_key(i):
        return focused[i], gained[i], -area[i], rank[i]

    focus = min(
        (i for i in reachable
         if t - gained[i] >= patience and t - focused[i] >= patience),
        key=focus_key,
        default=None,
    )
    since_full = t - memory["last_full"]
    full = first or (
        bool(reachable)
        and since_full >= 2 * patience
        and (
            following == 0
            or (2 * len(troubled) >= len(unfinished) and quiet >= patience)
            or quiet >= 3 * patience
        )
    )
    if reachable and n <= 4:
        full = full or (
            since_full >= max(6, min(patience, retry + 4))
            and (
                following == 0
                or (quiet >= patience and still >= 4)
                or (dirty and memory["churn"] >= 3 and quiet >= patience)
            )
        )
    elif reachable and n <= 7:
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
    if n == 1:
        return submit(current, False)
    if focus is not None:
        focused[focus] = t
        attempts[focus] += 1

    tb = view.toolbox
    standing = tb.new_table()
    for i in current:
        standing.add_path(i, [poses[i]])
    singles = {}
    links = {}

    def downhill(i, pose, d):
        return [
            p for p in view.neighbours(i, pose)
            if p != pose and view.dist(i, p) == d - 1
        ]

    def can_release(i):
        return at_goal[i] or i in troubled or t - moved[i] >= patience // 2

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
            if j not in singles:
                single = tb.new_table()
                single.add_path(j, [poses[j]])
                singles[j] = single
            if not singles[j].step_ok(i, a, b, 0):
                swept.add(j)
        return swept

    def dependencies(i):
        if i in links:
            return links[i]
        links[i] = ()
        if at_goal[i] or distance[i] >= view.INF:
            return ()

        a = poses[i]
        choices = downhill(i, a, distance[i])
        if any(standing.step_ok(i, a, b, 0) for b in choices):
            return ()
        groups = [tuple(sorted(blockers(i, a, b), key=rank.get)) for b in choices]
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
        result = []
        for root in priority:
            if root not in eligible or root in seen:
                continue
            stack = [(root, False)]
            while stack:
                i, finish = stack.pop()
                if finish:
                    result.append(i)
                elif i not in seen:
                    seen.add(i)
                    stack.append((i, True))
                    for j in reversed(dependencies(i)):
                        if j in eligible and j not in seen:
                            stack.append((j, False))
        result.extend(i for i in priority if at_goal[i])
        return result

    if not full:
        limit = min(8, max(4, 3 + n // 6))
        group = [focus]
        members = {focus}
        parked = {i for i in current if at_goal[i] and i not in dirty}

        if parked and used < 0.85:
            table = tb.new_table()
            for i in current:
                if i in parked:
                    table.add_path(i, [poses[i]])

            d = distance[focus]
            route = table.path(focus, poses[focus], 850)
            if route is None or len(route) - 1 > d + max(7, d // 3):
                options = []
                for prefer_turn in (False, True):
                    a = poses[focus]
                    remaining = d
                    touched = {}
                    for k in range(min(d, 64)):
                        choices = []
                        for b in downhill(focus, a, remaining):
                            hits = ()
                            if not table.step_ok(focus, a, b, 0):
                                hits = blockers(focus, a, b, parked)
                            score = (
                                sum(j not in touched for j in hits),
                                len(hits),
                                (a[2] != b[2]) != prefer_turn,
                                b,
                            )
                            choices.append((score, b, hits))
                        if not choices:
                            break
                        _, b, hits = min(choices, key=lambda choice: choice[0])
                        for j in hits:
                            touched.setdefault(j, k)
                        a = b
                        remaining -= 1

                    release = sorted(touched, key=lambda j: (touched[j], rank[j]))
                    options.append((remaining, len(release), release))

                _, _, release = min(options)
                slots = limit - 2 if following else limit - 1
                group.extend(release[:slots])
                members.update(release[:slots])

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
            at_goal[i], distance[i] >= view.INF, i not in troubled,
            -area[i], -distance[i], rank[i],
        ),
    )

    def put_first(i, order):
        return [i] + [j for j in order if j != i]

    def goal_order(priority):
        before = memory["goal_before"]
        if not any(before[i] for i in priority):
            return list(priority)
        left = list(priority)
        remaining = set(left)
        result = []
        while left:
            k = next(
                (k for k, i in enumerate(left) if before[i].isdisjoint(remaining)),
                0,
            )
            i = left.pop(k)
            remaining.remove(i)
            result.append(i)
        return result

    if focus is None:
        primary = clearance_order(hard_first)
    else:
        primary = [focus] + clearance_order([i for i in hard_first if i != focus])
    if used >= 0.78:
        return submit(primary, False)

    small = n <= 7
    paths = {}
    lower_bound = sum(distance[i] for i in unfinished)

    def probe(order, cap):
        table = tb.new_table()
        reserved = []
        missed = []
        total = detour = latest = moving = advance = 0
        bottleneck = None
        longest_delay = 0

        for i in order:
            if distance[i] >= view.INF:
                missed.append(i)
                continue
            if small:
                key = cap, tuple(reserved), i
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
            extra = arrival - distance[i]
            total += arrival
            detour += extra
            if not at_goal[i] and extra > longest_delay:
                bottleneck = i
                longest_delay = extra
            if small:
                reserved.append(i)
                latest = max(latest, arrival)
                if arrival and not at_goal[i]:
                    moving += 1
                    advance += distance[i] - view.dist(i, path[min(arrival, 10)])

        stranded = forced = 0
        if small:
            for i in missed:
                a = poses[i]
                if table.step_ok(i, a, a, 0):
                    continue
                forced += 1
                if not any(
                    b != a and table.step_ok(i, a, b, 0)
                    for b in view.neighbours(i, a)
                ):
                    stranded += 1

        return missed, total, detour, latest, moving, advance, stranded, forced, bottleneck

    def promote(result):
        missed = set(result[0])
        if not missed and result[-1] is not None:
            return put_first(result[-1], primary)
        order = sorted(
            current,
            key=lambda i: (
                at_goal[i], distance[i] >= view.INF, i not in missed,
                distance[i], rank[i],
            ),
        )
        return put_first(focus, order) if focus is not None and focus not in missed else order

    if not small:
        cap = min(650, max(220, 12500 // n))
        if used >= 0.55:
            cap = max(160, cap // 2)

        def dense_score(result):
            missed, _, detour, _, _, _, _, _, _ = result
            return len(missed), focus in missed, sum(area[i] for i in missed), detour

        result = probe(primary, cap)
        if not result[0] and result[1] <= lower_bound + 1:
            return submit(primary, False)

        best_order = primary
        best_result = result
        alternate = promote(result)
        parking_order = goal_order(primary)
        candidates = [alternate] if alternate != primary else []
        if parking_order != primary and parking_order != alternate:
            if not candidates or (first and n <= 20 and used < 0.40):
                candidates.append(parking_order)
        for order in candidates:
            result = probe(order, cap)
            if dense_score(result) < dense_score(best_result):
                best_result, best_order = result, order
            if not result[0] and result[1] <= lower_bound + 1:
                break
        return submit(best_order, False)

    shape = tuple(poses)
    repeats = {}
    if quiet >= patience or still >= 5:
        for stamp, old_shape, order in memory["history"]:
            if t - stamp <= 5 * patience and old_shape == shape:
                repeats[order] = repeats.get(order, 0) + 1

    def small_score(order, result):
        missed, total, _, latest, moving, advance, stranded, forced, _ = result
        return (
            bool(missed) and moving == 0,
            len(missed),
            stranded,
            focus in missed,
            forced,
            repeats.get(order, 0),
            -advance if missed else 0,
            total,
            latest,
        )

    def near_bound(order, result):
        return not result[0] and not repeats.get(order, 0) and result[1] <= lower_bound + 1

    cap = min(1400, max(500, view.width * view.height))
    primary = tuple(primary)
    result = probe(primary, cap)
    best_order = primary
    best_score = small_score(primary, result)
    if near_bound(primary, result):
        return submit(primary, False)

    base = unfinished + [i for i in current if at_goal[i]]
    candidates = []
    seen = {primary}

    def add_candidate(order):
        order = tuple(order)
        if order not in seen:
            seen.add(order)
            candidates.append(order)

    add_candidate(promote(result))
    add_candidate(goal_order(primary))
    add_candidate(base)
    add_candidate(sorted(base, key=lambda i: (at_goal[i], -distance[i], -area[i], rank[i])))
    add_candidate(hard_first)
    offset = memory["full_count"] % len(unfinished)
    roots = sorted(unfinished, key=lambda i: i not in result[0])
    if not result[0]:
        roots = unfinished[offset:] + unfinished[:offset]
    for root in roots:
        add_candidate(put_first(root, base))
    add_candidate(sorted(base, key=lambda i: (at_goal[i], distance[i], rank[i])))
    if n <= 4:
        for order in permutations(base):
            add_candidate(order)

    candidates.sort(key=lambda order: repeats.get(order, 0))
    if n <= 4 and first and used < 0.45:
        limit = len(candidates)
    elif used < 0.62:
        limit = 11 if n <= 4 else 6
    else:
        limit = 4 if n <= 4 else 3

    evaluated = [(best_score, primary)]
    for order in candidates[:limit]:
        result = probe(order, cap)
        score = small_score(order, result)
        evaluated.append((score, order))
        if score < best_score:
            best_score, best_order = score, order
        if near_bound(order, result):
            break

    if best_score[1] and used < 0.52 and (first or quiet >= patience):
        for _, order in sorted(evaluated)[:2]:
            result = probe(order, 3 * cap)
            score = small_score(order, result)
            if score < best_score:
                best_score, best_order = score, order
            if near_bound(order, result):
                break

    return submit(best_order, False)
