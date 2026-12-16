memory = {
    "areas": None,
    "guides": [],
    "anchors": set(),
    "calls": 0,
    "last_call": 0,
    "last_depth": 0,
    "repairs": 0,
}


def generate(order, step, view) -> None:
    if not order:
        return

    n = step.n_agents
    agents = range(n)
    here = tuple(step.pose(i) for i in agents)
    fixed = tuple(step.constrained())
    depth = step.time
    memory["calls"] += 1
    if memory["areas"] is None:
        memory["areas"] = tuple(view.agents[i]["area"] for i in agents)
    areas = memory["areas"]

    def build_guide(repair):
        tb = view.toolbox
        distances = tuple(view.dist(i, here[i]) for i in agents)
        budget = (
            min(380000, 70000 + 7000 * n)
            if repair else min(760000, 140000 + 9000 * n)
        )

        def find(table, i, cap):
            nonlocal budget
            distance = distances[i]
            if distance >= view.INF:
                return None
            cap = min(budget, max(cap, 2 * distance + 80))
            if cap < max(120, distance + 1):
                return None
            budget -= cap
            path = table.path(i, here[i], cap)
            return tuple(path) if path is not None else None

        def reservations(paths):
            table = tb.new_table()
            for i, path in enumerate(paths):
                if path is not None:
                    table.add_path(i, path)
            return table

        def fill(paths, priority):
            table = reservations(paths)
            for i in priority:
                if paths[i] is not None:
                    continue
                cap = 1150 + 32 * min(distances[i], 75) + 120 * areas[i]
                path = find(table, i, cap)
                if path is not None:
                    paths[i] = path
                    table.add_path(i, path)
            return paths

        def score(paths):
            count = area = delay = 0
            for i, path in enumerate(paths):
                if path is not None:
                    count += 1
                    area += areas[i]
                    delay += len(path) - 1 - distances[i]
            return count, area, -delay

        empty = tb.new_table()
        solo = [
            (here[i],) if distances[i] == 0
            else find(empty, i, 700 + 20 * min(distances[i], 80))
            for i in agents
        ]
        base = sorted(
            agents, key=lambda i: (distances[i] == 0, -areas[i], -distances[i], i)
        )

        # A route crossing another agent's likely parking footprint gives
        # that route precedence when the owner could park before it passes.
        goal_cells = {}
        for i, path in enumerate(solo):
            if path is not None:
                for cell in view.cells(i, path[-1]):
                    goal_cells.setdefault(cell, []).append(i)

        precedes = [set() for _ in agents]
        incoming = [0] * n
        for i, path in enumerate(solo):
            if path is None:
                continue
            for t, pose in enumerate(path):
                for cell in view.cells(i, pose):
                    for j in goal_cells.get(cell, ()):
                        if j != i and t + 4 >= distances[j]:
                            precedes[i].add(j)
            for j in precedes[i]:
                incoming[j] += 1

        pending = base[:]
        traffic_order = []
        while pending:
            i = min(pending, key=lambda j: incoming[j])
            pending.remove(i)
            traffic_order.append(i)
            for j in precedes[i]:
                incoming[j] -= 1

        first_order, second_order = (
            (traffic_order, base) if repair % 2 == 0 else (base, traffic_order)
        )
        best = fill([None] * n, first_order)
        best_score = score(best)
        if best_score[0] == n:
            return best

        second_order = sorted(second_order, key=lambda i: best[i] is not None)
        paths = fill([None] * n, second_order)
        current_score = score(paths)
        if current_score > best_score:
            best, best_score = paths, current_score
        if best_score[0] == n:
            return best

        def conflict(i, path, table, other_length):
            parked = len(path) - 1
            for t in range(parked, other_length - 1):
                if not table.step_ok(i, path[-1], path[-1], t):
                    return 2
            for t in range(parked):
                if not table.step_ok(i, path[t], path[t + 1], t):
                    return 1
            return 0

        attempts = [0] * n
        paths = best
        for iteration in range(9 if repair else 15):
            if budget < 1600:
                break
            missing = [i for i in first_order if paths[i] is None and solo[i] is not None]
            if not missing:
                break
            i = min(missing, key=lambda j: attempts[j])
            attempt = attempts[i]
            attempts[i] += 1

            route = solo[i]
            if attempt and len(route) > 1:
                delay = (3, 6, 10, 15)[(attempt - 1) % 4]
                wait_at = 0 if attempt % 2 else (len(route) - 1) // 3
                route = route[:wait_at + 1] + (route[wait_at],) * delay + route[wait_at + 1:]

            scout = tb.new_table()
            scout.add_path(i, route)
            parked = []
            moving = []
            for j, path in enumerate(paths):
                if path is not None:
                    kind = conflict(j, path, scout, len(route))
                    if kind == 2:
                        parked.append(j)
                    elif kind == 1:
                        moving.append(j)
            displaced = parked + moving

            # First let space-time search absorb transient conflicts while
            # freeing the parking footprints that cut across the route.
            if attempt % 3 == 0 and len(displaced) > 1:
                drop = parked if parked and moving else displaced[:(len(displaced) + 1) // 2]
                trial = paths[:]
                for j in drop:
                    trial[j] = None
                alternate = find(reservations(trial), i, 3600 + 150 * areas[i])
                if alternate is not None:
                    route = alternate
                    scout = tb.new_table()
                    scout.add_path(i, route)
                    displaced = [
                        j for j in drop if conflict(j, paths[j], scout, len(route))
                    ]

            candidate = paths[:]
            candidate[i] = route
            for j in displaced:
                candidate[j] = None
            priority = sorted(first_order, key=lambda j: paths[j] is None)
            if iteration % 3 == 2:
                priority = first_order
            paths = fill(candidate, priority)
            current_score = score(paths)
            if current_score > best_score:
                best, best_score = paths, current_score
                if best_score[0] == n:
                    break
            elif current_score[0] < best_score[0] - 2:
                paths = best

        return best

    def save_guide(paths):
        ids = tuple(i for i in agents if paths[i] is not None)
        if not ids:
            return
        frames = []
        indices = {}
        ends = tuple(len(paths[i]) - 1 for i in ids)
        for t in range(max(ends) + 1):
            frame = tuple(paths[i][min(t, end)] for i, end in zip(ids, ends))
            previous = indices.get(frame)
            if previous is None:
                indices[frame] = len(frames)
                frames.append(frame)
            else:
                for dropped in frames[previous + 1:]:
                    del indices[dropped]
                del frames[previous + 1:]
        memory["guides"].append((depth, ids, frames, indices))

    def best_guide():
        selected = None
        best_match = (-1, False, 0)
        for anchor, ids, frames, indices in reversed(memory["guides"]):
            current = here if len(ids) == n else tuple(here[i] for i in ids)
            exact = indices.get(current)
            if exact is not None:
                match = (len(ids), True, len(ids))
                t = exact
            else:
                t = min(max(0, depth - anchor), len(frames) - 1)
                aligned = sum(a == b for a, b in zip(current, frames[t]))
                match = (aligned, False, len(ids))
            if match > best_match:
                best_match = match
                selected = (ids, frames, t, exact is not None, match[0])
            if match == (n, True, n):
                break
        return selected

    selected = best_guide()
    initial = not memory["anchors"]
    exact_full = selected is not None and selected[3] and len(selected[0]) == n
    repair = memory["repairs"]
    call_gap = memory["calls"] - memory["last_call"]
    can_repair = (
        not fixed and not exact_full and repair < 4
        and call_gap >= 24
        and (depth >= memory["last_depth"] + 6 + 2 * repair
             or call_gap >= 320 + 100 * repair)
        and here not in memory["anchors"]
    )
    if initial or can_repair:
        if not initial:
            memory["repairs"] += 1
        memory["anchors"].add(here)
        memory["last_call"] = memory["calls"]
        memory["last_depth"] = depth
        save_guide(build_guide(memory["repairs"]))
        selected = best_guide()

    preferred = [None] * n
    if selected is not None:
        ids, frames, t, exact, aligned = selected
        last = len(frames) - 1
        for k, i in enumerate(ids):
            if frames[t][k] == here[i]:
                target = frames[min(t + 1, last)][k]
                if target != here[i] or exact or 2 * aligned >= len(ids):
                    preferred[i] = target
            else:
                for delta in (-1, 1, -2, 2, -3, 3):
                    nearby = t + delta
                    if 0 <= nearby < last and frames[nearby][k] == here[i]:
                        target = frames[nearby + 1][k]
                        if target != here[i]:
                            preferred[i] = target
                            break

    pushes_left = min(160, 36 + 2 * n)
    ranked = {}

    def resolve(pending):
        nonlocal pushes_left
        for index, i in enumerate(pending):
            if step.assigned(i) is None:
                if pushes_left == 0 or step.exhausted():
                    return False
                pushes_left -= 1
                return push(i, pending[index + 1:], True)
        return True

    def ordered_blockers(blockers):
        ids = tuple(blockers)
        if len(ids) > 1:
            return tuple(sorted(ids, key=lambda i: (-areas[i], i)))
        return ids

    def place(i, pose, blockers, pending):
        if not blockers and not pending:
            step.assign(i, pose)
            return True
        mark = step.mark()
        step.assign(i, pose)
        if resolve(ordered_blockers(blockers) + pending):
            return True
        step.undo(mark)
        return False

    def push(i, pending, forced):
        target = preferred[i]
        tried = None
        if target is not None and (not forced or target != here[i]):
            ok, blockers = step.check(i, target)
            if ok:
                if place(i, target, blockers, pending):
                    return True
                tried = target

        if i not in ranked:
            options = step.options(i)
            distance = step.state(i)["dist"]
            x, y, _ = here[i]
            nudge = distance > 0 and (x + 3 * y + i + depth) % 5 == 0

            def cost(k):
                option = options[k]
                return (
                    8 * option["dist"]
                    + 2 * min(option["blockers"], 4)
                    + 9 * (nudge and option["wait"])
                    + option["turn"]
                )

            ranked[i] = (options, sorted(step.rank(i, options), key=cost), distance)

        options, ranking, distance = ranked[i]
        for k in ranking:
            option = options[k]
            pose = option["pose"]
            if pose == tried or (forced and option["wait"]):
                continue
            ok, blockers = step.check(i, pose)
            if ok:
                if place(i, pose, blockers, pending):
                    return True
            elif (
                not forced and option["turn"]
                and (option["dist"] < distance or pose == target)
                and pushes_left and not step.exhausted()
                and step.sweepers(i, pose) is not None
            ):
                mark = step.mark()
                blockers = step.clear(i, pose)
                if resolve(ordered_blockers(blockers) + pending):
                    return True
                step.undo(mark)
        return False

    if fixed:
        pending = dict.fromkeys(j for i in fixed for j in step.blockers_of(i))
        if not resolve(ordered_blockers(pending)):
            return

    for i in order:
        if step.assigned(i) is not None or push(i, (), False):
            continue
        ok, blockers = step.check(i, here[i])
        if not ok or not place(i, here[i], blockers, ()):
            return
