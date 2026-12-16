import heapq
import math


memory = {
    "calls": 0,
    "attempts": 0,
    "retry": 0,
    "planned": set(),
    "schedule": {},
    "frontier": None,
    "hints": {},
    "visits": {},
    "turns": {},
}


def generate(order, step, view):
    if not order:
        return

    agents = range(step.n_agents)
    fixed = tuple(sorted(step.constrained()))
    current = tuple(step.pose(i) for i in agents)
    schedule = memory["schedule"]
    memory["calls"] += 1

    if "areas" not in memory:
        memory["areas"] = tuple(agent["area"] for agent in view.agents)
    areas = memory["areas"]

    def blocker_order(blockers):
        return tuple(sorted(blockers, key=lambda i: (-areas[i], i)))

    forced = blocker_order({j for i in fixed for j in step.blockers_of(i)})

    def replay(destination):
        if any(step.assigned(i) != destination[i] for i in fixed):
            return False

        mark = step.mark()
        pending = list(reversed(forced))
        roots = iter(order)
        while True:
            pushed = bool(pending)
            i = pending.pop() if pushed else next(roots, None)
            if i is None:
                return True
            if step.assigned(i) is not None:
                continue
            if pushed and step.exhausted():
                break

            pose = destination[i]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                break
            step.assign(i, pose)
            pending.extend(reversed(blocker_order(blockers)))

        step.undo(mark)
        return False

    destination = schedule.get(current)
    if destination is not None and replay(destination):
        return

    def coordinate(attempt, seed_paths):
        distances = tuple(view.dist(i, current[i]) for i in agents)
        base_cost = sum(distances)
        if base_cost > 12000 or any(d >= view.INF for d in distances):
            return None

        toolbox = view.toolbox
        bits = tuple(1 << i for i in agents)
        footprints = [{} for i in agents]
        records = [{} for i in agents]
        radii = []
        for agent in view.agents:
            px, py = agent["pivot"]
            dx = max(abs(px), abs(agent["length"] - px))
            dy = max(abs(py), abs(agent["width"] - py))
            radii.append(math.ceil(math.hypot(dx, dy)) + 1)

        def footprint(i, pose):
            cache = footprints[i]
            box = cache.get(pose)
            if box is None:
                xs, ys = zip(*view.cells(i, pose))
                box = (min(xs), max(xs), min(ys), max(ys))
                cache[pose] = box
            return box

        def union(a, b):
            return (
                min(a[0], b[0]), max(a[1], b[1]),
                min(a[2], b[2]), max(a[3], b[3]),
            )

        def overlaps(a, b):
            return (
                a[0] <= b[1] and b[0] <= a[1]
                and a[2] <= b[3] and b[2] <= a[3]
            )

        route_id = 0

        def record(i, path):
            nonlocal route_id
            path = tuple(path)
            cached = records[i].get(path)
            if cached is not None:
                return cached

            boxes = []
            previous = envelope = footprint(i, path[0])
            for a, b in zip(path, path[1:]):
                following = footprint(i, b)
                box = union(previous, following)
                if a[2] != b[2]:
                    x, y, _ = a
                    radius = radii[i]
                    box = union(box, (x - radius, x + radius, y - radius, y + radius))
                boxes.append(box)
                envelope = union(envelope, box)
                previous = following
            boxes.append(previous)

            route_id += 1
            result = (route_id, path, boxes, envelope)
            records[i][path] = result
            return result

        def pair(i, j):
            return (i, j) if i < j else (j, i)

        conflict_cache = {}

        def comparisons(i, routes, others):
            aid, apath, aboxes, aenv = routes[i]
            aend = len(apath) - 1
            table = None
            for j in others:
                if i == j:
                    continue
                bid, bpath, bboxes, benv = routes[j]
                if not overlaps(aenv, benv):
                    yield j, None
                    continue

                key = pair(aid, bid)
                conflict = conflict_cache.get(key, -1)
                if conflict == -1:
                    conflict = None
                    bend = len(bpath) - 1
                    for t in range(max(aend, bend) + 1):
                        bt = min(t, bend)
                        if not overlaps(aboxes[min(t, aend)], bboxes[bt]):
                            continue
                        if table is None:
                            table = toolbox.new_table()
                            table.add_path(i, apath)
                        if not table.step_ok(j, bpath[bt], bpath[min(bt + 1, bend)], t):
                            conflict = t
                            break
                    if len(conflict_cache) < 48000:
                        conflict_cache[key] = conflict
                yield j, conflict

        routes = []
        for i in agents:
            if seed_paths is not None:
                routes.append(record(i, seed_paths[i]))
                continue

            pose = current[i]
            path = [pose]
            preference = i + attempt
            sign = 1 if preference % 2 else -1
            for distance in range(distances[i] - 1, -1, -1):
                heading = pose[2]
                candidates = (
                    p for p in view.neighbours(i, pose) if view.dist(i, p) == distance
                )
                pose = min(
                    candidates,
                    key=lambda p: (
                        p[2] != heading, (p[2] - preference) % 4,
                        sign * p[0], sign * p[1],
                    ),
                    default=None,
                )
                if pose is None:
                    return None
                path.append(pose)
            routes.append(record(i, path))

        conflicts = {}
        for i in agents:
            for j, conflict in comparisons(i, routes, range(i + 1, step.n_agents)):
                if conflict is not None:
                    conflicts[i, j] = conflict
        if not conflicts:
            return routes, conflicts

        searches = 0
        limit = min(360, 65 + 6 * step.n_agents) if attempt == 1 else min(
            200, 40 + 4 * step.n_agents
        )
        cap = min(6000, max(900, view.width * view.height * (1 + min(attempt, 4))))
        repairs = {}

        def impose(node, high, low):
            nonlocal searches
            priorities, old_routes, old_conflicts, cost, depth = node
            if priorities[high] & bits[low]:
                return None

            priorities = list(priorities)
            inherited = priorities[high] | bits[high]
            affected = [i for i in agents if i == low or priorities[i] & bits[low]]
            for i in affected:
                priorities[i] |= inherited
            affected.sort(key=lambda i: priorities[i].bit_count())

            routes = old_routes.copy()
            conflicts = old_conflicts.copy()
            for i in affected:
                ancestors = [j for j in agents if priorities[i] & bits[j]]
                if not any(pair(i, j) in conflicts for j in ancestors):
                    continue

                key = (i, tuple(routes[j][0] for j in ancestors))
                if key not in repairs:
                    if searches >= limit or step.exhausted():
                        return None
                    searches += 1
                    table = toolbox.new_table()
                    for j in ancestors:
                        table.add_path(j, routes[j][1])
                    path = table.path(i, current[i], cap)
                    repairs[key] = None if path is None else record(i, path)

                repair = repairs[key]
                if repair is None:
                    return None
                cost += len(repair[1]) - len(routes[i][1])
                routes[i] = repair

                for j, conflict in comparisons(i, routes, agents):
                    edge = pair(i, j)
                    if conflict is None:
                        conflicts.pop(edge, None)
                    elif priorities[i] & bits[j]:
                        return None
                    else:
                        conflicts[edge] = conflict

            return tuple(priorities), routes, conflicts, cost, depth + 1

        queue = []
        seen = set()
        serial = 0

        def enqueue(node):
            nonlocal serial
            priorities, routes, conflicts, cost, depth = node
            key = (priorities, tuple(route[0] for route in routes))
            if key in seen:
                return
            seen.add(key)
            first = min(conflicts.values())
            score = (
                6 * len(conflicts) + (cost - base_cost) // 3
                - min(first, 24) - min(depth, 32)
            )
            serial += 1
            heapq.heappush(queue, (score, -first, cost, serial, node))

        best = ((0,) * step.n_agents, routes, conflicts,
                sum(len(route[1]) - 1 for route in routes), 0)
        best_prefix = (min(conflicts.values()), -len(conflicts), -best[3])
        enqueue(best)
        expanded = 0
        while queue and expanded < 2 * limit and searches < limit and not step.exhausted():
            node = heapq.heappop(queue)[-1]
            expanded += 1
            conflicts = node[2]
            i, j = min(
                conflicts,
                key=lambda edge: (
                    conflicts[edge], -max(areas[edge[0]], areas[edge[1]]), edge,
                ),
            )
            degrees = [0] * step.n_agents
            for a, b in conflicts:
                degrees[a] += 1
                degrees[b] += 1
            if (2 * areas[j] - degrees[j], distances[j]) > (
                2 * areas[i] - degrees[i], distances[i]
            ):
                i, j = j, i

            for high, low in ((i, j), (j, i)):
                child = impose(node, high, low)
                if child is None:
                    continue
                remaining = child[2]
                if not remaining:
                    return child[1], remaining
                prefix = (min(remaining.values()), -len(remaining), -child[3])
                if prefix > best_prefix:
                    best, best_prefix = child, prefix
                enqueue(child)

        return best[1], best[2]

    frontier = memory["frontier"]
    warm = frontier is not None and frontier[0] == current
    if (
        not fixed and not step.exhausted() and memory["attempts"] < 7
        and (warm or (current not in memory["planned"] and memory["calls"] >= memory["retry"]))
    ):
        memory["planned"].add(current)
        memory["attempts"] += 1
        attempt = memory["attempts"]
        memory["retry"] = memory["calls"] + min(1600, 160 * attempt)
        if warm:
            memory["frontier"] = None
        result = coordinate(attempt, frontier[1] if warm else None)

        if result is not None:
            routes, conflicts = result
            paths = [route[1] for route in routes]
            hints = {}
            for i, path in enumerate(paths):
                for a, b in zip(path, path[1:]):
                    if a != b:
                        hints.setdefault((i, a), b)
            memory["hints"] = hints

            horizon = max(len(path) - 1 for path in paths)
            safe_steps = min(horizon, min(conflicts.values())) if conflicts else horizon
            safe_steps = min(safe_steps, 4096)
            if safe_steps:
                def configuration(t):
                    return tuple(path[min(t, len(path) - 1)] for path in paths)

                finish = configuration(safe_steps)
                if finish != current:
                    if len(schedule) + safe_steps > 4096:
                        schedule.clear()
                    schedule.pop(finish, None)
                    following = finish
                    seen = {finish}
                    for t in range(safe_steps - 1, -1, -1):
                        here = configuration(t)
                        if here not in seen:
                            schedule[here] = following
                            seen.add(here)
                        following = here

                    if safe_steps < horizon:
                        suffix = tuple(path[min(safe_steps, len(path) - 1):] for path in paths)
                        memory["frontier"] = (finish, suffix)

                    destination = schedule.get(current)
                    if destination is not None and replay(destination):
                        return

    hints = memory["hints"]
    visits = memory["visits"]
    counts = visits.get(current, {})
    staged = memory["turns"].get(current, {})
    cleared = {}

    def push(pending, pushed, depth):
        while pending and step.assigned(pending[0]) is not None:
            pending = pending[1:]
        if not pending:
            return True
        if pushed and (depth >= 72 or step.exhausted()):
            return False

        i, rest = pending[0], pending[1:]
        here = current[i]
        distance = view.dist(i, here)
        options = step.options(i)
        guide = hints.get((i, here))
        planned = destination[i] if destination is not None else None
        staged_turn = staged.get(i)

        def score(k):
            option = options[k]
            pose = option["pose"]
            delta = max(-3, min(3, option["dist"] - distance))
            cost = 12 * delta + 4 * min(4, option["blockers"])
            if option["wait"] and distance == 0:
                cost -= 5
            else:
                cost += min(16, 2 * counts.get((i, pose), 0))
                cost += 4 if option["wait"] else int(option["turn"])

            if pose == staged_turn:
                cost -= 22
            elif pose == planned:
                cost -= 18
            elif pose == guide:
                cost -= 8
            return cost

        for k in sorted(step.rank(i, options), key=score):
            option = options[k]
            if pushed and option["wait"]:
                continue
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            clearing = False
            if ok:
                if blockers and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
            elif (
                not pushed and option["turn"] and not step.exhausted()
                and (
                    option["dist"] < distance or pose == guide
                    or pose == planned or pose == staged_turn
                )
                and step.sweepers(i, pose)
            ):
                wait_ok, wait_blockers = step.check(i, here)
                if not wait_ok or wait_blockers or step.exhausted():
                    continue
                mark = step.mark()
                blockers = step.clear(i, pose)
                clearing = True
            else:
                continue

            if blockers is not None and push(blocker_order(blockers) + rest, True, depth + 1):
                if clearing:
                    cleared[i] = pose
                return True
            step.undo(mark)

        return False

    if forced and not push(forced, True, 0):
        return
    for i in order:
        if step.assigned(i) is None and not push((i,), False, 0):
            break

    if not fixed:
        if current not in visits and len(visits) >= 256:
            visits.clear()
        counts = visits.setdefault(current, {})
        for i in order:
            pose = step.assigned(i)
            if pose is not None and (pose != current[i] or view.dist(i, pose) != 0):
                key = (i, pose)
                counts[key] = min(8, counts.get(key, 0) + 1)

    if cleared:
        following = tuple(step.assigned(i) or current[i] for i in agents)
        if following != current:
            turns = memory["turns"]
            if len(turns) >= 256:
                turns.clear()
            turns.setdefault(following, {}).update(cleared)
