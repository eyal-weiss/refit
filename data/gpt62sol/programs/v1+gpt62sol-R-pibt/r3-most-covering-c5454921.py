memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    now = step.time
    poses = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())

    if memory.get("time") != now - 1:
        memory.clear()
    memory["time"] = now
    previous = memory.get("poses")
    memory["poses"] = poses

    departures = memory.setdefault("departures", {})
    if previous is not None:
        departures.pop(previous, None)
        departures[previous] = poses
        if len(departures) > 24:
            del departures[next(iter(departures))]
    old_departure = departures.get(poses)

    history = memory.setdefault("history", [])
    past = history[-10:]
    history.append(poses)
    if len(history) > 10:
        del history[0]

    offset = now - memory.get("origin", now)

    def at(path, t):
        return path[min(t, len(path) - 1)]

    paths = {
        i: path for i, path in memory.get("paths", {}).items()
        if at(path, offset) == poses[i]
    }
    memory["paths"] = paths

    def replay():
        checkpoint = step.mark()
        for root in order:
            pending = [root]
            while pending:
                i = pending.pop()
                if step.assigned(i) is not None:
                    continue
                if step.exhausted():
                    step.undo(checkpoint)
                    return i
                target = at(paths[i], offset + 1)
                ok, blockers = step.check(i, target)
                if not ok:
                    step.undo(checkpoint)
                    return i
                step.assign(i, target)
                pending.extend(blockers)
        return None

    if not fixed and len(paths) == n:
        failure = replay()
        if failure is None:
            return
        del paths[failure]

    inf = view.INF
    distances = [min(inf, view.dist(i, pose)) for i, pose in enumerate(poses)]
    if not fixed and not any(distances):
        return

    if "geometry" not in memory:
        areas = [view.agents[i]["area"] for i in range(n)]
        goals = [view.agents[i]["goal"] for i in range(n)]
        starts = [view.agents[i]["start"] for i in range(n)]
        dense = 10 * sum(areas) >= 3 * view.width * view.height
        weights = areas if dense else [1] * n
        dx = [goal[0] - start[0] for start, goal in zip(starts, goals)]
        dy = [goal[1] - start[1] for start, goal in zip(starts, goals)]
        drift = (
            sum(w * x for w, x in zip(weights, dx)),
            sum(w * y for w, y in zip(weights, dy)),
        )
        travel = sum(w * (abs(x) + abs(y)) for w, x, y in zip(weights, dx, dy))
        axis = int(abs(drift[1]) > abs(drift[0]))
        sign = 0
        if drift[axis] and 100 * abs(drift[axis]) >= 43 * travel:
            sign = 1 if drift[axis] > 0 else -1
        depth = [sign * goal[axis] for goal in goals]
        memory["geometry"] = areas, dense, axis, sign, depth

    areas, dense, axis, sign, depth = memory["geometry"]
    total = sum(distances)
    unfinished = sum(d > 0 for d in distances)
    if total < memory.get("best_total", total + 1) or unfinished < memory.get(
        "fewest_unfinished", unfinished + 1
    ):
        memory["progress"] = now
    memory["best_total"] = min(total, memory.get("best_total", total))
    memory["fewest_unfinished"] = min(
        unfinished, memory.get("fewest_unfinished", unfinished)
    )
    pressure = min(6, (now - memory["progress"]) // 4 + 2 * (old_departure is not None))

    options = {}

    def choices(i):
        if i not in options:
            options[i] = step.options(i)
        return options[i]

    def quality(bundle):
        coverage = risk = delay = 0
        for i, path in bundle.items():
            d = distances[i]
            if d:
                coverage += 22 + areas[i]
            delay += max(0, len(path) - 1 - d)
            if len(path) > 1 and path[1] != poses[i]:
                for option in choices(i):
                    if option["pose"] == path[1]:
                        risk += sum(j not in bundle for j in option["blocker_ids"])
                        break
        return len(bundle) == n, coverage - 3 * risk, len(bundle), -delay

    interval = 2 if not paths else 3 if pressure >= 2 else 5
    if (
        not fixed
        and not step.exhausted()
        and now - memory.get("last_plan", now - interval) >= interval
    ):
        memory["last_plan"] = now
        serial = memory.get("serial", 0)
        memory["serial"] = serial + 1
        toolbox = view.toolbox
        quota = 28000 + min(70000, 520 * n)
        base = max(500, min(2400, 24000 // n))
        incumbent = {i: path[min(offset, len(path) - 1):] for i, path in paths.items()}
        best = quality(incumbent)
        style = (serial // 4 + serial % 4) % 5

        if sign and style in (0, 3):
            priority = sorted(
                order,
                key=lambda i: (
                    distances[i] == 0, -(depth[i] // (3 if style == 0 else 1)),
                    -areas[i], -distances[i],
                ),
            )
        elif style == 1:
            priority = sorted(
                order, key=lambda i: (distances[i] == 0, -areas[i], -distances[i])
            )
        elif style == 4:
            priority = list(order)
        else:
            priority = sorted(
                order, key=lambda i: (distances[i] == 0, -distances[i], -areas[i])
            )

        def find(table, i, extra=0):
            nonlocal quota
            d = distances[i]
            if d >= inf or quota < 180:
                return None
            cap = min(5800, max(base, 20 * d + 220) + extra)
            if not d:
                cap = min(cap, 1350)
            cap = min(cap, quota)
            quota -= cap
            return table.path(i, poses[i], cap)

        def fill(table, bundle, agents):
            misses = []
            for i in agents:
                if i in bundle or distances[i] >= inf:
                    continue
                if quota < 180:
                    break
                path = find(table, i)
                if path is None:
                    misses.append(i)
                else:
                    table.add_path(i, path)
                    bundle[i] = path
            return misses

        if serial % 4 == 0 or 3 * len(incumbent) < n:
            candidate = {}
            fill(toolbox.new_table(), candidate, priority)
            score = quality(candidate)
            if score > best:
                incumbent, best = candidate, score

        if len(incumbent) < n and quota >= 900:
            tried = memory.setdefault("tried", {})
            guards = memory.setdefault("guards", {})
            missing = [i for i in priority if i not in incumbent and distances[i] < inf]
            if missing:
                focus = min(
                    missing,
                    key=lambda i: (distances[i] == 0, tried.get(i, -1)),
                )
                tried[focus] = now
                table = toolbox.new_table()
                for i, path in incumbent.items():
                    table.add_path(i, path)
                route = find(table, focus, 450)
                evicted = []

                if route is not None:
                    candidate = dict(incumbent)
                    candidate[focus] = route
                    table.add_path(focus, route)
                else:
                    scout = toolbox.new_table()
                    locked = ()
                    if serial % 3 != 2:
                        locked = tuple(j for j in guards.get(focus, ()) if j in incumbent)
                    for j in locked:
                        scout.add_path(j, incumbent[j])
                    if serial % 3 == 1:
                        for j in missing:
                            if j != focus:
                                scout.hold(j, poses[j], 2)
                    route = find(scout, focus, 700)
                    candidate = None

                    if route is None:
                        if locked:
                            guards[focus] = locked[1:]
                    else:
                        table = toolbox.new_table()
                        table.add_path(focus, route)
                        candidate = {focus: route}

                        def bounds(i, path):
                            x, y, _ = poses[i]
                            cells = view.cells(i, poses[i])
                            return (
                                min(p[0] for p in path) + min(c[0] for c in cells) - x,
                                max(p[0] for p in path) + max(c[0] for c in cells) - x,
                                min(p[1] for p in path) + min(c[1] for c in cells) - y,
                                max(p[1] for p in path) + max(c[1] for c in cells) - y,
                            )

                        left, right, bottom, top = bounds(focus, route)

                        def compatible(i, path):
                            x0, x1, y0, y1 = bounds(i, path)
                            if x0 > right or x1 < left or y0 > top or y1 < bottom:
                                return True
                            end = max(1, max(len(path), len(route)) - 1)
                            return all(
                                table.step_ok(i, at(path, t), at(path, t + 1), t)
                                for t in range(end)
                            )

                        for i, path in incumbent.items():
                            if compatible(i, path):
                                table.add_path(i, path)
                                candidate[i] = path
                            else:
                                evicted.append(i)

                if candidate is not None:
                    displaced = set(evicted)
                    repair_order = [i for i in priority if i in displaced] + missing
                    fill(table, candidate, repair_order)
                    unresolved = [i for i in evicted if i not in candidate]
                    if unresolved:
                        learned = list(guards.get(focus, ()))
                        for i in unresolved:
                            if i in learned:
                                learned.remove(i)
                            learned.append(i)
                        guards[focus] = tuple(learned[-4:])
                    score = quality(candidate)
                    if score > best:
                        incumbent = candidate

        paths, offset = incumbent, 0
        memory["paths"] = paths
        memory["origin"] = now
        if len(paths) == n:
            failure = replay()
            if failure is None:
                return
            del paths[failure]

    targets = {}
    arrivals = {}
    approaching = {}
    if not fixed:
        for i, path in paths.items():
            first = at(path, offset + 1)
            second = at(path, offset + 2)
            targets[i] = first
            if first != poses[i] or second != first:
                for cell in view.cells(i, first):
                    arrivals[cell] = i
            if second != first:
                for cell in view.cells(i, second):
                    approaching[cell] = i

    ranks = {}
    push_ranks = {}

    def ranked(i):
        if i in ranks:
            return ranks[i]
        current = poses[i]
        d = distances[i]
        recent = {}
        for age, configuration in enumerate(reversed(past), 1):
            pose = configuration[i]
            if pose != current:
                recent[pose] = recent.get(pose, 0) + (2 if age <= 3 else 1)

        entries = []
        opts = choices(i)
        for k in step.rank(i, opts):
            option = opts[k]
            pose = option["pose"]
            next_d = min(option["dist"], inf)
            dx = pose[0] - current[0]
            dy = pose[1] - current[1]
            score = 13 * (next_d - d) + (2 if dense else 3) * option["blockers"]
            if option["wait"]:
                if d:
                    score += 12 + pressure
            else:
                if next_d:
                    score += (2 + pressure) * min(5, recent.get(pose, 0))
                if sign and depth[i] > sign * current[axis]:
                    score -= 4 * sign * (dx if axis == 0 else dy)

            if d and old_departure is not None and pose == old_departure[i]:
                score += 5 + 2 * pressure
            if arrivals or approaching:
                cells = view.cells(i, pose)
                if any(arrivals.get(cell, i) != i for cell in cells):
                    score += 30
                if any(approaching.get(cell, i) != i for cell in cells):
                    score += 9
            if pose == targets.get(i):
                score -= 48
            entries.append((score, dx, dy, option))

        entries.sort(key=lambda entry: entry[0])
        ranks[i] = entries
        return entries

    def pushed(i, dx, dy):
        key = i, dx, dy
        if key not in push_ranks:
            weight = 10 if dense else 6
            moves = [entry for entry in ranked(i) if not entry[3]["wait"]]
            moves.sort(key=lambda e: e[0] - weight * (dx * e[1] + dy * e[2]))
            push_ranks[key] = moves
        return push_ranks[key]

    work = 0

    def resolve(pending, depth_left):
        nonlocal work
        while pending and step.assigned(pending[-1][0]) is not None:
            pending = pending[:-1]
        if not pending:
            return True
        if not depth_left or work <= 0 or step.exhausted():
            return False

        i, dx, dy, forced = pending[-1]
        rest = pending[:-1]
        entries = pushed(i, dx, dy) if forced else ranked(i)
        for _, vx, vy, option in entries:
            if work <= 0 or step.exhausted():
                break
            work -= 1
            target = option["pose"]
            ok, blockers = step.check(i, target)
            if not ok:
                continue
            checkpoint = step.mark()
            step.assign(i, target)
            todo = rest
            if blockers:
                hardest = sorted(
                    blockers, key=lambda j: (len(choices(j)), -areas[j], j), reverse=True
                )
                todo += tuple((j, vx, vy, True) for j in hardest)
            if resolve(todo, depth_left - 1):
                return True
            step.undo(checkpoint)
        return False

    if fixed:
        tasks = []
        for i in fixed:
            target = step.assigned(i)
            if target is not None:
                dx = target[0] - poses[i][0]
                dy = target[1] - poses[i][1]
                tasks.extend((j, dx, dy, True) for j in step.blockers_of(i))
        work = min(260, 85 + 10 * len(tasks))
        if not resolve(tuple(reversed(tasks)), 90):
            return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is None:
            work = 42 + 4 * areas[i] + 5 * pressure
            resolve(((i, 0, 0, False),), 90)
