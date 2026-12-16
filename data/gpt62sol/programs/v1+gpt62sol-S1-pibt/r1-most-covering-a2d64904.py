import random


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    now = step.time
    poses = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())

    def follow(paths, offset):
        targets = {}
        for i, path in paths.items():
            if path[min(offset, len(path) - 1)] != poses[i]:
                return False
            targets[i] = path[min(offset + 1, len(path) - 1)]

        if any(step.assigned(i) != targets[i] for i in fixed):
            return False
        pending = [i for i in reversed(order) if targets[i] != poses[i]]
        for i in fixed:
            pending.extend(step.blockers_of(i))

        mark = step.mark()
        while pending:
            i = pending.pop()
            if step.assigned(i) is not None:
                continue
            if step.exhausted() or targets[i] == poses[i]:
                step.undo(mark)
                return False
            ok, blockers = step.check(i, targets[i])
            if not ok:
                step.undo(mark)
                return False
            step.assign(i, targets[i])
            pending.extend(blockers)
        return True

    full = memory.pop("full", None)
    if full is not None:
        origin, paths = full
        if now >= origin and follow(paths, now - origin):
            memory["full"] = full
            return

    distances = tuple(view.dist(i, pose) for i, pose in enumerate(poses))
    active = [i for i in order if distances[i] > 0]
    if not active and not fixed:
        return

    if "areas" not in memory:
        memory["areas"] = tuple(agent["area"] for agent in view.agents)
    areas = memory["areas"]
    crowded = n >= 96 and len(active) > 26
    calls = memory.get("calls", 0) + 1
    memory["calls"] = calls

    if memory.get("time") == now - 1:
        trails, lows, progress, history, previous = memory["history"]
        for i, pose in enumerate(poses):
            trail = trails[i]
            if pose != trail[-1]:
                trail.append(pose)
                if len(trail) > 10:
                    del trail[0]
            if distances[i] < lows[i] or previous[i] == 0:
                lows[i] = distances[i]
                progress[i] = now
    else:
        trails = [[pose] for pose in poses]
        lows = list(distances)
        progress = [now] * n
        history = []

    repeats = history.count(poses)
    departures = [
        after for before, after in zip(history, history[1:])
        if before == poses and after != poses
    ]
    history.append(poses)
    if len(history) > 16:
        del history[0]
    memory["time"] = now
    memory["history"] = (trails, lows, progress, history, distances)
    ages = [now - t for t in progress]
    stalled = repeats > 0 or any(ages[i] >= 7 for i in active[:5])

    origin, cached = memory.get("partial", (now, {}))
    offset = now - origin
    if (
        not fixed and not step.exhausted()
        and calls >= memory.get("next_batch", 1)
        and max(distances, default=0) < view.INF
    ):
        batch = memory.get("batch", 0)
        memory["batch"] = batch + 1
        interval = (19 if stalled else 39) if crowded else (6 if stalled else 13)
        memory["next_batch"] = calls + interval
        toolbox = view.toolbox
        cap = min(4200, max(950, 30 * (view.width + view.height)))
        if crowded:
            cap = min(cap, 2200)

        priority = list(order)
        if batch % 4 == 0:
            priority.sort(key=lambda i: (-distances[i], -areas[i]))
        elif batch % 4 == 2:
            priority.sort(key=lambda i: (-ages[i], -areas[i], -distances[i]))
        elif batch % 4 == 3:
            rng = random.Random(104729 * (now + 1) + 8191 * batch + n)
            rng.shuffle(priority)
        priority.sort(key=lambda i: distances[i] == 0)
        priority_index = {i: index for index, i in enumerate(priority)}

        def reserve(routes):
            table = toolbox.new_table()
            for i, path in routes.items():
                table.add_path(i, path)
            return table

        def extend(routes, table, queue, quota, failure_limit, search_cap):
            failed = []
            for i in queue:
                if len(routes) >= quota or step.exhausted():
                    break
                if i in routes:
                    continue
                path = table.path(i, poses[i], search_cap)
                if path:
                    table.add_path(i, path)
                    routes[i] = path
                else:
                    failed.append(i)
                    if len(failed) >= failure_limit:
                        break
            return failed

        def score(routes):
            return (
                sum(distances[i] > 0 for i in routes),
                len(routes),
                -sum(len(path) - 1 for path in routes.values()),
            )

        def contacts(i, guide, routes, table):
            hits = {}
            last = max(len(guide), max(map(len, routes.values()), default=1)) - 1
            for t in range(last):
                a = guide[min(t, len(guide) - 1)]
                b = guide[min(t + 1, len(guide) - 1)]
                if table.step_ok(i, a, b, t):
                    continue
                cells = set(view.cells(i, a))
                cells.update(view.cells(i, b))
                nearby = {
                    table.occupant(u, x, y)
                    for x, y in cells
                    for u in (t, t + 1)
                }
                for j in nearby:
                    if j is None or j == i or j not in routes:
                        continue
                    if j not in hits:
                        hits[j] = [t, 0]
                    hits[j][1] += 1
            return sorted(
                hits, key=lambda j: (hits[j][0], -hits[j][1], priority_index[j])
            )

        routes = {}
        if batch % 3 == 1 and offset >= 0:
            for i, path in cached.items():
                cursor = min(offset, len(path) - 1)
                if path[cursor] == poses[i]:
                    routes[i] = path[cursor:]

        if not routes and n >= 32 and len(active) <= 12 and batch % 2 == 0:
            routes = {i: [poses[i]] for i in order if distances[i] == 0}

        quota = n
        if crowded and batch % 3 != 0:
            quota = min(n, len(routes) + 44)
        table = reserve(routes)
        failed = extend(routes, table, priority, quota, 3 if crowded else 2, cap)
        if len(routes) == n and follow(routes, 0):
            memory["full"] = (now, routes)
            return

        best = routes
        best_score = score(routes)
        initial_failure = failed[0] if failed else None
        probes = {}
        seen = set()
        repairs = 0
        repair_limit = 2 if crowded else 5
        repair_cap = min(6000, cap + cap // 2)

        while failed and routes and repairs < repair_limit and not step.exhausted():
            i = failed[0]
            failed = failed[1:]
            if i not in probes:
                probes[i] = toolbox.new_table().path(i, poses[i], cap)
            guide = probes[i]
            if not guide:
                continue

            blockers = contacts(i, guide, routes, table)
            widths = (1, 4) if crowded else (1, 3, 7)
            for width in widths:
                if repairs >= repair_limit or step.exhausted():
                    break
                removed = tuple(blockers[:width])
                key = (i, removed)
                if not removed or key in seen:
                    continue
                seen.add(key)
                repairs += 1

                candidate = {
                    j: path for j, path in routes.items() if j not in removed
                }
                candidate_table = reserve(candidate)
                path = candidate_table.path(i, poses[i], repair_cap)
                if not path:
                    continue
                candidate_table.add_path(i, path)
                candidate[i] = path

                displaced = sorted(removed, key=priority_index.get)
                queue = displaced + priority
                missed = extend(
                    candidate, candidate_table, queue, quota, 2, repair_cap
                )
                if len(candidate) == n and follow(candidate, 0):
                    memory["full"] = (now, candidate)
                    return

                value = score(candidate)
                if value > best_score:
                    best, best_score = candidate, value
                if value[:2] >= score(routes)[:2]:
                    routes, table, failed = candidate, candidate_table, missed
                    break

        if (
            not crowded and initial_failure is not None and len(best) < n
            and not step.exhausted() and (n <= 28 or stalled)
        ):
            restart = [initial_failure] + [
                i for i in priority if i != initial_failure
            ]
            candidate = {}
            extend(candidate, toolbox.new_table(), restart, n, 1, repair_cap)
            if len(candidate) == n and follow(candidate, 0):
                memory["full"] = (now, candidate)
                return
            if score(candidate) > best_score:
                best = candidate

        if best:
            origin, cached, offset = now, best, 0
            memory["partial"] = (origin, cached)

    hints = {}
    if offset >= 0:
        for i, path in cached.items():
            for cursor in (offset, offset - 1):
                if 0 <= cursor < len(path) - 1 and path[cursor] == poses[i]:
                    if path[cursor + 1] != poses[i]:
                        hints[i] = path[cursor + 1]
                    break

    ranked = {}

    def choices(i):
        if i in ranked:
            return ranked[i]
        trail = trails[i]
        back = trail[-2] if len(trail) > 1 else None
        weight = 4 + min(8, ages[i] // 3 + 2 * repeats)
        moves = []
        for option in step.options(i):
            if option["wait"]:
                continue
            target = option["pose"]
            distance = option["dist"]
            if distance >= view.INF and distances[i] < view.INF:
                continue
            tried = sum(successor[i] == target for successor in departures)
            value = (
                8 * (distance - distances[i])
                + 2 * option["blockers"]
                + weight * min(3, trail.count(target))
                + (weight if target == back else 0)
                + 10 * min(3, tried)
                - (16 if target == hints.get(i) else 0)
            )
            moves.append((value, target, distance))
        moves.sort(key=lambda move: move[0])
        ranked[i] = moves
        return moves

    def push(pending, prescribed, budget):
        original = step.mark()
        stack = []
        attempts = 0
        while True:
            while pending is not None and step.assigned(pending[0]) is not None:
                pending = pending[3]
            if pending is None:
                return True

            i, dx, dy, remaining = pending
            targets = prescribed.get(i)
            if targets is None:
                x, y, _ = poses[i]
                moves = sorted(
                    choices(i),
                    key=lambda move: move[0] - 10 * (
                        dx * (move[1][0] - x) + dy * (move[1][1] - y)
                    ),
                )
                targets = [target for _, target, _ in moves]
            stack.append([i, remaining, iter(targets), None])

            while stack:
                frame = stack[-1]
                i, remaining, targets, branch = frame
                if branch is not None:
                    step.undo(branch)
                    frame[3] = None

                for target in targets:
                    if attempts >= budget or step.exhausted():
                        step.undo(original)
                        return False
                    attempts += 1
                    ok, blockers = step.check(i, target)
                    if not ok:
                        continue

                    frame[3] = step.mark()
                    step.assign(i, target)
                    pending = remaining
                    dx = target[0] - poses[i][0]
                    dy = target[1] - poses[i][1]
                    if len(blockers) > 1:
                        blockers = sorted(blockers, key=lambda j: (areas[j], -j))
                    for j in blockers:
                        pending = (j, dx, dy, pending)
                    break
                else:
                    stack.pop()
                    continue
                break
            else:
                step.undo(original)
                return False

    required = None
    for i in reversed(fixed):
        for j in step.blockers_of(i):
            required = (j, 0, 0, required)
    if required is not None and not push(required, {}, min(384, max(96, 2 * n))):
        return

    leader = next((i for i in active if step.assigned(i) is None), None)
    moved = required is not None
    for i in order:
        if step.exhausted():
            return
        if step.assigned(i) is not None or (distances[i] == 0 and i not in hints):
            continue
        explore = repeats > 0 or ages[i] >= 5
        targets = [
            target for _, target, distance in choices(i)
            if explore or distance < distances[i] or target == hints.get(i)
        ]
        budget = min(288, max(76, 2 * n)) if i == leader else (32 if crowded else 50)
        if targets and push((i, 0, 0, None), {i: targets}, budget):
            moved = True

    if not moved:
        for i in active:
            if step.exhausted():
                return
            if step.assigned(i) is not None:
                continue
            targets = [
                target for _, target, distance in choices(i)
                if distance >= distances[i] and target != hints.get(i)
            ]
            if targets and push((i, 0, 0, None), {i: targets}, 96):
                return
