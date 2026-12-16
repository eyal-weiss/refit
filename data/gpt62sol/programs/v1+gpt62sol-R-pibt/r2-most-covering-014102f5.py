import random
from collections import deque


memory = {}


def generate(order, step, view) -> None:
    order = tuple(order)
    if not order:
        return

    now = step.time
    n = step.n_agents
    states = [step.state(i) for i in range(n)]
    poses = tuple(state["pose"] for state in states)
    distances = [state["dist"] for state in states]
    at_goal = [state["at_goal"] for state in states]
    active = [i for i in order if not at_goal[i]]
    rank = {i: k for k, i in enumerate(order)}
    areas = [agent["area"] for agent in view.agents]
    fixed = tuple(step.constrained())
    progress = (sum(min(d, view.INF) for d in distances), len(active))

    if memory.get("time") != now - 1:
        memory.clear()
        memory.update(
            previous=poses,
            configurations=deque(maxlen=12),
            trails=[deque(maxlen=8) for _ in range(n)],
            moved=[now] * n,
            best=progress,
            improved=now,
        )

    trails = memory["trails"]
    moved = memory["moved"]
    previous = memory["previous"]
    for i in order:
        if poses[i] != previous[i]:
            trails[i].append(previous[i])
            moved[i] = now

    configurations = memory["configurations"]
    repeats = configurations.count(poses)
    configurations.append(poses)
    memory.update(time=now, previous=poses)
    if progress < memory["best"]:
        memory.update(best=progress, improved=now)
    stalled = now - memory["improved"]
    recovering = stalled >= 10 or repeats >= 2

    origin, saved_paths, table = memory.get("schedule", (now, {}, None))
    offset = now - origin
    paths = {
        i: path for i, path in saved_paths.items()
        if path[min(offset, len(path) - 1)] == poses[i]
    }

    def next_pose(path, age):
        return path[min(age + 1, len(path) - 1)]

    def replay(routes, age):
        targets = {i: next_pose(path, age) for i, path in routes.items()}
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        mark = step.mark()
        pending = [(i, False) for i in reversed(order)]
        while pending:
            i, pushed = pending.pop()
            pose = targets[i]
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned != pose:
                    break
                continue
            if pushed and step.exhausted():
                break
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                break
            step.assign(i, pose)
            pending.extend((j, True) for j in reversed(tuple(blockers)))
        else:
            return True
        step.undo(mark)
        return False

    if len(paths) == n and replay(paths, offset):
        return

    cells_cache = {}

    def cells(i, pose):
        key = (i, pose)
        footprint = cells_cache.get(key)
        if footprint is None:
            footprint = view.cells(i, pose)
            cells_cache[key] = footprint
        return footprint

    live = {
        i: path for i, path in paths.items()
        if len(path) > offset + 1
    }
    interval = 2 if recovering or not live else 4

    if (
        active and not fixed and not step.exhausted()
        and now >= memory.get("search_at", now)
    ):
        round_number = memory.get("round", 0)
        mode = round_number % 4
        memory.update(round=round_number + 1, search_at=now + interval)
        owners = {cell: i for i in order for cell in cells(i, poses[i])}
        rng = random.Random(
            (now + 1) * 1000003 + 257 * n + 17 * view.width + view.height
        )

        if mode == 0:
            priority = sorted(order, key=lambda i: (-areas[i], rank[i]))
        elif mode == 1:
            priority = list(order)
        elif mode == 2:
            priority = sorted(order, key=lambda i: (-distances[i], rank[i]))
        else:
            priority = list(order)
            rng.shuffle(priority)

        def quality(routes, age):
            covered = 0
            eta = 0
            departures = 0
            uncovered = set()
            for i in active:
                path = routes.get(i)
                if path is None:
                    continue
                covered += 1
                eta += max(0, len(path) - 1 - age)
                target = next_pose(path, age)
                if target != poses[i]:
                    departures += 1
                    for cell in cells(i, target):
                        j = owners.get(cell)
                        if j is not None and j != i and j not in routes:
                            uncovered.add(j)
            return len(routes) == n, covered, -len(uncovered), -eta, departures

        def build(agent_order, retained, park_goals, delay):
            reservations = view.toolbox.new_table()
            routes = {}
            deadlines = {}
            positions = {i: k for k, i in enumerate(agent_order)}
            remaining = set(agent_order)
            active_left = len(active)
            failed = None

            def reserve(i, path):
                nonlocal active_left
                reservations.add_path(i, path)
                routes[i] = path
                remaining.discard(i)
                if not at_goal[i]:
                    active_left -= 1
                previous_pose = path[0]
                for arrival, pose in enumerate(path[1:19], 1):
                    if pose != previous_pose:
                        for cell in cells(i, pose):
                            j = owners.get(cell)
                            if j is not None and j != i and j in remaining:
                                deadlines[j] = min(deadlines.get(j, 19), arrival)
                    previous_pose = pose

            if park_goals:
                for i in order:
                    if at_goal[i]:
                        reserve(i, [poses[i]])
            for i, path in retained.items():
                reserve(i, path)

            limit = n if n <= 24 else (22 if recovering else 15)
            for _ in range(limit):
                if step.exhausted():
                    break
                eligible = [
                    i for i in remaining
                    if not at_goal[i] or i in deadlines or active_left == 0
                ]
                if not eligible:
                    break
                i = min(
                    eligible,
                    key=lambda j: (
                        deadlines.get(j, 19) > 4,
                        at_goal[j] and j not in deadlines,
                        deadlines.get(j, 19),
                        positions[j],
                    ),
                )
                remaining.remove(i)
                distance = min(distances[i], 90)
                cap = min(3200, 650 + 22 * distance + 12 * n)
                if park_goals:
                    cap = min(4200, cap + 700)
                path = reservations.path(i, poses[i], cap)
                if path is None:
                    if failed is None or (at_goal[failed] and not at_goal[i]):
                        failed = i
                    continue

                if delay and not routes and len(path) > 1:
                    occupied = any(
                        owners.get(cell, i) != i for cell in cells(i, path[1])
                    )
                    if occupied:
                        path = [poses[i]] * delay + list(path)
                reserve(i, path)

            return routes, reservations, failed

        reset = repeats >= 2 and mode == 2
        retained = {}
        if not reset:
            retained = {i: path[offset:] for i, path in live.items()}
        best = quality({} if reset else paths, offset)

        park_goals = len(active) <= 4 and not retained and mode != 2
        hint = memory.get("failed")
        if recovering and hint in rank:
            priority = [hint] + [i for i in priority if i != hint]

        attempts = 2 if park_goals or (n <= 24 and (recovering or not live)) else 1
        for attempt in range(attempts):
            delay = 0 if park_goals or not recovering else 1 + mode % 2
            candidate, candidate_table, failed = build(
                priority, retained, park_goals, delay
            )
            memory["failed"] = failed
            value = quality(candidate, 0)
            if value > best:
                paths, table, origin, offset = candidate, candidate_table, now, 0
                best = value
                if len(paths) == n and replay(paths, offset):
                    memory["schedule"] = origin, paths, table
                    return
            if step.exhausted() or len(candidate) == n:
                break
            if failed is not None:
                priority = [failed] + [i for i in priority if i != failed]
            park_goals = False
            retained = {}

    memory["schedule"] = origin, paths, table
    targets = {i: next_pose(path, offset) for i, path in paths.items()}

    traffic = [{} for _ in range(4)]
    for i, path in paths.items():
        previous_pose = poses[i]
        for ahead, layer in enumerate(traffic, 1):
            pose = path[min(offset + ahead, len(path) - 1)]
            if pose != previous_pose:
                for cell in cells(i, pose):
                    layer[cell] = i
            previous_pose = pose
    has_traffic = any(traffic)

    options = {}
    ranked = {}

    def choices(i):
        if i in ranked:
            return ranked[i]
        if i not in options:
            options[i] = step.options(i)

        opts = options[i]
        target = targets.get(i)
        idle = max(0, now - moved[i] - 2)
        revisit = 2 + min(5, stalled // 5 + repeats + idle // 3)
        scored = []
        for baseline, k in enumerate(step.rank(i, opts)):
            option = opts[k]
            pose = option["pose"]
            delta = max(-3, min(3, option["dist"] - distances[i]))
            score = 8 * delta + min(5, option["blockers"])

            if option["wait"]:
                if at_goal[i]:
                    score -= 15
                else:
                    score += 2 + min(12, idle + 2 * repeats)
            else:
                score += revisit * trails[i].count(pose)
                if trails[i] and pose == trails[i][-1]:
                    score += 2

            if has_traffic and pose != target:
                footprint = cells(i, pose)
                exposed = False
                for layer, weight in zip(traffic, (14, 10, 5, 2)):
                    if any(layer.get(cell, i) != i for cell in footprint):
                        score += weight
                        exposed = True
                if exposed:
                    if not table.step_ok(i, poses[i], pose, offset):
                        score += 24
                    elif not table.step_ok(i, pose, pose, offset + 1):
                        score += 12

            scored.append((pose != target, score, baseline, option))

        scored.sort(key=lambda entry: entry[:3])
        ranked[i] = [entry[3] for entry in scored]
        return ranked[i]

    def constraint_key(i):
        if i not in options:
            options[i] = step.options(i)
        return len(options[i]), -areas[i], rank[i]

    def place(pending, root, checks_left):
        def resolve(todo, depth):
            nonlocal checks_left
            todo = tuple(
                i for i in dict.fromkeys(todo) if step.assigned(i) is None
            )
            if not todo:
                return True

            i = todo[0] if len(todo) == 1 else min(todo, key=constraint_key)
            rest = tuple(j for j in todo if j != i)
            pushed = i != root
            if pushed and (depth >= 96 or step.exhausted()):
                return False

            for option in choices(i):
                if pushed and option["wait"]:
                    continue
                if checks_left <= 0 or (pushed and step.exhausted()):
                    return False
                checks_left -= 1
                pose = option["pose"]
                ok, blockers = step.check(i, pose)
                if not ok or (blockers and step.exhausted()):
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if resolve(tuple(blockers) + rest, depth + 1):
                    return True
                step.undo(mark)
            return False

        return resolve(pending, 0)

    required = tuple(j for i in fixed for j in step.blockers_of(i))
    if required and not place(required, None, min(180, 60 + 4 * n)):
        return

    for i in order:
        if step.assigned(i) is not None:
            continue
        budget = 38 + 24 * (i in targets) + 30 * recovering
        if not step.exhausted() and place((i,), i, budget):
            continue
        ok, blockers = step.check(i, poses[i])
        if ok and not blockers:
            step.assign(i, poses[i])
