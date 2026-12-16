memory = {}


def replan(view, state):
    t = state["time"]
    poses = state["poses"]
    done = state["at_goal"]
    order = state["order"]
    planned = state["planned"]
    n = view.n_agents

    if all(done):
        return None

    if not memory:
        distance = [0 if done[i] else view.dist(i, poses[i]) for i in range(n)]
        memory.update(
            poses=list(poses),
            distance=distance,
            best=distance.copy(),
            improved=[t] * n,
            debt=[0] * n,
            asked=[t] * n,
            probed=[-1] * n,
            last_probe=t,
            last_restart=t,
            progress=t,
            disruption=0,
        )
        return {"order": list(order), "keep": False}

    period = max(2, min(9, state["retry"]))
    used = state["time_used"]
    off = set(state["off_plan"])
    previous = memory["poses"]
    distance = memory["distance"]
    best = memory["best"]
    improved = memory["improved"]
    debt = memory["debt"]
    asked = memory["asked"]
    probed = memory["probed"]
    pending = []
    healthy = 0

    for i in order:
        pose = poses[i]
        if pose != previous[i]:
            previous[i] = pose
            distance[i] = 0 if done[i] else view.dist(i, pose)
            if distance[i] < best[i]:
                best[i] = distance[i]
                improved[i] = t
                memory["progress"] = t

        if done[i]:
            debt[i] = 0
        elif i in off or planned.get(i, 0) <= 0:
            pending.append(i)
            debt[i] = min(64, debt[i] + 1)
        else:
            healthy += 1
            debt[i] = max(0, debt[i] - 2)

    memory["disruption"] = memory["disruption"] + 1 if off else 0
    if not pending and not off:
        return None

    cascading = bool(off) and (
        t <= 2 * period
        or memory["disruption"] >= 2
        or len(off) >= max(2, (healthy + 2) // 3)
    )
    delay = 1 if off else period if healthy else min(3, period)
    if not off and healthy and used >= 0.70:
        delay += 2
    if t - state["last_plan"] < delay:
        return None

    def issue(priority, keep):
        for i in (priority if keep else order):
            asked[i] = t
        return {"order": priority, "keep": keep}

    stall_window = max(16, 3 * period)
    restart = (
        used < 0.86
        and t - memory["progress"] >= stall_window
        and t - memory["last_restart"] >= stall_window
    )
    if cascading and not restart:
        return issue(list(order), False)

    reachable = [i for i in pending if distance[i] < view.INF]
    focus = min(
        (
            i for i in reachable
            if restart or min(debt[i], t - improved[i]) >= max(5, period)
        ),
        key=lambda i: (probed[i], -debt[i], asked[i], -view.agents[i]["area"], i),
        default=None,
    )

    def trial_priority(i):
        weights = {}

        def mark(cells, weight):
            for cell in cells:
                if weight > weights.get(cell, 0):
                    weights[cell] = weight

        current = poses[i]
        body = view.cells(i, current)
        for x, y in body:
            mark(((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)), 1)

        moves = sorted(
            (view.dist(i, p), p)
            for p in view.neighbours(i, current)
            if p != current
        )
        for d, p in moves:
            mark(view.cells(i, p), 5 if d < distance[i] else 2)
        for d, p in moves[:2]:
            for q in view.neighbours(i, p):
                if q != p and view.dist(i, q) < d:
                    mark(view.cells(i, q), 3)

        x, y, heading = view.agents[i]["goal"]
        goal_footprints = [
            set(view.cells(i, (x, y, h)))
            for h in (range(4) if heading is None else (heading,))
            if view.fits(i, (x, y, h))
        ]
        if goal_footprints:
            mark(set.intersection(*goal_footprints), 6)

        contacts = []
        for j in order:
            if j == i or distance[j] >= view.INF:
                continue
            score = sum(weights.get(cell, 0) for cell in view.cells(j, poses[j]))
            if score:
                contacts.append((-score, -debt[j], j))
        contacts.sort()
        neighbours = [entry[-1] for entry in contacts[:2]]
        if not neighbours:
            return None

        first = [i] + neighbours
        second = [neighbours[0], i] + neighbours[1:]
        members = set(first)
        parked = []
        passing = []
        for j in order:
            if j in members:
                continue
            if done[j] and j not in off and planned.get(j, 0) == 0:
                parked.append(j)
            else:
                passing.append(j)

        winner = None
        best_cost = view.INF
        for priority in (first, second):
            table = view.toolbox.new_table()
            for j in parked:
                table.add_path(j, [poses[j]])
            for j in passing:
                table.hold(j, poses[j], 1)

            cost = 0
            for j in priority:
                cap = min(480, 72 + 2 * distance[j])
                path = table.path(j, poses[j], cap)
                if not path:
                    break
                cost += len(path) - 1 - distance[j]
                if cost >= best_cost:
                    break
                table.add_path(j, path)
            else:
                winner, best_cost = priority, cost
                if cost == 0:
                    break
        return winner

    priority = None
    if focus is not None and used < 0.68 and t - memory["last_probe"] >= max(5, period):
        probed[focus] = t
        memory["last_probe"] = t
        priority = trial_priority(focus)

    if restart and focus is not None:
        memory["last_restart"] = t
        return issue(priority if priority is not None else [focus], False)
    if cascading:
        return issue(list(order), False)

    if priority is not None:
        selected = set(priority)
        priority.extend(i for i in order if i in off and i not in selected)
        return issue(priority, True)

    batch = 2 if used >= 0.70 else min(6, 2 + n // 18)
    priority = [i for i in order if i in off]
    ready = sorted(
        (
            i for i in reachable
            if i not in off and (not healthy or t - asked[i] >= period)
        ),
        key=lambda i: (asked[i], -debt[i], distance[i], i),
    )
    priority.extend(ready[:max(0, batch - len(priority))])
    return issue(priority, True) if priority else None
