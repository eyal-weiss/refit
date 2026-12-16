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
            pending_since=[-1] * n,
            tried=[t] * n,
            promoted=[-1] * n,
            progress=t,
            last_full=t,
            last_restart=t,
            last_probe=t,
            off_run=0,
        )
        return {"order": list(order), "keep": False}

    period = max(2, min(12, state["retry"]))
    used = state["time_used"]
    off = set(state["off_plan"])
    previous = memory["poses"]
    distance = memory["distance"]
    best = memory["best"]
    pending_since = memory["pending_since"]
    tried = memory["tried"]
    promoted = memory["promoted"]

    pending = []
    healthy = 0
    for i in order:
        if poses[i] != previous[i]:
            previous[i] = poses[i]
            distance[i] = 0 if done[i] else view.dist(i, poses[i])
            if distance[i] < best[i]:
                best[i] = distance[i]
                memory["progress"] = t

        if done[i] or (i not in off and planned.get(i, 0) > 0):
            pending_since[i] = -1
            healthy += not done[i]
        else:
            if pending_since[i] < 0:
                pending_since[i] = t
            if distance[i] < view.INF:
                pending.append(i)

    memory["off_run"] = memory["off_run"] + 1 if off else 0
    if not pending and not off:
        return None

    def issue(priority, keep):
        for i in priority if keep else order:
            tried[i] = t
        if not keep:
            memory["last_full"] = t
        return {"order": priority, "keep": keep}

    off_run = memory["off_run"]
    cascade = bool(off) and (
        off_run <= 2 or len(off) > 1 or t <= 2 * period or healthy <= 2
    )
    if off and off_run <= 2:
        return issue(list(order), False)

    if not off:
        delay = period if healthy or t <= 2 * period else min(4, period)
        if healthy and used >= 0.72:
            delay += 2
        if t - state["last_plan"] < delay:
            return None

    stall_window = max(16, 3 * period)
    restart = (
        bool(pending)
        and used < 0.86
        and t - memory["progress"] >= stall_window
        and t - memory["last_restart"] >= stall_window
    )
    if cascade and not restart:
        return issue(list(order), False)

    def trial_priority(i):
        weights = {}

        def mark(cells, weight):
            for cell in cells:
                weights[cell] = max(weight, weights.get(cell, 0))

        current = poses[i]
        for p in view.neighbours(i, current):
            if p != current:
                mark(view.cells(i, p), 5 if view.dist(i, p) < distance[i] else 2)

        pose = current
        d = distance[i]
        for step in range(10):
            if d == 0:
                break
            next_d, next_pose = min(
                (
                    (view.dist(i, p), p)
                    for p in view.neighbours(i, pose)
                    if p != pose
                ),
                default=(view.INF, pose),
            )
            if next_d >= d:
                break
            cells = view.cells(i, next_pose)
            mark(cells, 6 if step < 3 else 3)
            if (
                view.agents[i]["area"] > 1
                and next_pose[:2] == pose[:2]
                and next_pose[2] != pose[2]
            ):
                for x, y in cells + view.cells(i, pose):
                    mark(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)), 2)
            pose, d = next_pose, next_d

        x, y, heading = view.agents[i]["goal"]
        footprints = [
            set(view.cells(i, (x, y, h)))
            for h in (range(4) if heading is None else (heading,))
            if view.fits(i, (x, y, h))
        ]
        if footprints:
            mark(set.intersection(*footprints), 8)

        contacts = []
        for j in order:
            if j == i or distance[j] >= view.INF:
                continue
            score = sum(weights.get(cell, 0) for cell in view.cells(j, poses[j]))
            if score:
                contacts.append((-score, not done[j], j))
        contacts.sort()
        blockers = [j for _, _, j in contacts[:2]]
        if not blockers:
            return None

        first = [i] + blockers
        alternate = [blockers[0], i] + blockers[1:]
        members = set(first)
        outsiders = [
            (j, done[j] and j not in off and planned.get(j, 0) == 0)
            for j in order
            if j not in members
        ]

        winner = None
        best_delay = view.INF
        for priority in (first, alternate):
            table = view.toolbox.new_table()
            for j, parked in outsiders:
                if parked:
                    table.add_path(j, [poses[j]])
                else:
                    table.hold(j, poses[j], 1)

            delay = 0
            for j in priority:
                cap = min(560, 96 + 3 * distance[j])
                path = table.path(j, poses[j], cap)
                if not path:
                    break
                delay += len(path) - 1 - distance[j]
                if delay >= best_delay:
                    break
                table.add_path(j, path)
            else:
                winner, best_delay = priority, delay
                if best_delay == 0:
                    break

        return winner

    focus = None
    priority = None
    probe = used < 0.67 and t - memory["last_probe"] >= max(5, period)
    if restart or probe:
        focus = min(
            (i for i in pending if restart or t - pending_since[i] >= max(5, period)),
            key=lambda i: (promoted[i], pending_since[i], -view.agents[i]["area"], i),
            default=None,
        )
        if focus is not None:
            promoted[focus] = t
            if probe:
                memory["last_probe"] = t
                priority = trial_priority(focus)

    if restart and focus is not None:
        memory["last_restart"] = t
        return issue(priority if priority is not None else [focus], False)

    if priority is not None:
        selected = set(priority)
        priority.extend(i for i in order if i in off and i not in selected)
        return issue(priority, True)

    if not off and not healthy and used < 0.78:
        full_interval = period if t <= 2 * period else 2 * period
        if t - memory["last_full"] >= full_interval:
            return issue(list(order), False)

    batch = 2 if used >= 0.72 else min(6, 2 + n // 18)
    priority = [i for i in order if i in off]
    ready = sorted(
        (
            i for i in pending
            if i not in off and (not healthy or t - tried[i] >= period)
        ),
        key=lambda i: (tried[i], pending_since[i], distance[i], i),
    )
    priority.extend(ready[:max(0, batch - len(priority))])
    return issue(priority, True) if priority else None
