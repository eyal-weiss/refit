memory = {}


def replan(view, state) -> dict | None:
    t = state["time"]
    order = state["order"]
    used = state["time_used"]
    n = view.n_agents

    if t == 0:
        memory.clear()
        memory.update(
            full_sample=used,
            full_cost=None,
            full_times=[t],
            last_full=t,
            batch_until=t,
            last_probe=-8,
            last_progress=t,
            best_arrived=sum(state["at_goal"]),
            best_distance=sum(
                min(view.INF, agent["start_dist"]) for agent in view.agents
            ),
            tried=[t] * n,
        )
        return {"order": list(order), "keep": False}

    sample = memory["full_sample"]
    if sample is not None:
        cost = max(0.0, used - sample)
        old_cost = memory["full_cost"]
        memory["full_cost"] = cost if old_cost is None else 0.6 * old_cost + 0.4 * cost
        memory["full_sample"] = None

    retry = max(1, state["retry"])
    elapsed = t - state["last_plan"]
    off = set(state["off_plan"])
    unplanned = state["unplanned"]
    if not off and not (unplanned and elapsed >= retry):
        return None

    done = state["at_goal"]
    arrived = sum(done)
    if arrived == n:
        return None

    poses = state["poses"]
    distances = [
        0 if done[i] else min(view.INF, view.dist(i, poses[i]))
        for i in range(n)
    ]
    total = sum(distances)
    if arrived > memory["best_arrived"] or total < memory["best_distance"]:
        memory["last_progress"] = t
        memory["best_arrived"] = max(arrived, memory["best_arrived"])
        memory["best_distance"] = min(total, memory["best_distance"])

    quiet = t - memory["last_progress"]
    stalled = quiet >= max(10, min(22, retry + 6))
    tried = memory["tried"]
    full_times = memory["full_times"]
    full_times[:] = [when for when in full_times if t - when <= 12]
    full_cost = memory["full_cost"] or 0.0

    def full_plan(new_order):
        memory["full_sample"] = used
        memory["last_full"] = t
        full_times.append(t)
        tried[:] = [t] * n
        return {"order": list(new_order), "keep": False}

    if (
        (len(full_times) >= 3 and used >= 0.22 and full_cost >= 0.025)
        or (elapsed <= 2 and used >= 0.58 and full_cost >= 0.06)
    ):
        memory["batch_until"] = t + max(8, min(16, retry + 4))

    if not stalled and t >= memory["batch_until"]:
        return full_plan(order)

    planned = state["planned"]
    healthy = sum(
        steps > 0 and not done[i] and i not in off
        for i, steps in planned.items()
    )
    gap = 2 + (n >= 32) + (used >= 0.72)
    if healthy == 0 and used < 0.72:
        gap = 2
    if elapsed < gap:
        return None

    rank = {i: k for k, i in enumerate(order)}
    waiting = [i for i in unplanned if i not in off and not done[i]]
    waiting.sort(key=lambda i: (tried[i], rank[i]))
    batch_size = min(9, 3 + n // 10)
    selected = off.union(waiting[:max(1, batch_size - len(off))])
    if not selected:
        return None

    repair = sorted(selected, key=lambda i: (done[i], tried[i], rank[i]))
    leaders = [i for i in repair if not done[i] and distances[i] < view.INF][:2]
    restart_gap = max(16, min(34, 2 * retry + 6))
    restart = (
        stalled
        and bool(leaders)
        and t - memory["last_full"] >= restart_gap
        and (used < 0.75 or (healthy == 0 and used < 0.87))
    )

    def probe():
        tb = view.toolbox
        parked = [
            j for j in order
            if done[j] and j not in off and planned.get(j) == 0
        ]

        def parked_table(excluded):
            table = tb.new_table()
            for j in parked:
                if j not in excluded:
                    table.add_path(j, [poses[j]])
            return table

        def route_for(table, i):
            ceiling = 240 if used >= 0.55 else 420
            cap = min(ceiling, max(96, 48 + 6 * distances[i]))
            return table.path(i, poses[i], cap)

        def release_for(i):
            route = route_for(tb.new_table(), i)
            if route is None or len(route) < 2 or len(route) > 96:
                return []

            fixed = parked_table(())
            blocked = [
                (k, a, b)
                for k, (a, b) in enumerate(zip(route, route[1:]))
                if not fixed.step_ok(i, a, b, k)
            ]
            if not blocked or len(blocked) > 20:
                return []

            occupied = {
                cell: j for j in parked for cell in view.cells(j, poses[j])
            }
            suspects = set()
            for _, a, b in blocked:
                cells = view.cells(i, a) + view.cells(i, b)
                margin = 2 if a[2] != b[2] else 0
                xs = [x for x, y in cells]
                ys = [y for x, y in cells]
                for x in range(min(xs) - margin, max(xs) + margin + 1):
                    for y in range(min(ys) - margin, max(ys) + margin + 1):
                        j = occupied.get((x, y))
                        if j is not None:
                            suspects.add(j)
            if len(suspects) > 16:
                return []

            blockers = []
            for j in sorted(suspects, key=lambda j: rank[j]):
                single = tb.new_table()
                single.add_path(j, [poses[j]])
                if any(not single.step_ok(i, a, b, k) for k, a, b in blocked):
                    blockers.append(j)
                    if len(blockers) > 3:
                        return []
            if not blockers:
                return []

            trial = parked_table(set(blockers))
            if any(not trial.step_ok(i, a, b, k) for k, a, b in blocked):
                return []
            trial.add_path(i, route)
            for j in blockers:
                detour = trial.path(j, poses[j], 180)
                if detour is None:
                    return []
                trial.add_path(j, detour)
            return [i] + blockers

        trials = [leaders]
        if len(leaders) == 2:
            trials.append(leaders[::-1])

        best_score = (-1, 0)
        best_prefix = []
        first_blocked = False
        for index, sequence in enumerate(trials):
            table = parked_table(())
            prefix = []
            cost = 0
            for position, i in enumerate(sequence):
                route = route_for(table, i)
                if route is None:
                    if index == 0 and position == 0:
                        first_blocked = True
                    continue
                table.add_path(i, route)
                prefix.append(i)
                cost += len(route) - 1
            score = (len(prefix), -cost)
            if score > best_score:
                best_score = score
                best_prefix = prefix

        if first_blocked and parked and used < 0.72:
            release = release_for(leaders[0])
            if release:
                return release
        return best_prefix

    prefix = []
    if leaders and stalled and used < 0.82:
        if restart or t - memory["last_probe"] >= max(5, min(9, retry)):
            memory["last_probe"] = t
            prefix = probe()

    first = set(prefix)
    repair_order = prefix + [i for i in repair if i not in first]
    if restart:
        included = set(repair_order)
        remaining = [i for i in order if i not in included]
        remaining.sort(key=lambda i: (done[i], rank[i]))
        return full_plan(repair_order + remaining)

    for i in repair_order:
        tried[i] = t
    return {"order": repair_order, "keep": True}
