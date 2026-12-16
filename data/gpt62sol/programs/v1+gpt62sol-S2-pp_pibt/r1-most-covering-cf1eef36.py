replan_memory = {}


def replan(view, state):
    t = state["time"]
    order = state["order"]
    poses = state["poses"]
    at_goal = state["at_goal"]
    planned = state["planned"]
    off_plan = state["off_plan"]
    unplanned = state["unplanned"]
    retry = state["retry"]
    elapsed = t - state["last_plan"]

    if t == 0:
        areas = [agent["area"] for agent in view.agents]
        replan_memory.clear()
        replan_memory.update(
            areas=areas,
            dense=(
                view.n_agents >= 40
                and sum(area > 1 for area in areas) >= 12
                and 8 * sum(areas) >= view.width * view.height
            ),
            progress_time=0,
            attempted={},
        )
        return {"order": list(order), "keep": False}

    def baseline():
        if off_plan:
            replan_memory.pop("retry_snapshot", None)
            return {"order": list(order), "keep": False}
        if not unplanned:
            replan_memory.pop("retry_snapshot", None)
            return None
        if elapsed < retry:
            return None

        missing = set(unplanned)
        pending = [i for i in order if i in missing and not at_goal[i]]
        if not pending:
            replan_memory.pop("retry_snapshot", None)
            return {"order": list(order), "keep": False}

        group = frozenset(pending)
        snapshot = tuple(poses)
        old_group, old_poses, was_partial, stalled = replan_memory.get(
            "retry_snapshot", (frozenset(), (), False, 0)
        )
        active = any(steps > 0 for steps in planned.values())
        same_group = group == old_group
        if not active and same_group and snapshot == old_poses:
            stalled += 1
        else:
            stalled = 0

        partial = active and same_group and not was_partial
        replan_memory["retry_snapshot"] = (group, snapshot, partial, stalled)
        if partial:
            return {"order": pending, "keep": True}
        if stalled >= 2:
            candidates = sorted(pending)
            first = candidates[(stalled - 2) % len(candidates)]
            return {
                "order": [first] + [i for i in order if i != first],
                "keep": False,
            }
        return {"order": list(order), "keep": False}

    has_waiting = any(not at_goal[i] for i in unplanned)
    if not off_plan and not has_waiting:
        replan_memory.update(progress_time=t, churn=0, escapes=0)
        replan_memory.pop("progress_sample", None)
        replan_memory.pop("last_escape", None)
        return baseline()

    churn = replan_memory.get("churn", 0)
    churn = churn + 1 if off_plan and elapsed <= 2 else max(0, churn - 1)
    replan_memory["churn"] = churn

    sample_time, best_goals, best_remaining = replan_memory.get(
        "progress_sample", (-3, -1, view.n_agents * view.INF + 1)
    )
    if t - sample_time >= 3:
        goals = sum(at_goal)
        remaining = sum(
            min(view.INF, view.dist(i, poses[i]))
            for i in order
            if not at_goal[i]
        )
        if goals > best_goals or remaining < best_remaining:
            replan_memory["progress_time"] = t
        replan_memory["progress_sample"] = (
            t, max(goals, best_goals), min(remaining, best_remaining)
        )

    quiet = t - replan_memory["progress_time"]
    time_used = state["time_used"]
    late = time_used >= 0.55
    churn_window = max(14, min(30, 2 * retry))
    if late:
        churn_window = max(7, churn_window // 2)
    repeated_repairs = (
        replan_memory["dense"]
        and bool(off_plan)
        and churn >= (4 if late else 6)
        and quiet >= churn_window
    )
    stalled = quiet >= max(20, min(42, 3 * retry))
    if not repeated_repairs and not stalled:
        return baseline()

    off = set(off_plan)
    live = sum(steps > 0 and i not in off for i, steps in planned.items())
    if not stalled and live < max(4, 2 * len(off)):
        return baseline()

    repair_interval = 2 + int(late)
    if elapsed < (repair_interval if off else retry):
        return None

    repairs = [i for i in order if i in off]
    escape_interval = max(7, min(16, retry))
    if t - replan_memory.get("last_escape", -escape_interval) < escape_interval:
        if repairs and live:
            return {"order": repairs, "keep": True}
        return None

    areas = replan_memory["areas"]
    attempted = replan_memory["attempted"]
    missing = set(unplanned)
    pending = [i for i in order if i in missing and not at_goal[i]]

    def priority(i):
        return attempted.get(i, -1), -areas[i], view.dist(i, poses[i])

    pending.sort(key=priority)
    focus = pending[:2]
    if not focus:
        focus = sorted((i for i in repairs if not at_goal[i]), key=priority)[:2]

    def parked_blockers(lead):
        route = [poses[lead]]
        distance = view.dist(lead, route[0])
        for _ in range(3):
            if not 0 < distance < view.INF:
                break
            next_pose = min(
                view.neighbours(lead, route[-1]),
                key=lambda pose: view.dist(lead, pose),
                default=route[-1],
            )
            next_distance = view.dist(lead, next_pose)
            if next_distance >= distance:
                break
            route.append(next_pose)
            distance = next_distance
        if len(route) < 2:
            return []

        x, y, _ = route[0]
        nearby = []
        for i, steps in planned.items():
            if i in off or steps > 0 or not at_goal[i]:
                continue
            px, py, _ = poses[i]
            gap = abs(px - x) + abs(py - y)
            if gap <= 8:
                nearby.append((gap, i))

        blockers = []
        for gap, i in sorted(nearby)[:10]:
            table = view.toolbox.new_table()
            table.hold(i, poses[i], len(route))
            for step, (a, b) in enumerate(zip(route, route[1:])):
                if not table.step_ok(lead, a, b, step):
                    blockers.append((step, gap, i))
                    break
        return [i for _, _, i in sorted(blockers)[:3]]

    escapes = replan_memory.get("escapes", 0) + 1
    replan_memory.update(last_escape=t, escapes=escapes)
    full_reset = stalled and escapes % 3 == 0
    blockers = []
    if stalled and focus and not full_reset:
        blockers = parked_blockers(focus[0])
        full_reset = not live and not blockers

    if full_reset:
        for i in focus:
            attempted[i] = t
        focus_ids = set(focus)
        unfinished = [i for i in order if not at_goal[i] and i not in focus_ids]
        replan_memory.pop("retry_snapshot", None)
        return {"order": focus + unfinished, "keep": False}

    batch_size = max(4, min(10, view.n_agents // 6)) - 2 * int(late)
    batch = pending[:max(2, batch_size - len(repairs))]
    for i in focus + batch:
        attempted[i] = t
    if stalled:
        selected = list(dict.fromkeys(focus + blockers + repairs + batch))
    else:
        selected = repairs + batch
    return {"order": selected, "keep": True}
