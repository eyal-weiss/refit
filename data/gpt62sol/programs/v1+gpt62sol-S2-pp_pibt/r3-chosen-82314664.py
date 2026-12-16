memory = {}


def replan(view, state) -> dict | None:
    t = state["time"]
    order = state["order"]
    poses = state["poses"]

    if t == 0:
        memory.clear()
        memory.update(
            pending={},
            selected_at={},
            promoted_at={},
            last_promotion=None,
            last_off=None,
            patch=(),
            full_history=[(tuple(poses), tuple(order))],
        )
        return {"order": list(order), "keep": False}

    retry = max(1, state["retry"])
    off_plan = state["off_plan"]
    unplanned = state["unplanned"]
    if not off_plan and (not unplanned or t - state["last_plan"] < retry):
        return None

    at_goal = state["at_goal"]
    if not off_plan and all(at_goal[i] for i in unplanned):
        return None

    active = view.n_agents - sum(at_goal)
    if active == 0:
        return None

    off = set(off_plan)
    if off:
        memory["last_off"] = t
    last_off = memory["last_off"]
    quiet = last_off is None or t - last_off >= 2 * retry

    planned = state["planned"]
    running = sum(
        steps > 0 and i not in off and not at_goal[i]
        for i, steps in planned.items()
    )
    patch = memory["patch"]
    patch_failed = bool(patch) and not any(
        at_goal[i] or (i in planned and i not in off) for i in patch
    )
    memory["patch"] = ()

    ranks = {i: rank for rank, i in enumerate(order)}
    needs_plan = off.union(unplanned)
    previous = memory["pending"]
    pending = {}
    distances = {}
    for i in order:
        if i not in needs_plan or at_goal[i]:
            continue
        distance = view.dist(i, poses[i])
        if distance >= view.INF:
            continue
        distances[i] = distance
        best, since = previous.get(i, (distance, t))
        pending[i] = (distance, t) if distance < best else (best, since)
    memory["pending"] = pending

    history = memory["full_history"]
    signature = (tuple(poses), tuple(order))

    def full_replan(priority):
        history.append((signature[0], tuple(priority)))
        if len(history) > 8:
            del history[0]
        return {"order": list(priority), "keep": False}

    stall_window = max(8, 2 * retry)
    stalled = [
        i for i, (_, since) in pending.items()
        if ranks[i] > 0 and t - since >= stall_window
    ]
    last_promotion = memory["last_promotion"]
    if stalled and (last_promotion is None or t - last_promotion >= stall_window):
        repeats = history.count(signature)
        repeated_jam = repeats >= 2 and 3 * running <= active
        quiet_jam = not off and (
            running == 0
            or (3 * running <= active and 2 * len(stalled) >= active)
        )
        if repeated_jam or quiet_jam:
            promoted_at = memory["promoted_at"]
            target = min(stalled, key=lambda i: (
                promoted_at.get(i, -1),
                pending[i][1],
                -view.agents[i]["area"],
                -distances[i],
                ranks[i],
            ))
            promoted_at[target] = t
            memory["last_promotion"] = t
            return full_replan([target] + [i for i in order if i != target])

    if off or patch_failed or not pending or running == 0:
        return full_replan(order)

    spent = state["time_used"]
    stable = running >= 2 and 2 * running >= active
    costly_retries = quiet and (
        spent >= 0.70
        or (running >= 2 and spent >= 0.50)
    )
    if not (stable or costly_retries):
        return full_replan(order)

    selected_at = memory["selected_at"]
    batch = min(6, 2 + view.n_agents // 10)
    if spent >= 0.75:
        batch = min(batch, 3)
    selected = sorted(pending, key=lambda i: (
        selected_at.get(i, -1),
        pending[i][1],
        -view.agents[i]["area"],
        -distances[i],
        ranks[i],
    ))[:batch]
    memory["patch"] = tuple(selected)
    for i in selected:
        selected_at[i] = t

    scouts = [
        i for i in selected if t - pending[i][1] >= retry
    ][:2]
    if not scouts or spent >= 0.82:
        return {"order": selected, "keep": True}

    parked = [
        i for i, steps in planned.items()
        if steps <= 1 and at_goal[i]
    ]
    if not parked:
        return {"order": selected, "keep": True}

    tb = view.toolbox
    parking = tb.new_table()
    owners = {}
    for j in parked:
        parking.add_path(j, [poses[j]])
        for cell in view.cells(j, poses[j]):
            owners[cell] = j

    pair_tables = {}

    def blockers(i, pose, successor):
        footprint = set(view.cells(i, pose))
        footprint.update(view.cells(i, successor))
        if pose[2] != successor[2]:
            # Search around the endpoint footprints for possible sweep contacts.
            min_x = min(x for x, y in footprint) - 2
            max_x = max(x for x, y in footprint) + 2
            min_y = min(y for x, y in footprint) - 2
            max_y = max(y for x, y in footprint) + 2
            footprint = {
                (x, y)
                for x in range(min_x, max_x + 1)
                for y in range(min_y, max_y + 1)
            }

        nearby = {owners[cell] for cell in footprint if cell in owners}
        hits = []
        for j in sorted(nearby):
            if j not in pair_tables:
                table = tb.new_table()
                table.add_path(j, [poses[j]])
                pair_tables[j] = table
            if not pair_tables[j].step_ok(i, pose, successor, 0):
                hits.append(j)
        return hits

    release_score = {}
    for i in scouts:
        pose = poses[i]
        distance = distances[i]
        for depth in range(6):
            if distance == 0:
                break

            choices = []
            for successor in view.neighbours(i, pose):
                if successor == pose:
                    continue
                remaining = view.dist(i, successor)
                if remaining < distance:
                    choices.append((remaining, successor))
            choices.sort()

            clear = next(
                (choice for choice in choices
                 if parking.step_ok(i, pose, choice[1], 0)),
                None,
            )
            if clear is not None:
                distance, pose = clear
                continue

            smallest = []
            for _, successor in choices:
                hits = blockers(i, pose, successor)
                if hits and (not smallest or len(hits) < len(smallest)):
                    smallest = hits
                    if len(smallest) == 1:
                        break
            for j in smallest:
                release_score[j] = release_score.get(j, 0) + 6 - depth
            break

    releases = sorted(release_score, key=lambda j: (-release_score[j], ranks[j]))[:2]
    return {"order": selected + releases, "keep": True}
