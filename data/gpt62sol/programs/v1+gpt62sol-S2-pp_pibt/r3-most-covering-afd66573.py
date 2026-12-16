memory = {}


def replan(view, state) -> dict | None:
    t = state["time"]
    at_goal = state["at_goal"]
    retry = max(1, state["retry"])
    if t == 0 or not memory:
        memory.clear()
        memory.update(
            pending={},
            last_selected={},
            last_promoted={},
            last_batch=(),
            batch_count=0,
            best_finished=sum(at_goal),
            quiet=0,
            decisions=0,
            trials=0,
            last_promotion=t - retry,
        )
        if all(at_goal):
            return None
        return {"order": list(state["order"]), "keep": False}

    off = set(state["off_plan"])
    unplanned = state["unplanned"]
    if not off and (not unplanned or t - state["last_plan"] < retry):
        return None

    waiting = {i for i in unplanned if not at_goal[i]}
    finished = sum(at_goal)
    active = view.n_agents - finished
    if active == 0 or (not off and not waiting):
        return None

    order = list(state["order"])
    poses = state["poses"]
    planned = state["planned"]

    def full(priority):
        memory["last_batch"] = ()
        memory["batch_count"] = 0
        return {"order": priority, "keep": False}

    memory["decisions"] += 1
    if finished > memory["best_finished"]:
        memory["best_finished"] = finished
        memory["quiet"] = 0
        memory["trials"] = 0
    else:
        memory["quiet"] += 1

    if memory["decisions"] == 1:
        return full(order)

    quiet = memory["quiet"]
    last_batch = memory["last_batch"]
    live = {
        i for i, steps in planned.items()
        if steps > 0 and i not in off and not at_goal[i]
    }
    pending = memory["pending"]
    distances = {}
    for i in waiting | off:
        if at_goal[i]:
            continue
        distance = view.dist(i, poses[i])
        if distance >= view.INF:
            continue
        distances[i] = distance
        best, since, seen, misses = pending.get(i, (distance, t, t, 0))
        if distance < best or t - seen > 3 * retry:
            best, since, misses = distance, t, 0
        if not last_batch or i in last_batch or i in off:
            misses += 1
        pending[i] = (best, since, t, misses)

    if not distances:
        return full(order) if off else None

    stall_window = max(8, 2 * retry)
    stalled = [
        i for i in distances
        if t - pending[i][1] >= stall_window
        or (not live and pending[i][3] >= 3 and t - pending[i][1] >= retry)
    ]
    widespread = len(off) >= max(3, (len(planned) + 2) // 3)
    jammed = (
        not live
        or (3 * len(live) <= active and 2 * len(stalled) >= active)
        or (quiet >= 6 and len(stalled) >= max(2, len(live)))
    )
    promote = (
        stalled and jammed
        and quiet >= (6 if widespread else 3)
        and t - memory["last_promotion"] >= max(4, retry)
    )

    spent = state["time_used"]
    batch_failed = last_batch and not any(
        i not in off and (i in planned or at_goal[i]) for i in last_batch
    )
    stable_retry = (
        not off and waiting and len(live) >= 2
        and (2 * len(live) >= len(waiting) or spent >= 0.60)
    )
    isolated_deviation = (
        len(off) == 1 and view.n_agents >= 24 and len(live) >= 8
        and 2 * len(live) >= active and spent >= 0.45
        and state["replans"] >= 3 and not last_batch
    )
    patch = (
        not batch_failed and memory["batch_count"] < 2
        and (stable_retry or isolated_deviation)
    )
    if not promote and not patch:
        return full(order)

    rank = {i: k for k, i in enumerate(order)}

    def owners_of(agents):
        return {
            cell: j
            for j in agents
            for cell in view.cells(j, poses[j])
        }

    def blockers(i, pose, successor, owners, pair_tables):
        footprint = set(view.cells(i, pose))
        footprint.update(view.cells(i, successor))
        if pose[2] == successor[2]:
            return {
                owners[cell] for cell in footprint
                if cell in owners and owners[cell] != i
            }

        # Include cells outside the endpoint footprints when screening turns.
        min_x = min(x for x, y in footprint) - 2
        max_x = max(x for x, y in footprint) + 2
        min_y = min(y for x, y in footprint) - 2
        max_y = max(y for x, y in footprint) + 2
        nearby = {
            owners[x, y]
            for x in range(min_x, max_x + 1)
            for y in range(min_y, max_y + 1)
            if (x, y) in owners and owners[x, y] != i
        }
        hits = set()
        for j in sorted(nearby):
            if j not in pair_tables:
                table = view.toolbox.new_table()
                table.add_path(j, [poses[j]])
                pair_tables[j] = table
            if not pair_tables[j].step_ok(i, pose, successor, 0):
                hits.add(j)
        return hits

    if promote:
        last_promoted = memory["last_promoted"]
        root = min(stalled, key=lambda i: (
            last_promoted.get(i, -1),
            pending[i][1],
            -pending[i][3],
            -view.agents[i]["area"],
            -distances[i],
            rank[i],
        ))
        last_promoted[root] = t
        memory["last_promotion"] = t
        trial = memory["trials"] % 3
        memory["trials"] += 1

        priority = [root]
        if trial == 0 and spent < 0.85:
            owners = owners_of(order)
            pair_tables = {}
            common = None
            pose = poses[root]
            for successor in view.neighbours(root, pose):
                if successor == pose or view.dist(root, successor) >= distances[root]:
                    continue
                hits = blockers(root, pose, successor, owners, pair_tables)
                common = hits if common is None else common & hits
                if not common:
                    break
            if common:
                leader = min(
                    (j for j in common if not at_goal[j]),
                    key=lambda j: (j not in live, rank[j]),
                    default=None,
                )
                if leader is not None:
                    priority.insert(0, leader)
        elif trial == 2 and quiet >= 5:
            priority.extend(i for i in order if i != root and not at_goal[i])

        included = set(priority)
        priority.extend(i for i in order if i not in included)
        return full(priority)

    last_selected = memory["last_selected"]
    batch_size = min(6, 2 + len(live) // 5)
    if spent >= 0.80:
        batch_size = min(batch_size, 2)
    elif isolated_deviation:
        batch_size = min(batch_size, 4)

    selected = sorted(off | waiting.intersection(distances), key=lambda i: (
        i not in off,
        at_goal[i],
        last_selected.get(i, -1),
        distances.get(i, view.INF),
        -view.agents[i]["area"],
        rank[i],
    ))[:batch_size]
    memory["last_batch"] = tuple(selected)
    memory["batch_count"] += 1
    for i in selected:
        last_selected[i] = t

    if isolated_deviation or spent >= 0.80:
        return {"order": selected, "keep": True}

    scouts = [
        i for i in selected
        if i in distances and t - pending[i][1] >= retry
    ][:2]
    if not scouts:
        return {"order": selected, "keep": True}

    selected_set = set(selected)
    parked = [
        j for j, steps in planned.items()
        if steps <= 1 and at_goal[j] and j not in selected_set
    ]
    if not parked:
        return {"order": selected, "keep": True}

    parking = view.toolbox.new_table()
    for j in parked:
        parking.add_path(j, [poses[j]])
    owners = owners_of(parked)
    pair_tables = {}
    release_score = {}

    for i in scouts:
        pose = poses[i]
        distance = distances[i]
        encountered = set()
        for depth in range(6):
            if distance == 0:
                break
            choice = None
            for successor in view.neighbours(i, pose):
                remaining = view.dist(i, successor)
                if remaining >= distance:
                    continue
                blocked = not parking.step_ok(i, pose, successor, 0)
                hits = (
                    blockers(i, pose, successor, owners, pair_tables)
                    if blocked else set()
                )
                key = (blocked, len(hits - encountered), len(hits), successor)
                if choice is None or key < choice[0]:
                    choice = (key, successor, remaining, hits)
            if choice is None:
                break
            _, pose, distance, hits = choice
            for j in hits - encountered:
                release_score[j] = release_score.get(j, 0) + 6 - depth
            encountered.update(hits)

    releases = sorted(release_score, key=lambda j: (-release_score[j], rank[j]))[:2]
    return {"order": selected + releases, "keep": True}
