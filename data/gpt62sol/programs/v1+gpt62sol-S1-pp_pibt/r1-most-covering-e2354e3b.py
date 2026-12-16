memory = {}


def replan(view, state):
    t = state["time"]
    current_order = state["order"]
    interval = max(1, state["retry"])

    if t == 0 or not memory:
        memory.clear()
        memory.update(
            pending={},
            attempted=None,
            local_targets=(),
            local_rounds=0,
            last_focus=[-1] * view.n_agents,
            last_promotion=-interval,
        )
        return {"order": list(current_order), "keep": False}

    at_goal = state["at_goal"]
    off = set(state["off_plan"])
    missing = {i for i in state["unplanned"] if not at_goal[i]}
    if not off and (not missing or t - state["last_plan"] < interval):
        return None

    poses = state["poses"]
    previous = memory["pending"]
    attempted = memory["attempted"]
    pending = off | missing
    records = {}
    distances = {}
    improved = set()

    for i in pending:
        if at_goal[i]:
            continue
        distance = view.dist(i, poses[i])
        if distance >= view.INF:
            continue
        distances[i] = distance
        old = previous.get(i)
        if old is None or distance < old[0]:
            records[i] = (distance, t, 0)
            if old is not None:
                improved.add(i)
        else:
            best, since, failures = old
            if attempted is None or i in attempted:
                failures += 1
            records[i] = (best, since, failures)

    if any(i not in pending or at_goal[i] or i in improved
           for i in memory["local_targets"]):
        memory["local_rounds"] = 0
    memory["pending"] = records

    last_focus = memory["last_focus"]

    def full_replan(leader=None):
        memory["attempted"] = None
        memory["local_targets"] = ()
        memory["local_rounds"] = 0
        if leader is None:
            return {"order": list(current_order), "keep": False}
        last_focus[leader] = t
        memory["last_promotion"] = t
        return {"order": [leader], "keep": False}

    stall_age = max(4, min(10, interval))
    stalled = [
        i for i in current_order
        if i in records and records[i][2] >= 3
        and t - records[i][1] >= stall_age
    ]
    if not stalled:
        return full_replan()

    stalled.sort(
        key=lambda i: (
            last_focus[i],
            -records[i][2],
            distances[i],
            -view.agents[i]["area"],
        )
    )
    leader = stalled[0]
    promotion = leader
    if promotion == current_order[0] and len(stalled) > 1:
        promotion = stalled[1]

    can_promote = t - memory["last_promotion"] >= max(2, min(6, interval))
    drift_limit = min(6, max(2, view.n_agents // 12))
    if len(off) > drift_limit:
        if can_promote and max(records[i][2] for i in stalled) >= 5:
            return full_replan(promotion)
        return full_replan()

    planned = state["planned"]
    working = any(left > 0 and i not in off for i, left in planned.items())
    budget = state["time_used"]
    local_rounds = memory["local_rounds"]
    round_limit = 2
    if working:
        round_limit = 3 if budget < 0.75 else 4
    if local_rounds >= round_limit and can_promote:
        return full_replan(promotion)

    def local_replan(targets, released=()):
        order = list(targets) + list(released)
        selected = set(order)
        order.extend(i for i in current_order if i in off and i not in selected)
        memory["attempted"] = set(order)
        memory["local_targets"] = tuple(targets)
        memory["local_rounds"] += 1
        for i in targets:
            last_focus[i] = t
        return {"order": order, "keep": True}

    shortlist = stalled[:2]
    if budget >= 0.68 or (working and local_rounds == 0):
        return local_replan(shortlist)

    parked = [
        i for i in current_order
        if i not in off and at_goal[i] and planned.get(i) == 0
    ]
    if not parked:
        return local_replan(shortlist)

    tb = view.toolbox
    cap = 560 if budget < 0.45 else 320

    def parking_table(released):
        table = tb.new_table()
        for i in parked:
            if i not in released:
                table.add_path(i, [poses[i]])
        return table

    table = parking_table(())
    for rank, i in enumerate(shortlist):
        path = table.path(i, poses[i], cap)
        if path is None:
            continue
        if rank == 0 and len(shortlist) == 2:
            follower = shortlist[1]
            table.add_path(i, path)
            if table.path(follower, poses[follower], cap) is not None:
                return local_replan(shortlist)
        return local_replan([i])

    if budget < 0.55 and view.agents[leader]["motion"] == "translate4":
        open_path = tb.new_table().path(leader, poses[leader], cap)
        if open_path is not None and len(open_path) <= 129:
            blockers = set()
            for pose in open_path[1:]:
                for x, y in view.cells(leader, pose):
                    owner = table.occupant(0, x, y)
                    if owner is not None:
                        blockers.add(owner)
                if len(blockers) > 2:
                    break

            if 1 <= len(blockers) <= 2:
                trial = parking_table(blockers)
                path = trial.path(leader, poses[leader], cap)
                if path is not None:
                    trial.add_path(leader, path)
                    released = []
                    for owner in parked:
                        if owner not in blockers:
                            continue
                        return_path = trial.path(owner, poses[owner], cap)
                        if return_path is None:
                            break
                        trial.add_path(owner, return_path)
                        released.append(owner)
                    if len(released) == len(blockers):
                        return local_replan([leader], released)

    return local_replan(shortlist)
