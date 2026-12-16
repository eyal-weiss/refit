replan_memory = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    memory = replan_memory

    if "flow" not in memory:
        areas = [agent["area"] for agent in view.agents]
        large = [i for i, area in enumerate(areas) if area > 1]
        flows = []
        if (
            n >= 90
            and len(large) >= 24
            and 10 * sum(areas) >= 3 * view.width * view.height
        ):
            for axis in (0, 1):
                shifts = [
                    view.agents[i]["goal"][axis] - view.agents[i]["start"][axis]
                    for i in large
                ]
                for sign in (1, -1):
                    count = sum(sign * shift >= 2 for shift in shifts)
                    if 4 * count >= 3 * len(large):
                        flows.append((count, sign * sum(shifts), axis, sign))

        memory["flow"] = max(flows)[2:] if flows else None
        if flows:
            memory["areas"] = areas
            memory["poses"] = tuple(state["poses"])
            memory["moved"] = [t] * n
            memory["attempted"] = [-1] * n
            memory["best_goal_count"] = sum(state["at_goal"])
            memory["last_gain"] = t
            memory["leaders"] = set()

    off = state["off_plan"]
    unplanned = state["unplanned"]
    elapsed = t - state["last_plan"]
    if memory["flow"] is None:
        if t == 0 or off or (unplanned and elapsed >= state["retry"]):
            return {"order": list(state["order"]), "keep": False}
        return None

    axis, sign = memory["flow"]
    poses = state["poses"]
    at_goal = state["at_goal"]
    moved = memory["moved"]
    attempted = memory["attempted"]

    for i, previous in enumerate(memory["poses"]):
        if poses[i] != previous:
            moved[i] = t
    memory["poses"] = tuple(poses)

    goal_count = sum(at_goal)
    if goal_count == n:
        return None
    if goal_count > memory["best_goal_count"]:
        memory["best_goal_count"] = goal_count
        memory["last_gain"] = t

    used = state["time_used"]
    interval = 3 + (n >= 150) + (used >= 0.55) + 2 * (used >= 0.82)
    if t > 0 and elapsed < interval:
        return None

    off = set(off)
    parked = {
        i for i, left in state["planned"].items()
        if left == 0 and at_goal[i] and i not in off
    }
    live = set(state["planned"]) - off - parked
    limit = min(20, 8 + n // 16) - 3 * (used >= 0.75)
    slots = max(0, limit - len(live) - sum(not at_goal[i] for i in off))
    queued = [i for i in unplanned if not at_goal[i]] if slots else []
    stalled = [
        i for i in live
        if not at_goal[i] and t - max(moved[i], attempted[i]) >= 2 * interval + 4
    ]
    if not (off or queued or stalled):
        return None

    areas = memory["areas"]
    slow = t - memory["last_gain"] >= 3 * interval
    occupancy = {}
    for i, pose in enumerate(poses):
        for cell in view.cells(i, pose):
            occupancy[cell] = i

    def best_step(i, pose, distance, parked_only=False):
        best = None
        best_key = None
        best_blockers = set()
        for nxt in view.neighbours(i, pose):
            if nxt == pose or view.dist(i, nxt) >= distance:
                continue
            blockers = set()
            for cell in view.cells(i, nxt):
                j = occupancy.get(cell)
                if j is not None and j != i and (not parked_only or j in parked):
                    blockers.add(j)
            cost = sum(7 if j in parked else 2 + (areas[j] > 1) for j in blockers)
            key = (cost, -sign * nxt[axis], nxt)
            if best_key is None or key < best_key:
                best, best_key, best_blockers = nxt, key, blockers
        return best, best_key[0] if best_key is not None else 12, best_blockers

    unfinished = [i for i in range(n) if not at_goal[i]]
    distance = {}
    cost = {}
    first_blockers = {}
    pressure = [0] * n
    for i in unfinished:
        distance[i] = view.dist(i, poses[i])
        _, cost[i], first_blockers[i] = best_step(i, poses[i], distance[i])
        for j in first_blockers[i]:
            pressure[j] += 1 + (areas[i] > 1)

    order_index = {i: rank for rank, i in enumerate(state["order"])}

    def priority(i):
        age = 30 if attempted[i] < 0 else min(30, t - attempted[i])
        goal_axis = view.agents[i]["goal"][axis]
        score = (
            2 * areas[i]
            - 2 * min(cost[i], 12)
            + min(12, 2 * pressure[i])
            + sign * (poses[i][axis] + goal_axis) // 4
            - min(distance[i], 60) // 6
            + age // 2
        )
        if slow and i in memory["leaders"]:
            score -= 8
        return -score, order_index[i]

    first = []
    overflow = []
    strips = set()
    for i in sorted((i for i in queued if distance[i] < view.INF), key=priority):
        strip = poses[i][1 - axis] // 4
        if strip in strips:
            overflow.append(i)
        else:
            first.append(i)
            strips.add(strip)

    refresh = sorted(stalled, key=lambda i: (max(moved[i], attempted[i]), priority(i)))
    requested = off | set((first + overflow)[:slots]) | set(refresh[:2])
    movers = sorted((i for i in requested if not at_goal[i]), key=priority)

    release_votes = {}
    if parked:
        for i in movers[:6]:
            for j in first_blockers[i] & parked:
                release_votes[j] = release_votes.get(j, 0) + 2
            if slow:
                pose = poses[i]
                for _ in range(8):
                    nxt, _, blockers = best_step(i, pose, view.dist(i, pose), True)
                    if nxt is None:
                        break
                    for j in blockers:
                        release_votes[j] = release_votes.get(j, 0) + 1
                    if blockers:
                        break
                    pose = nxt

    release = sorted(release_votes, key=lambda i: (-release_votes[i], order_index[i]))
    repairs_at_goal = sorted((i for i in off if at_goal[i]), key=lambda i: order_index[i])
    order = movers + release[:2 + slow] + repairs_at_goal
    if not order:
        return None

    for i in order:
        attempted[i] = t
    memory["leaders"] = set(movers[:max(1, len(movers) // 3)])
    return {"order": order, "keep": True}
