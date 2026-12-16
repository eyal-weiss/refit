memory = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    poses = state["poses"]
    at_goal = state["at_goal"]
    planned = state["planned"]
    agents = view.agents

    if all(at_goal):
        return None

    first = not memory
    if first:
        goal_owner = {}
        for i in range(n):
            x, y, heading = agents[i]["goal"]
            if heading is None:
                heading = agents[i]["start"][2]
            for cell in view.cells(i, (x, y, heading)):
                goal_owner[cell] = i

        distances = [view.dist(i, poses[i]) for i in range(n)]
        memory.update(
            goal_owner=goal_owner,
            poses=list(poses),
            at_goal=list(at_goal),
            distances=distances,
            best=list(distances),
            improved=[t] * n,
            attempts=[0] * n,
            last_attempt=[-1] * n,
            last_progress=t,
            last_full=t,
            full_count=0,
        )

    distances = memory["distances"]
    improved = memory["improved"]
    attempts = memory["attempts"]
    last_attempt = memory["last_attempt"]
    for i in range(n):
        if poses[i] == memory["poses"][i] and at_goal[i] == memory["at_goal"][i]:
            continue
        distance = view.dist(i, poses[i])
        distances[i] = distance
        was_at_goal = memory["at_goal"][i]
        if distance < memory["best"][i] or (at_goal[i] and not was_at_goal):
            memory["last_progress"] = t
        if distance < memory["best"][i] or at_goal[i] != was_at_goal:
            memory["best"][i] = distance
            improved[i] = t
            attempts[i] = 0
        memory["poses"][i] = poses[i]
        memory["at_goal"][i] = at_goal[i]

    forced = set(state["off_plan"])
    missing = {i for i in state["unplanned"] if not at_goal[i]}
    pending = missing | {i for i in forced if not at_goal[i]}
    interval = max(2, min(8, (state["retry"] + 1) // 2))
    time_used = state["time_used"]
    if time_used >= 0.78:
        interval += 2

    full = first
    persistent = False
    if not first:
        if not forced and not missing:
            return None

        delay = interval
        if forced:
            delay = 1 + min(attempts[i] for i in forced)
            delay = min(delay, interval)
            if time_used >= 0.78:
                delay = max(2, delay)
        if t - state["last_plan"] < delay:
            return None

        persistent = any(
            attempts[i] >= 2 and t - improved[i] >= 2 * interval
            for i in pending
        )
        healthy = sum(i not in forced and not at_goal[i] for i in planned)
        full = (
            persistent
            and time_used < 0.88
            and t - memory["last_full"] >= max(12, 3 * interval)
            and (
                healthy <= len(pending)
                or t - memory["last_progress"] >= interval
                or any(t - improved[i] >= 5 * interval for i in pending)
            )
        )

    occupied = {}
    for i, pose in enumerate(poses):
        for cell in view.cells(i, pose):
            occupied[cell] = i

    goal_owner = memory["goal_owner"]
    phase = memory["full_count"]
    direction_bias = 1 if (phase + state["replans"]) % 2 == 0 else -1
    horizon = 10 if full else 6
    samples = {}

    def sample(i):
        if i in samples:
            return samples[i]

        pose = poses[i]
        distance = distances[i]
        degree = 4
        nearby = {}
        future = {}
        if not at_goal[i] and distance < view.INF:
            for depth in range(horizon):
                if distance == 0:
                    break
                neighbours = view.neighbours(i, pose)
                if depth == 0:
                    degree = sum(q != pose for q in neighbours)

                best_key = None
                for q in neighbours:
                    if q == pose or view.dist(i, q) != distance - 1:
                        continue
                    cells = view.cells(i, q)
                    goals = {goal_owner[cell] for cell in cells if cell in goal_owner}
                    goals.discard(i)
                    bodies = set()
                    if depth < 3:
                        bodies = {occupied[cell] for cell in cells if cell in occupied}
                        bodies.discard(i)
                    key = (
                        3 * len(goals) + 2 * sum(at_goal[j] for j in bodies)
                        + len(bodies),
                        direction_bias * q[0],
                        direction_bias * q[1],
                        q[2],
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        next_pose, next_goals, next_bodies = q, goals, bodies

                if best_key is None:
                    break
                for j in next_goals:
                    if j not in future:
                        future[j] = depth + 1
                for j in next_bodies:
                    if j not in nearby:
                        nearby[j] = depth + 1
                pose = next_pose
                distance -= 1

        samples[i] = (degree, nearby, future)
        return samples[i]

    if full:
        selected = set(range(n))
        roots = pending
        memory["last_full"] = t
        memory["full_count"] += 1
    else:
        batch = max(4, min(14, (n + 3) // 4))
        waiting = sorted(
            missing - forced,
            key=lambda i: (last_attempt[i], improved[i], -agents[i]["area"], i),
        )
        roots = forced | set(waiting[:max(2, batch - len(forced))])
        selected = set(roots)
        frontier = roots
        for layer in range(2 if persistent else 1):
            candidates = {}
            for i in frontier:
                _, nearby, future = sample(i)
                for j, step in nearby.items():
                    if j in selected:
                        continue
                    if at_goal[j]:
                        weight = 20 - 3 * step
                    elif j not in planned or t - improved[j] >= interval:
                        weight = 13 - 3 * step
                    elif persistent and step == 1:
                        weight = 5
                    else:
                        continue
                    candidates[j] = max(candidates.get(j, 0), weight)

                for j, step in future.items():
                    if j in selected:
                        continue
                    if at_goal[j] or (j in planned and planned[j] <= step + 1):
                        weight = 14 - step
                        candidates[j] = max(candidates.get(j, 0), weight)

            limit = batch if layer == 0 else max(2, batch // 2)
            frontier = set(sorted(candidates, key=lambda j: (-candidates[j], j))[:limit])
            if not frontier:
                break
            selected.update(frontier)

    precedence = dict.fromkeys(selected, 0)
    for i in selected:
        _, _, future = sample(i)
        for j, step in future.items():
            if j in selected and not at_goal[j]:
                weight = max(2, 12 - step)
                precedence[i] += weight
                precedence[j] -= weight

    current_rank = {i: rank for rank, i in enumerate(state["order"])}
    mode = phase % 3 if full else 0

    def priority(i):
        degree, _, _ = sample(i)
        area = agents[i]["area"]
        distance = min(30, distances[i])
        if mode == 0:
            score = 8 * area + 8 * (4 - degree) + distance
        elif mode == 1:
            score = 6 * area + 8 * (4 - degree) + 30 - distance
        else:
            mixed = ((i + 1) * 2654435761) ^ ((phase + 1) * 2246822519)
            score = 4 * area + 6 * (4 - degree) + (mixed % 41)

        score += 2 * precedence[i]
        if i in roots:
            score += 30 + min(24, 4 * attempts[i] + (t - improved[i]) // interval)
        return (at_goal[i], distances[i] >= view.INF, -score, current_rank[i])

    order = sorted(selected, key=priority)
    for i in order:
        last_attempt[i] = t
        if i in pending:
            attempts[i] += 1

    return {"order": order, "keep": not full}
