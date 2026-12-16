memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    now = step.time
    poses = tuple(step.pose(i) for i in range(n))
    dist = [view.dist(i, poses[i]) for i in range(n)]
    agents = [view.agents[i] for i in range(n)]
    area = [agent["area"] for agent in agents]
    rank = [0] * n
    for k, i in enumerate(order):
        rank[i] = k

    inf = view.INF
    fixed = tuple(step.constrained())
    total = sum(min(d, inf) for d in dist)
    finished = dist.count(0)
    small = n <= 30

    def dense_geometry():
        if n < 80 or sum(a > 1 for a in area) < 12:
            return None

        flow = [0, 0]
        travel = [0, 0]
        for i in order:
            if area[i] == 1:
                continue
            for axis in (0, 1):
                delta = agents[i]["goal"][axis] - agents[i]["start"][axis]
                flow[axis] += area[i] * delta
                travel[axis] += area[i] * abs(delta)

        axis = 0 if abs(flow[0]) >= abs(flow[1]) else 1
        if not travel[axis] or 5 * abs(flow[axis]) < 3 * travel[axis]:
            return None

        blocked = 0
        for x in range(8):
            for y in range(8):
                if not view.free(
                    (2 * x + 1) * view.width // 16,
                    (2 * y + 1) * view.height // 16,
                ):
                    blocked += 1
                    if blocked > 2:
                        return None

        sign = 1 if flow[axis] > 0 else -1
        depth = [0] * n
        for i in order:
            x, y, h = agents[i]["goal"]
            goal = (x, y, poses[i][2] if h is None else h)
            depth[i] = min(sign * cell[axis] for cell in view.cells(i, goal))
        sweep = sorted(order, key=lambda i: (-depth[i], -area[i], rank[i]))
        return axis, sign, depth, sweep

    if memory.get("time") != now - 1:
        translating = all(agent["motion"] == "translate4" for agent in agents)
        memory.clear()
        memory.update(
            translating=translating, dense=dense_geometry() if translating else None,
            poses=poses, best=dist[:], stalls=[0] * n, visits=[{} for _ in poses],
            low=total, most_finished=finished, distance_tick=now, finish_tick=now,
            seen={}, paths={}, origin=now, due=now, trial=0, promote=None,
            dependencies=None, recovery=None, recovery_due=now, recovery_trial=0,
            failed_blocker=None, yields={},
        )

    previous = memory["poses"]
    best = memory["best"]
    stalls = memory["stalls"]
    visits = memory["visits"]
    for i, p in enumerate(poses):
        if p != previous[i]:
            trail = visits[i]
            trail.pop(previous[i], None)
            trail[previous[i]] = now - 1
            if len(trail) > 16:
                del trail[next(iter(trail))]
        if dist[i] == 0 or dist[i] < best[i]:
            best[i] = dist[i]
            stalls[i] = 0
        else:
            stalls[i] = min(60, stalls[i] + 1)

    if total < memory["low"]:
        memory["low"] = total
        memory["distance_tick"] = now
    if finished > memory["most_finished"]:
        memory["most_finished"] = finished
        memory["finish_tick"] = now

    seen = memory["seen"]
    repeats = seen.pop(poses, 0) + 1
    seen[poses] = repeats
    if len(seen) > 36:
        del seen[next(iter(seen))]

    memory["time"] = now
    memory["poses"] = poses
    if finished == n and not fixed:
        return

    quiet = now - memory["distance_tick"]
    finish_age = now - memory["finish_tick"]
    jam = min(quiet, finish_age)
    dense = memory["dense"]
    active = [i for i in order if 0 < dist[i] < inf]
    movers = active
    frontier = None
    wave = set()
    if dense is not None:
        axis, sign, depth, sweep = dense
        movers = [i for i in sweep if 0 < dist[i] < inf]
        if movers:
            frontier = depth[movers[0]]
            if jam >= 16:
                band = movers[8:36]
                if band:
                    shift = (7 * (now // 10)) % len(band)
                    movers[8:36] = band[shift:] + band[:shift]
            wave = set(movers[:22])

    footprints = {}

    def cells(i, p):
        key = i, p
        result = footprints.get(key)
        if result is None:
            result = view.cells(i, p)
            footprints[key] = result
        return result

    def play(targets):
        for i in fixed:
            if step.assigned(i) != targets.get(i, poses[i]):
                return False

        mark = step.mark()
        pending = [i for i in reversed(order) if i in targets]
        for i in fixed:
            pending.extend(step.blockers_of(i))

        while pending:
            i = pending.pop()
            if step.assigned(i) is not None:
                continue
            q = targets.get(i)
            if q is None or q == poses[i] or step.exhausted():
                step.undo(mark)
                return False
            ok, blockers = step.check(i, q)
            if not ok or (blockers and step.exhausted()):
                step.undo(mark)
                return False
            step.assign(i, q)
            pending.extend(sorted(blockers, key=lambda j: (area[j], -rank[j])))
        return True

    def next_moves(paths, age):
        result = {}
        for i, path in paths.items():
            q = path[min(age + 1, len(path) - 1)]
            if q != poses[i]:
                result[i] = q
        return result

    recovery = memory["recovery"]
    if recovery is not None:
        start, origin, duration, schedule = recovery
        t = now - origin
        if not fixed and 0 <= t < duration and all(
            p == (schedule[i][min(t, len(schedule[i]) - 1)]
                  if i in schedule else start[i])
            for i, p in enumerate(poses)
        ):
            if play(next_moves(schedule, t)):
                return
        memory["recovery"] = None

    paths = memory["paths"]
    age = now - memory["origin"]
    old_count = len(paths)
    for i, path in tuple(paths.items()):
        if path[min(age, len(path) - 1)] != poses[i]:
            del paths[i]
    lost_paths = len(paths) < old_count
    if len(paths) == n and play(next_moves(paths, age)):
        memory["yields"].clear()
        return
    if len(paths) < n:
        for i, path in tuple(paths.items()):
            if age + 1 >= len(path):
                del paths[i]

    def parking_order(serial):
        if memory["dependencies"] is None or (jam >= 12 and serial % 5 == 4):
            owners = {}
            for j in order:
                x, y, h = agents[j]["goal"]
                q = (x, y, poses[j][2] if h is None else h)
                if view.fits(j, q):
                    for cell in cells(j, q):
                        owners.setdefault(cell, []).append(j)

            edges = [{} for _ in poses]
            for i in active:
                p, d = poses[i], dist[i]
                heading = (0, 0)
                for _ in range(min(96, d)):
                    downhill = [
                        q for q in view.neighbours(i, p)
                        if q != p and view.dist(i, q) < d
                    ]
                    if not downhill:
                        break
                    q = min(downhill, key=lambda q: (
                        (q[0] - p[0], q[1] - p[1]) != heading, q,
                    ))
                    weight = 3 if len(downhill) == 1 else 1
                    for cell in cells(i, q):
                        for j in owners.get(cell, ()):
                            if j != i:
                                edges[i][j] = max(weight, edges[i].get(j, 0))
                    heading = q[0] - p[0], q[1] - p[1]
                    p, d = q, view.dist(i, q)
            memory["dependencies"] = edges

        edges = memory["dependencies"]
        incoming = [0] * n
        for i in active:
            for j, weight in edges[i].items():
                incoming[j] += weight

        pending = set(active)
        queue = []
        while pending:
            i = min(pending, key=lambda j: (
                j != memory["promote"], incoming[j], -area[j], -dist[j], rank[j],
            ))
            pending.remove(i)
            queue.append(i)
            for j, weight in edges[i].items():
                incoming[j] -= weight
        queue.extend(i for i in order if dist[i] == 0)
        return queue

    def build(recover, serial):
        table = view.toolbox.new_table()
        schedule = {}
        deadlines = {}
        route_cells = set()
        end_cells = set()
        horizon = 0
        occupants = {
            cell: i for i, p in enumerate(poses) for cell in cells(i, p)
        }

        def reserve(i, path):
            nonlocal horizon
            table.add_path(i, path)
            schedule[i] = path
            deadlines.pop(i, None)
            horizon = max(horizon, len(path) - 1)
            if recover:
                route_cells.update(cells(i, path[0]))
                end_cells.update(cells(i, path[-1]))

            stop = len(path) if recover else min(len(path), 9)
            for t in range(1, stop):
                if path[t] == path[t - 1]:
                    continue
                footprint = cells(i, path[t])
                if recover:
                    route_cells.update(footprint)
                for cell in footprint:
                    j = occupants.get(cell)
                    if j is not None and j not in schedule:
                        deadlines[j] = min(t, deadlines.get(j, t))

        def safe_tail(i, path):
            return all(
                table.step_ok(i, a, b, t)
                for t, (a, b) in enumerate(zip(path, path[1:]))
            ) and all(
                table.step_ok(i, path[-1], path[-1], t)
                for t in range(len(path) - 1, horizon + 1)
            )

        def refuge(i, deadline):
            start = poses[i]
            limit = 76 if dense is not None else 132
            max_depth = 8 if dense is not None else 13
            probes = 0

            def timed_route(p, parents):
                route = []
                while p != start:
                    route.append(p)
                    p = parents[p]

                path = [start]
                waits = 8 if dense is not None else 13
                for q in reversed(route):
                    p = path[-1]
                    t = len(path) - 1
                    while not table.step_ok(i, p, q, t):
                        if not waits or not table.step_ok(i, p, p, t):
                            return None
                        path.append(p)
                        waits -= 1
                        t += 1
                    path.append(q)

                end = path[-1]
                if route_cells.isdisjoint(cells(i, end)) or all(
                    table.step_ok(i, end, end, t)
                    for t in range(len(path) - 1, horizon + 1)
                ):
                    return path
                return None

            for avoid_occupied in (True, False):
                parents = {start: None}
                queue = [(start, 0)]
                for p, d in queue:
                    if step.exhausted():
                        return None
                    if d and end_cells.isdisjoint(cells(i, p)):
                        if probes < (11 if avoid_occupied else 23):
                            probes += 1
                            path = timed_route(p, parents)
                            if path is not None:
                                return path
                    if d >= max_depth or len(queue) >= limit:
                        continue

                    neighbours = []
                    for q in view.neighbours(i, p):
                        if q in parents:
                            continue
                        footprint = cells(i, q)
                        covered = sum(
                            cell in occupants and occupants[cell] != i
                            and occupants[cell] not in schedule
                            for cell in footprint
                        )
                        if covered and avoid_occupied:
                            continue
                        overlap = sum(cell in route_cells for cell in footprint)
                        if deadline <= 2:
                            key = overlap, covered, view.dist(i, q), q
                        else:
                            key = covered, overlap, view.dist(i, q), q
                        neighbours.append(key)
                    for _, _, _, q in sorted(neighbours):
                        parents[q] = p
                        queue.append((q, d + 1))
                        if len(queue) >= limit:
                            break
            return None

        variant = serial % 6
        if recover:
            if dense is not None:
                pool = movers[:min(12, len(movers))]
            else:
                pool = sorted(active, key=lambda i: (
                    -area[i], -stalls[i], -dist[i], rank[i],
                ))[:8]
            lead = pool[(serial // 3) % len(pool)]
        else:
            lead = None

        if dense is not None and variant != 4:
            boundary = depth[lead] if recover else frontier
            margin = 3 if variant in (2, 5) else 0
            for i in sweep:
                if dist[i] == 0 and depth[i] >= boundary + margin:
                    reserve(i, [poses[i]])

        if recover:
            avoid = memory["failed_blocker"]
            if variant in (2, 5) and avoid is not None and avoid != lead:
                if avoid not in schedule:
                    reserve(avoid, [poses[avoid]])

            cap = 2400 if dense is not None else 4500
            path = table.path(lead, poses[lead], cap)
            if not path or len(path) < 2:
                return {}, 0
            path = list(path)
            if variant == 3 and any(q != poses[lead] for q in path[:12]):
                path = path[:12]
            delay = (0, 3, 5, 0, 2, 6)[variant]
            path = [poses[lead]] * delay + path
            reserve(lead, path)
            lead_end = len(path) - 1

            limit = min(n - 1, 30 if dense is not None else 20)
            cleared = 0
            while deadlines:
                if cleared >= limit or step.exhausted():
                    return {}, 0
                i = min(deadlines, key=lambda j: (deadlines[j], -area[j], rank[j]))
                deadline = deadlines[i]
                cleared += 1

                park_first = dist[i] == 0 or (
                    dense is not None and depth[i] < depth[lead] - 3
                )
                path = refuge(i, deadline) if park_first else None
                if path is None and not step.exhausted():
                    cap = 1100 if dense is not None else 2700
                    path = table.path(i, poses[i], cap)
                if path is None and not park_first and not step.exhausted():
                    path = refuge(i, deadline)
                if not path:
                    memory["failed_blocker"] = i
                    return {}, 0
                reserve(i, list(path))

            nearby = movers[:22] if dense is not None else sorted(
                active, key=lambda i: (dist[i], rank[i]),
            )
            attempts = 0
            for i in nearby:
                if attempts >= 12 or step.exhausted():
                    break
                if i in schedule:
                    continue
                attempts += 1
                path = table.path(i, poses[i], 550 if dense is not None else 950)
                if path and all(
                    occupants.get(cell, i) in schedule or occupants.get(cell, i) == i
                    for a, b in zip(path, path[1:]) if a != b
                    for cell in cells(i, b)
                ):
                    reserve(i, list(path))

            duration = min(horizon, max(12, min(34 if dense is not None else 44,
                                                lead_end + 3)))
            return schedule, duration

        if dense is not None:
            queue = movers[:34 if variant != 3 else 48]
            if memory["promote"] in movers and variant in (2, 3, 4):
                promote = memory["promote"]
                queue = [promote] + [i for i in queue if i != promote]
        elif small:
            queue = parking_order(serial)
        else:
            shift = (7 * serial) % n if jam >= 10 else 0
            queue = sorted(active, key=lambda i: (
                i != memory["promote"],
                (rank[i] - shift) % n - min(10, stalls[i] // 2) - area[i] // 3,
                rank[i],
            ))

        if jam < 12 and variant in (1, 2, 5):
            keep = sorted(paths, key=lambda i: (i not in wave, rank[i]))
            for i in keep[:10]:
                if step.exhausted():
                    break
                if i in schedule or age + 1 >= len(paths[i]):
                    continue
                tail = paths[i][age:]
                if safe_tail(i, tail):
                    reserve(i, tail)

        pending = dict.fromkeys(i for i in queue if i not in schedule)
        attempted = set()
        first_failure = None
        failures = 0
        limit = n if small else (34 if dense is not None else 23)
        for k in range(limit):
            if step.exhausted() or failures >= (5 if small else 8):
                break
            urgent = [
                j for j, t in deadlines.items()
                if t <= (3 if dense is not None else 5) and j not in attempted
                and dist[j] < inf
            ]
            if urgent:
                i = min(urgent, key=lambda j: (deadlines[j], -area[j], rank[j]))
            elif pending:
                i = next(iter(pending))
            else:
                break
            pending.pop(i, None)
            attempted.add(i)

            cap = (2400 if k < 6 else 1500) if small else (
                1550 if k < 4 else (900 if i in wave else 600)
            )
            path = table.path(i, poses[i], cap)
            if not path:
                failures += 1
                if first_failure is None:
                    first_failure = i
                continue

            if k == 0 and small and jam >= 6 and variant in (1, 4):
                path = [poses[i]] * (2 + (variant == 4)) + list(path)
            reserve(i, list(path))

        memory["promote"] = first_failure
        return schedule, 0

    def plan_score(schedule, t):
        covered = 0
        moving_soon = 0
        extra = 0
        for i, path in schedule.items():
            if not 0 < dist[i] < inf or t + 1 >= len(path):
                continue
            covered += 1
            extra += max(0, len(path) - 1 - t - dist[i])
            moving_soon += any(q != poses[i] for q in path[t + 1:t + 5])
        return len(schedule) == n, covered, moving_soon, -extra

    can_plan = active and memory["translating"] and not fixed
    stalled = jam >= (9 if small else 12) or (
        repeats >= 3 and finish_age >= 6
    ) or (finish_age >= 28 and sum(stalls[i] >= 10 for i in active) >= 2)

    if can_plan and stalled and now >= memory["recovery_due"] and not step.exhausted():
        serial = memory["recovery_trial"]
        memory["recovery_trial"] = serial + 1
        memory["recovery_due"] = now + 4
        schedule, duration = build(True, serial)
        targets = next_moves(schedule, 0)
        if duration and targets and play(targets):
            memory["recovery"] = poses, now, duration, schedule
            memory["paths"] = {}
            memory["origin"] = now
            memory["yields"].clear()
            return

    if (
        can_plan and now >= memory["due"] and not step.exhausted()
        and (dense is not None or not paths or lost_paths or age >= 8)
    ):
        serial = memory["trial"]
        memory["trial"] = serial + 1
        memory["due"] = now + (4 if small else 6)
        candidate, _ = build(False, serial)
        new_score = plan_score(candidate, 0)
        old_score = plan_score(paths, age)
        if (new_score[0] or new_score[1]) and (
            new_score > old_score or (stalled and new_score[:3] >= old_score[:3])
        ):
            paths = candidate
            age = 0
            memory["paths"] = paths
            memory["origin"] = now
            if len(paths) == n and play(next_moves(paths, 0)):
                memory["yields"].clear()
                return

    hints = {
        i: path[age + 1] for i, path in paths.items() if age + 1 < len(path)
    }
    traffic = {}

    def preview(i, q, weight):
        for cell in cells(i, q):
            traffic.setdefault(cell, []).append((i, weight))

    for dt in range(1, 4):
        for i, path in paths.items():
            if age + dt < len(path) and path[age + dt] != poses[i]:
                weight = (58 - 12 * dt) if dense is not None else (32 - 7 * dt)
                preview(i, path[age + dt], weight)

    if dense is not None and jam >= 5:
        lateral = 1 - axis
        for i in movers[:8]:
            if i in hints:
                continue
            downhill = [
                q for q in view.neighbours(i, poses[i])
                if q != poses[i] and view.dist(i, q) < dist[i]
            ]
            if downhill:
                q = min(downhill, key=lambda q: (
                    q in visits[i], abs(q[lateral] - agents[i]["goal"][lateral]), q,
                ))
                preview(i, q, 24)

    yielding = {}
    for i, record in memory["yields"].items():
        leader, direction, until, expected, expected_leader = record
        if (now <= until and poses[i] == expected
                and poses[leader] == expected_leader and dist[leader] > 0):
            yielding[i] = leader, direction, until

    lanes = {}

    def lane(i, q, direction):
        key = i, q, direction
        if key not in lanes:
            dx, dy = direction
            covered = set(cells(i, q))
            for k in (1, 2, 3):
                p = q[0] + k * dx, q[1] + k * dy, q[2]
                if not view.fits(i, p):
                    break
                covered.update(cells(i, p))
            lanes[key] = covered
        return lanes[key]

    ranked = {}
    pressures = {}

    def candidates(i, parent):
        p = poses[i]
        if i not in ranked:
            options = step.options(i)
            ranked[i] = [options[k] for k in step.rank(i, options)]

        forced = parent is not None
        ahead = None
        direction = None
        if forced:
            origin = poses[parent]
            target = step.assigned(parent)
            move = target[0] - origin[0], target[1] - origin[1]
            if abs(move[0]) + abs(move[1]) == 1 and dist[parent] > 1:
                direction = move
                ahead = lane(parent, target, direction)
        elif i in yielding:
            leader, direction, _ = yielding[i]
            target = step.assigned(leader) or poses[leader]
            move = target[0] - poses[leader][0], target[1] - poses[leader][1]
            if move in ((0, 0), direction):
                ahead = lane(leader, target, direction)

        hint = hints.get(i)
        passive = (
            dense is not None and not forced and i not in wave
            and hint is None and 0 < dist[i] < inf
        )
        delay = max(0, stalls[i] - 5 - min(5, rank[i] // 10))
        momentum = p[0] - previous[i][0], p[1] - previous[i][1]
        result = []

        for opt in ranked[i]:
            if forced and opt["wait"]:
                continue
            q = opt["pose"]
            delta = max(-3, min(3, opt["dist"] - dist[i]))
            score = (8 if forced else 12) * delta
            if opt["dist"] >= inf > dist[i]:
                score += 120

            if opt["wait"]:
                if 0 < dist[i] < inf and not passive:
                    score += 2 + min(20, 2 * delay)
            else:
                move = q[0] - p[0], q[1] - p[1]
                score += min(9, 2 * opt["blockers"])
                last = visits[i].get(q)
                if last is not None:
                    recent = max(0, 14 - (now - last))
                    score += recent // 2 if forced else recent + min(recent, delay)
                if move == momentum and move != (0, 0):
                    score -= 2
                if forced and move == direction:
                    score -= 3
                if delay >= 4 and dist[i] > 0:
                    score += (31 * q[0] ^ 19 * q[1] ^ 7 * i ^ 13 * (now // 5)) & 7

                if passive:
                    score += 17 + min(6, 2 * opt["blockers"])
                    if delta < 0 and not opt["blockers"] and opt["dist"] <= 2:
                        score -= 10
                    if jam >= 20 and (i + now // 6) % 5 == 0:
                        score -= 9
                elif dense is not None and not forced and hint is None:
                    if i in wave:
                        lateral = 1 - axis
                        goal = agents[i]["goal"]
                        off_row = abs(p[lateral] - goal[lateral])
                        if abs(q[lateral] - goal[lateral]) < off_row:
                            score -= 4
                        if (off_row and sign * move[axis] > 0
                                and sign * (goal[axis] - p[axis]) <= 10):
                            score += 7
                    elif dist[i] == 0 and frontier is not None and depth[i] >= frontier:
                        score += 10

            if traffic:
                key = i, q
                if key not in pressures:
                    pressures[key] = sum(
                        max((weight for j, weight in traffic.get(cell, ()) if j != i),
                            default=0)
                        for cell in cells(i, q)
                    ) // area[i]
                score += pressures[key]
            if ahead is not None:
                covered = sum(cell in ahead for cell in cells(i, q))
                if covered:
                    score += 5 + (25 if forced else 20) * covered // area[i]
            if q == hint:
                score -= (79 if forced else 99) if dense is not None else (
                    44 if forced else 58
                )
            result.append((score, q))

        result.sort(key=lambda item: item[0])
        return result

    pushed = []
    work = 9 * n + 64
    branch_limit = min(128, 48 + n)
    branch = branch_limit

    def prepend(blockers, parent, tail):
        for i in sorted(blockers, key=lambda j: (area[j], -rank[j])):
            if step.assigned(i) is None:
                tail = i, parent, tail
        return tail

    def resolve(pending):
        nonlocal work, branch
        while pending is not None:
            i, parent, tail = pending
            if step.assigned(i) is None:
                break
            pending = tail
        if pending is None:
            return True

        forced = parent is not None
        if forced and (work <= 0 or branch <= 0 or step.exhausted()):
            return False
        for _, q in candidates(i, parent):
            if forced:
                if work <= 0 or branch <= 0 or step.exhausted():
                    return False
                work -= 1
                branch -= 1

            ok, blockers = step.check(i, q)
            if not ok or (blockers and (work <= 0 or branch <= 0 or step.exhausted())):
                continue

            mark = step.mark()
            saved = len(pushed)
            step.assign(i, q)
            if forced:
                pushed.append((i, parent))
            if resolve(prepend(blockers, i, tail) if blockers else tail):
                return True
            step.undo(mark)
            del pushed[saved:]
        return False

    pending = None
    for i in fixed:
        pending = prepend(step.blockers_of(i), i, pending)
    if not resolve(pending):
        return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is None:
            branch = branch_limit
            resolve((i, None, None))

    next_yields = {}
    for i, (leader, direction, until) in yielding.items():
        p = poses[leader]
        q = step.assigned(leader) or p
        if now < until and (q[0] - p[0], q[1] - p[1]) in ((0, 0), direction):
            next_yields[i] = leader, direction, until, step.assigned(i) or poses[i], q

    for i, leader in pushed:
        p = poses[leader]
        q = step.assigned(leader)
        dx, dy = q[0] - p[0], q[1] - p[1]
        if abs(dx) + abs(dy) == 1 and view.dist(leader, q) > 0:
            next_yields[i] = leader, (dx, dy), now + 4, step.assigned(i), q
    memory["yields"] = next_yields
