memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    now = step.time
    poses = tuple(step.pose(i) for i in range(n))
    dist = [view.dist(i, p) for i, p in enumerate(poses)]
    total = sum(min(d, view.INF) for d in dist)
    finished = dist.count(0)
    fixed = tuple(step.constrained())
    small = n <= 32
    rank = [n] * n
    for k, i in enumerate(order):
        rank[i] = k

    if memory.get("time") != now - 1:
        agents = view.agents
        areas = [a["area"] for a in agents]
        goals = []
        for i, agent in enumerate(agents):
            x, y, h = agent["goal"]
            goals.append((x, y, poses[i][2] if h is None else h))

        front = None
        flow = None
        if not small:
            spans = (view.width, view.height)
            shifts = [
                sum(goals[i][axis] - poses[i][axis] for i in range(n))
                for axis in (0, 1)
            ]
            axis = max((0, 1), key=lambda k: abs(shifts[k]) / spans[k])
            if 8 * abs(shifts[axis]) >= n * spans[axis]:
                sign = 1 if shifts[axis] > 0 else -1
                depths = [sign * p[axis] for p in goals]
                spread = sorted(depths)
                if 3 * (spread[9 * n // 10] - spread[n // 10]) <= 2 * spans[axis]:
                    front = depths

            large = [i for i in range(n) if areas[i] > 1]
            if len(large) >= 12 and all(a["motion"] == "translate4" for a in agents):
                shifts = [
                    sum(areas[i] * (goals[i][a] - poses[i][a]) for i in large)
                    for a in (0, 1)
                ]
                axis = max((0, 1), key=lambda a: abs(shifts[a]))
                travel = sum(
                    areas[i] * abs(goals[i][axis] - poses[i][axis])
                    for i in large
                )
                if travel and 5 * abs(shifts[axis]) >= 3 * travel:
                    blocked = sum(
                        not view.free(
                            (2 * x + 1) * view.width // 16,
                            (2 * y + 1) * view.height // 16,
                        )
                        for x in range(8)
                        for y in range(8)
                    )
                    if blocked <= 2:
                        sign = 1 if shifts[axis] > 0 else -1
                        depths = [
                            sign * goals[i][axis] if not view.fits(i, goals[i])
                            else min(sign * c[axis] for c in view.cells(i, goals[i]))
                            for i in range(n)
                        ]
                        flow = (axis, sign, depths)

        memory.clear()
        memory.update(
            poses=poses, visits=[{} for _ in range(n)], best=dist[:],
            stalls=[0] * n, low=total, quiet=0, recent={}, repeats=0,
            paths={}, origin=now, loose={}, next_plan=now, serial=0,
            promote=None, parking=None, yields={}, offsets={}, front=front,
            goals=goals, areas=areas, flow=flow, peak_finished=finished,
            arrival=now, recovery=None, recovery_due=now, recovery_trial=0,
        )

    previous = memory["poses"]
    visits = memory["visits"]
    stalls = memory["stalls"]
    best = memory["best"]
    areas = memory["areas"]
    for i, p in enumerate(poses):
        if p != previous[i]:
            trail = visits[i]
            trail.pop(previous[i], None)
            trail[previous[i]] = now - 1
            if len(trail) > 14:
                del trail[next(iter(trail))]
        if dist[i] == 0 or dist[i] < best[i]:
            best[i] = dist[i]
            stalls[i] = 0
        else:
            stalls[i] = min(48, stalls[i] + 1)

    if total < memory["low"]:
        memory["low"] = total
        memory["quiet"] = 0
    else:
        memory["quiet"] += 1
    quiet = memory["quiet"]

    if finished > memory["peak_finished"]:
        memory["peak_finished"] = finished
        memory["arrival"] = now

    recent = memory["recent"]
    last = recent.pop(poses, None)
    repeats = memory["repeats"]
    if last is not None and now - last <= 12:
        repeats = min(18, repeats + 2)
    else:
        repeats = max(0, repeats - 1)
    recent[poses] = now
    if len(recent) > 16:
        del recent[next(iter(recent))]
    memory.update(time=now, poses=poses, repeats=repeats)

    if total == 0 and not fixed:
        return

    def replay(targets, moves_only):
        for i in fixed:
            if step.assigned(i) != targets[i]:
                return False

        mark = step.mark()
        pending = []
        for i in fixed:
            pending.extend(step.blockers_of(i))
        roots = (i for i in order if not moves_only or targets[i] != poses[i])
        while True:
            i = pending.pop() if pending else next(roots, None)
            if i is None:
                return True
            if step.assigned(i) is not None:
                continue
            q = targets[i]
            if step.exhausted() or (moves_only and q == poses[i]):
                break
            ok, blockers = step.check(i, q)
            if not ok or (blockers and step.exhausted()):
                break
            step.assign(i, q)
            pending.extend(sorted(blockers, key=lambda j: (areas[j], -rank[j])))

        step.undo(mark)
        return False

    def play_recovery(record):
        origin, duration, start, schedule = record
        t = now - origin
        if t < 0 or t >= duration:
            return False
        targets = list(start)
        for i, p in enumerate(poses):
            path = schedule.get(i)
            if path is None:
                if p != start[i]:
                    return False
            else:
                if p != path[min(t, len(path) - 1)]:
                    return False
                targets[i] = path[min(t + 1, len(path) - 1)]
        return replay(targets, True)

    recovery = memory["recovery"]
    if recovery is not None:
        if play_recovery(recovery):
            return
        memory["recovery"] = None

    age = now - memory["origin"]
    paths = {}
    loose = {
        i: record for i, record in memory["loose"].items()
        if now <= record[2] and dist[i] > 0
    }
    for i, path in memory["paths"].items():
        t = min(age, len(path) - 1)
        if poses[i] == path[t]:
            paths[i] = path
            loose.pop(i, None)
        elif len(path) > 1 and dist[i] > 0:
            loose[i] = (path, t, now + 3)
    lost = len(paths) != len(memory["paths"])
    memory["paths"] = paths
    memory["loose"] = loose

    def play_full():
        targets = [paths[i][min(age + 1, len(paths[i]) - 1)] for i in range(n)]
        return replay(targets, False)

    if len(paths) == n and play_full():
        memory["yields"].clear()
        return

    def make_recovery(serial):
        active = [i for i in order if 0 < dist[i] < view.INF]
        if not active:
            return None

        variant = serial % 5
        flow = memory["flow"]
        depth = memory["front"] if flow is None else flow[2]
        if depth is not None:
            active.sort(key=lambda i: (-depth[i], -areas[i], -stalls[i], rank[i]))
            pool = active[:min(12, len(active))]
        else:
            active.sort(key=lambda i: (
                i != memory["promote"], -areas[i], -stalls[i], -dist[i], rank[i]
            ))
            pool = active if variant == 4 else active[:min(8, len(active))]
        lead = pool[(3 * (serial // 5) + (0, 0, 1, 0, 2)[variant]) % len(pool)]

        table = view.toolbox.new_table()
        schedule = {}
        deadlines = {}
        route_cells = set()
        end_cells = set()
        cell_cache = {}
        horizon = 0

        def footprint(i, p):
            key = (i, p)
            cells = cell_cache.get(key)
            if cells is None:
                cells = view.cells(i, p)
                cell_cache[key] = cells
            return cells

        occupants = {
            cell: i for i, p in enumerate(poses) for cell in footprint(i, p)
        }

        def crossings(i, path, limit):
            for t in range(1, min(len(path), limit + 1)):
                if path[t] == path[t - 1]:
                    continue
                for cell in footprint(i, path[t]):
                    j = occupants.get(cell)
                    if j is not None and j != i:
                        yield t, j

        def reserve(i, path):
            nonlocal horizon
            table.add_path(i, path)
            schedule[i] = path
            deadlines.pop(i, None)
            horizon = max(horizon, len(path) - 1)
            end_cells.update(footprint(i, path[-1]))
            for p in dict.fromkeys(path):
                route_cells.update(footprint(i, p))
            for t, j in crossings(i, path, len(path) - 1):
                if j not in schedule:
                    deadlines[j] = min(t, deadlines.get(j, t))

        path = table.path(lead, poses[lead], 4600 if small else 2300)
        if not path or len(path) < 2:
            return None
        if variant == 3:
            path = path[:(11 if small else 15)]
        hit = next(crossings(lead, path, 10), None)
        if hit is not None:
            delay = max(0, (1, 5, 8, 4, 10)[variant] - hit[0])
            path = [poses[lead]] * delay + list(path)
        reserve(lead, path)
        lead_horizon = len(path) - 1

        if variant == 2 and depth is not None:
            for i in active[:10]:
                if i == lead or i in deadlines or step.exhausted():
                    continue
                if flow is not None:
                    lateral = 1 - flow[0]
                    if abs(poses[i][lateral] - poses[lead][lateral]) < 4:
                        continue
                path = table.path(i, poses[i], 1000)
                if path and len(path) > 1:
                    reserve(i, path)
                    lead_horizon = max(lead_horizon, len(path) - 1)
                    break

        def refuge(i):
            start = poses[i]
            max_nodes = 110 if small else 62
            max_depth = 11 if small else 7
            wait_limit = 10 if small else 7

            def retime(p, parents):
                route = []
                q = p
                while q != start:
                    route.append(q)
                    q = parents[q]
                result = [start]
                waits = wait_limit
                for q in reversed(route):
                    a = result[-1]
                    t = len(result) - 1
                    while not table.step_ok(i, a, q, t):
                        if not waits or not table.step_ok(i, a, a, t):
                            return None
                        result.append(a)
                        waits -= 1
                        t += 1
                    result.append(q)
                return result

            for avoid_occupied in (True, False):
                fallback = None
                parents = {start: None}
                queue = [(start, 0)]
                probes = 0
                for p, d in queue:
                    if step.exhausted():
                        return None
                    if d:
                        cells = footprint(i, p)
                        clear = route_cells.isdisjoint(cells)
                        if clear or (fallback is None and end_cells.isdisjoint(cells)):
                            probes += 1
                            path = retime(p, parents)
                            if path:
                                if clear:
                                    return path
                                if all(
                                    table.step_ok(i, p, p, t)
                                    for t in range(len(path) - 1, horizon + 1)
                                ):
                                    fallback = path
                            if probes >= 16:
                                break

                    if d >= max_depth or len(queue) >= max_nodes:
                        continue
                    choices = []
                    for q in view.neighbours(i, p):
                        if q in parents:
                            continue
                        cells = footprint(i, q)
                        occupied = sum(
                            j is not None and j != i and j not in schedule
                            for j in (occupants.get(cell) for cell in cells)
                        )
                        if occupied and avoid_occupied:
                            continue
                        covered = sum(cell in route_cells for cell in cells)
                        choices.append((occupied, covered, view.dist(i, q), q))
                    for _, _, _, q in sorted(choices):
                        parents[q] = p
                        queue.append((q, d + 1))
                        if len(queue) >= max_nodes:
                            break
                if fallback is not None:
                    return fallback
            return None

        pushed = 0
        limit = min(n - 1, 18 if small else 28)
        while deadlines:
            if pushed >= limit or step.exhausted():
                return None
            i = min(deadlines, key=lambda j: (deadlines[j], -areas[j], rank[j]))
            pushed += 1
            park_first = (
                (depth is not None and depth[i] < depth[lead] - 3)
                or (variant in (3, 4) and dist[i] > 9)
            )
            path = refuge(i) if park_first else None
            if path is None and not step.exhausted():
                candidate = table.path(i, poses[i], 2800 if small else 1200)
                if candidate and len(candidate) > 1:
                    path = candidate
            if path is None and not park_first:
                path = refuge(i)
            if path is None:
                return None
            reserve(i, path)

        for i in sorted(active, key=lambda i: (dist[i], rank[i]))[:6]:
            if step.exhausted():
                break
            if i in schedule:
                continue
            path = table.path(i, poses[i], 750 if small else 450)
            if path and len(path) > 1 and not any(
                j not in schedule for _, j in crossings(i, path, len(path) - 1)
            ):
                reserve(i, path)

        duration = min(horizon, lead_horizon + (8 if small else 5), 64 if small else 36)
        return now, duration, poses, schedule

    arrival_age = now - memory["arrival"]
    directional = memory["flow"] is not None or memory["front"] is not None
    recovery_stall = (
        (small and arrival_age >= 14 and quiet >= 7)
        or (directional and arrival_age >= 20 and quiet >= 12)
        or (arrival_age >= 12 and repeats >= 8)
    )
    live = any(age + 1 < len(path) for path in paths.values())
    if (
        not fixed and recovery_stall and now >= memory["recovery_due"]
        and (not live or repeats >= 6 or arrival_age >= 28)
        and not step.exhausted()
    ):
        serial = memory["recovery_trial"]
        memory["recovery_trial"] = serial + 1
        memory["recovery_due"] = now + (6 if small else 8)
        recovery = make_recovery(serial)
        if recovery is not None and play_recovery(recovery):
            memory["recovery"] = recovery
            memory["recovery_due"] = now + recovery[1] + 5
            memory["paths"] = {}
            memory["next_plan"] = now + 1
            loose.clear()
            memory["yields"].clear()
            return

    def parking_dependencies(movers):
        owners = {}
        for j, goal in enumerate(memory["goals"]):
            if view.fits(j, goal):
                for cell in view.cells(j, goal):
                    owners.setdefault(cell, []).append(j)

        edges = [{} for _ in range(n)]
        for i in movers:
            p, d = poses[i], dist[i]
            direction = (0, 0)
            for _ in range(min(d, 88)):
                downhill = [
                    q for q in view.neighbours(i, p)
                    if q != p and view.dist(i, q) < d
                ]
                if not downhill:
                    break
                q = min(downhill, key=lambda r: (
                    (r[0] - p[0], r[1] - p[1]) != direction, r
                ))
                weight = 3 if len(downhill) == 1 else 1
                for cell in view.cells(i, q):
                    for j in owners.get(cell, ()):
                        if j != i:
                            edges[i][j] = max(weight, edges[i].get(j, 0))
                direction = (q[0] - p[0], q[1] - p[1])
                p, d = q, view.dist(i, q)
        return edges

    def plan(old):
        serial = memory["serial"]
        memory["serial"] = serial + 1
        promote = memory["promote"]
        movers = [i for i in order if 0 < dist[i] < view.INF]
        if not movers:
            return {}, (), ()
        settled = [i for i in order if dist[i] == 0]
        front = memory["front"]
        wave = front is not None and (
            serial == 0 or (len(settled) >= n // 2 and serial % 4 == 0)
        )
        finish = len(movers) <= 10
        if small:
            edges = memory["parking"]
            if edges is None or (quiet >= 10 and serial % 4 == 0):
                edges = parking_dependencies(movers)
                memory["parking"] = edges
            incoming = [0] * n
            for i in movers:
                for j, weight in edges[i].items():
                    incoming[j] += weight

            remaining = set(movers)
            queue = []
            while remaining:
                i = min(remaining, key=lambda j: (
                    j != promote, incoming[j], -areas[j],
                    -dist[j] - min(stalls[j], 15), rank[j]
                ))
                remaining.remove(i)
                queue.append(i)
                for j, weight in edges[i].items():
                    incoming[j] -= weight
            queue.extend(settled)
        elif wave:
            queue = sorted(movers + settled, key=lambda i: (
                -front[i], dist[i] == 0, -areas[i], rank[i]
            ))
        elif front is not None:
            queue = sorted(movers, key=lambda i: (
                i != promote, -front[i], -min(stalls[i], 20), -areas[i], rank[i]
            ))
            queue.extend(settled)
        else:
            shift = (7 * serial) % n if quiet >= 8 else 0
            queue = sorted(movers, key=lambda i: (
                i != promote,
                (rank[i] - shift) % n - min(12, stalls[i] // 2)
                - (4 if areas[i] >= 9 else 0),
                rank[i],
            ))
            queue.extend(settled)

        occupants = {
            cell: i for i, p in enumerate(poses) for cell in view.cells(i, p)
        }

        def crossings(i, path, window):
            for t in range(1, min(len(path), window + 1)):
                if path[t] == path[t - 1]:
                    continue
                for cell in view.cells(i, path[t]):
                    j = occupants.get(cell)
                    if j is not None and j != i:
                        yield t, j

        def value(schedule):
            active = early = excess = 0
            exposed = set()
            for i, path in schedule.items():
                active += 0 < dist[i] < view.INF and len(path) > 1
                early += any(q != poses[i] for q in path[1:4])
                excess += max(0, len(path) - 1 - dist[i])
                if len(schedule) < n:
                    exposed.update(
                        j for _, j in crossings(i, path, 3) if j not in schedule
                    )
            return len(schedule) == n, active, -len(exposed), early, -excess

        def attempt(priority, retry, delay, reuse):
            table = view.toolbox.new_table()
            made = {}
            if reuse:
                for i, path in old.items():
                    if len(path) > 1:
                        table.add_path(i, path)
                        made[i] = path
                        if len(made) == 4:
                            break

            pending = dict.fromkeys(i for i in priority if i not in made)
            urgent = {}
            failed = None
            failures = 0
            if small or finish or (wave and not retry):
                limit = len(pending)
            else:
                limit = min(len(pending), 17 if retry else 27)

            for k in range(limit):
                if not pending or step.exhausted():
                    break
                if urgent:
                    i = min(urgent, key=lambda j: (urgent[j], -areas[j], rank[j]))
                    del urgent[i]
                else:
                    i = next(iter(pending))
                del pending[i]

                if small or finish:
                    cap = 3000 if retry and k < 3 else 1900
                else:
                    cap = 1650 if retry and k < 3 else 1050 if k < 7 else 650

                path = table.path(i, poses[i], cap)
                if not path:
                    if failed is None:
                        failed = i
                    failures += 1
                    if failures >= (3 if small or retry else 5):
                        break
                    continue

                if delay and k == 0 and len(path) > 1:
                    path = [poses[i]] * delay + list(path)
                table.add_path(i, path)
                made[i] = path
                for t, j in crossings(i, path, 7 if delay else 5):
                    if j in pending:
                        urgent[j] = min(t, urgent.get(j, t))
            return made, failed

        reuse = not small and not wave and quiet < 8 and serial % 3 == 2
        chosen, failed = attempt(queue, False, 0, reuse)
        chosen_value = value(chosen)
        if (
            failed is not None and not step.exhausted()
            and (small or finish or quiet >= 7 or chosen_value[1] <= 2)
        ):
            crossing = None
            if serial % 3 != 0 or dist[failed] == 0 or quiet >= 9:
                hits = [
                    (t, rank[i], i)
                    for i, path in chosen.items()
                    for t, j in crossings(i, path, 6)
                    if j == failed
                ]
                if hits:
                    crossing = min(hits)[2]

            if crossing is None:
                first = [failed]
                delay = 0
            else:
                first = [crossing, failed]
                delay = 2 + (serial // 2) % 3
            retry_queue = first + [i for i in queue if i not in first]
            alternate, failed_again = attempt(retry_queue, True, delay, False)
            alternate_value = value(alternate)
            if alternate_value > chosen_value:
                chosen, chosen_value = alternate, alternate_value
            if failed_again is not None and failed_again != failed:
                failed = failed_again

        memory["promote"] = None if len(chosen) == n else failed
        return chosen, chosen_value, value(old)

    if now >= memory["next_plan"] and (
        not live or lost or age >= (9 if small else 8)
    ):
        tails = {
            i: path[min(age, len(path) - 1):]
            for i, path in paths.items()
        }
        candidate, new_value, old_value = plan(tails)
        memory["next_plan"] = now + (4 if small else 5)
        if candidate and (new_value[0] or new_value[1]) and (
            new_value > old_value
            or (quiet >= 8 and new_value[:2] >= old_value[:2])
        ):
            paths, age = candidate, 0
            memory["paths"] = paths
            memory["origin"] = now
            loose.clear()
            if len(paths) == n and play_full():
                memory["yields"].clear()
                return

    hints = {}
    for i, path in paths.items():
        if age + 1 < len(path):
            hints[i] = (path[age + 1], 51)

    for i, (path, cursor, until) in tuple(loose.items()):
        if i in paths:
            del loose[i]
            continue
        p = poses[i]
        end = min(cursor + 2, len(path) - 2)
        begin = max(0, cursor - 2)
        for t in range(end, begin - 1, -1):
            if path[t] == p:
                hints[i] = (path[t + 1], 25)
                loose[i] = (path, t, until)
                break
        else:
            for t in range(min(cursor + 2, len(path) - 1), begin - 1, -1):
                q = path[t]
                if q[2] == p[2] and abs(q[0] - p[0]) + abs(q[1] - p[1]) == 1:
                    hints[i] = (q, 18)
                    break

    offsets = memory["offsets"]

    def box(i, p):
        x, y, h = p
        key = (i, h)
        if key not in offsets:
            cells = view.cells(i, p)
            offsets[key] = (
                min(a for a, b in cells) - x, min(b for a, b in cells) - y,
                max(a for a, b in cells) + 1 - x,
                max(b for a, b in cells) + 1 - y,
            )
        a, b, c, d = offsets[key]
        return x + a, y + b, x + c, y + d

    traffic = {}
    for t in range(age + 1, age + 4):
        count = 0
        for i, path in paths.items():
            if t >= len(path) or path[t] == path[t - 1]:
                continue
            a, b, c, d = box(i, path[t])
            strength = 31 - 6 * (t - age - 1)
            for x in range(a, c):
                for y in range(b, d):
                    weights = traffic.setdefault((x, y), {})
                    weights[i] = max(strength, weights.get(i, 0))
            count += 1
            if count >= 24:
                break
    for cell, weights in traffic.items():
        leader = max(weights, key=weights.get)
        peak = weights.pop(leader)
        traffic[cell] = (leader, peak, max(weights.values(), default=0))

    yielding = {}
    for i, (j, direction, until, p, q) in memory["yields"].items():
        if now <= until and poses[i] == p and poses[j] == q and dist[j] > 0:
            yielding[i] = (j, direction, until)
    next_yields = {}
    memory["yields"] = next_yields
    lanes = {}

    def lane(i, p, direction):
        key = (i, p, direction)
        if key not in lanes:
            x, y, h = p
            dx, dy = direction
            end = p
            for k in range(1, 4):
                q = (x + k * dx, y + k * dy, h)
                if not view.fits(i, q):
                    break
                end = q
            a, b, c, d = box(i, p)
            e, f, g, h = box(i, end)
            lanes[key] = (min(a, e), min(b, f), max(c, g), max(d, h))
        return lanes[key]

    raw = {}
    scored = {}

    def options(i):
        if i not in raw:
            raw[i] = step.options(i)
        return raw[i]

    def base_scores(i):
        if i in scored:
            return scored[i]
        p = poses[i]
        momentum = (p[0] - previous[i][0], p[1] - previous[i][1])
        delay = max(0, stalls[i] - 4 - min(5, rank[i] // 10))
        explore = 0 < dist[i] < view.INF and (delay >= 4 or repeats >= 6)
        hint, confidence = hints.get(i, (None, 0))
        opts = options(i)
        result = []
        for k in step.rank(i, opts):
            opt = opts[k]
            q = opt["pose"]
            wait = opt["wait"]
            move = (q[0] - p[0], q[1] - p[1])
            delta = max(-3, min(3, opt["dist"] - dist[i]))
            root_score, push_score = 12 * delta, 8 * delta
            if opt["dist"] >= view.INF > dist[i]:
                root_score += 100
                push_score += 100

            if wait:
                if 0 < dist[i] < view.INF:
                    root_score += 2 + min(22, 2 * delay + repeats // 2)
            else:
                congestion = min(9, 2 * opt["blockers"])
                recency = max(0, 12 - (now - visits[i].get(q, now - 12)))
                root_score += congestion + recency + min(recency, delay)
                push_score += congestion + recency // 2
                if move == momentum:
                    root_score -= 2
                    push_score -= 2
                if explore:
                    noise = (
                        q[0] * 31 ^ q[1] * 19 ^ i * 7 ^ (now // 4) * 13
                    ) & 7
                    root_score += noise
                    push_score += noise // 2

            region = box(i, q)
            if traffic:
                coverage = peak = 0
                a, b, c, d = region
                for x in range(a, c):
                    for y in range(b, d):
                        entry = traffic.get((x, y))
                        if entry is not None:
                            owner, strength, alternate = entry
                            strength = alternate if owner == i else strength
                            coverage += strength
                            peak = max(peak, strength)
                penalty = coverage // areas[i] + peak // 5
                root_score += penalty
                push_score += penalty

            if q == hint:
                root_score -= confidence
                push_score -= 3 * confidence // 4
            result.append((q, wait, move, region, root_score, push_score))
        scored[i] = result
        return result

    def candidates(i, parent):
        forced = parent is not None
        ahead = direction = None
        if forced:
            p, q = poses[parent], step.assigned(parent)
            dx, dy = q[0] - p[0], q[1] - p[1]
            if abs(dx) + abs(dy) == 1 and dist[parent] > 1:
                direction = (dx, dy)
                ahead = lane(parent, q, direction)
        elif i in yielding:
            j, direction, _ = yielding[i]
            p = poses[j]
            q = step.assigned(j) or p
            if (q[0] - p[0], q[1] - p[1]) in ((0, 0), direction):
                ahead = lane(j, q, direction)

        result = []
        for q, wait, move, region, root_score, push_score in base_scores(i):
            if forced and wait:
                continue
            score = push_score if forced else root_score
            if forced and move == direction:
                score -= 4
            if ahead is not None:
                a, b, c, d = region
                e, f, g, h = ahead
                covered = (
                    max(0, min(c, g) - max(a, e))
                    * max(0, min(d, h) - max(b, f))
                )
                if covered:
                    score += 5 + (24 if forced else 18) * covered // areas[i]
            result.append((score, q))
        result.sort(key=lambda item: item[0])
        return result

    pushes = []
    work = 8 * n + 64
    branch_limit = 44 + min(64, n // 2)
    branch = branch_limit

    def prepend(blockers, parent, tail):
        pending = [i for i in blockers if step.assigned(i) is None]
        pending.sort(
            key=lambda i: (len(options(i)), -areas[i], rank[i]), reverse=True
        )
        for i in pending:
            tail = (i, parent, tail)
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
            if not ok:
                continue
            if blockers and (work <= 0 or branch <= 0 or step.exhausted()):
                continue

            mark = step.mark()
            saved = len(pushes)
            step.assign(i, q)
            if forced:
                pushes.append((i, parent))
            remaining = prepend(blockers, i, tail) if blockers else tail
            if resolve(remaining):
                return True
            step.undo(mark)
            del pushes[saved:]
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

    for i, (j, direction, until) in yielding.items():
        p = poses[j]
        q = step.assigned(j) or p
        if now < until and (q[0] - p[0], q[1] - p[1]) in ((0, 0), direction):
            next_yields[i] = (j, direction, until, step.assigned(i) or poses[i], q)

    for i, j in pushes:
        p, q = poses[j], step.assigned(j)
        dx, dy = q[0] - p[0], q[1] - p[1]
        if abs(dx) + abs(dy) == 1 and view.dist(j, q) > 0:
            next_yields[i] = (j, (dx, dy), now + 4, step.assigned(i), q)
