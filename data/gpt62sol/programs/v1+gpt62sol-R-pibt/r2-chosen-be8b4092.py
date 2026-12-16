from collections import deque
from heapq import heappop, heappush
import random


memory = {}


def generate(order, step, view) -> None:
    order = tuple(order)
    if not order:
        return

    now = step.time
    n = step.n_agents
    poses = tuple(step.pose(i) for i in range(n))
    previous_time = memory.get("time", now)
    if (
        now < previous_time
        or now > previous_time + 1
        or (now == previous_time and memory.get("poses", poses) != poses)
    ):
        memory.clear()
    memory["time"] = now
    memory["poses"] = poses

    fixed = tuple(step.constrained())
    rank = {i: k for k, i in enumerate(order)}
    route_start, routes = memory.get("routes", (now, {}))

    def path_pose(path, offset):
        return path[min(offset, len(path) - 1)]

    age = now - route_start
    routes = {
        i: path for i, path in routes.items()
        if age >= 0 and path_pose(path, age) == poses[i]
    }

    def replay(paths, start):
        offset = now + 1 - start
        targets = [path_pose(paths[i], offset) for i in range(n)]
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        mark = step.mark()
        pending = list(reversed(order))
        while pending:
            i = pending.pop()
            target = targets[i]
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned == target:
                    continue
                step.undo(mark)
                return False
            if step.exhausted():
                step.undo(mark)
                return False
            ok, blockers = step.check(i, target)
            if not ok:
                step.undo(mark)
                return False
            step.assign(i, target)
            pending.extend(reversed(tuple(blockers)))
        return True

    if len(routes) == n:
        if replay(routes, route_start):
            return
        routes = {}

    states = [step.state(i) for i in range(n)]
    distances = [state["dist"] for state in states]
    at_goal = [state["at_goal"] for state in states]
    areas = [agent["area"] for agent in view.agents]
    active = [i for i in order if not at_goal[i] and distances[i] < view.INF]

    if "recent" not in memory:
        memory["recent"] = deque(maxlen=12)
        memory["trails"] = [deque(maxlen=10) for i in range(n)]
        memory["best_distances"] = distances[:]
        memory["gains"] = [now] * n
        memory["cooldown"] = [now] * n
        memory["denied"] = [deque(maxlen=4) for i in range(n)]
        memory["was_goal"] = at_goal[:]

    recent = memory["recent"]
    trails = memory["trails"]
    best_distances = memory["best_distances"]
    gains = memory["gains"]
    cooldown = memory["cooldown"]
    denied = memory["denied"]
    if memory.get("recorded") != now:
        recent.append(poses)
        for i in order:
            trails[i].append(poses[i])
            if at_goal[i] or memory["was_goal"][i] or distances[i] < best_distances[i]:
                best_distances[i] = distances[i]
                gains[i] = now
        memory["was_goal"] = at_goal[:]
        memory["recorded"] = now

    repeats = recent.count(poses) - 1
    progress = (-sum(at_goal), sum(distances))
    best_progress, progress_time = memory.get("progress", (progress, now))
    if progress < best_progress:
        best_progress, progress_time = progress, now
    memory["progress"] = best_progress, progress_time
    stale = now - progress_time

    footprints = {}
    options = {}

    def cells(i, pose):
        key = (i, pose)
        if key not in footprints:
            footprints[key] = view.cells(i, pose)
        return footprints[key]

    def options_for(i):
        if i not in options:
            options[i] = step.options(i)
        return options[i]

    def dense_layout():
        map_area = view.width * view.height
        if n < 96 or 100 * sum(areas) < 32 * map_area or map_area > 8192:
            return None

        starts = []
        goals = []
        for agent in view.agents:
            start = agent["start"]
            x, y, h = agent["goal"]
            if agent["motion"] != "translate4" or (h is not None and h != start[2]):
                return None
            starts.append(start)
            goals.append((x, y, start[2]))

        sample = [i for i in range(n) if areas[i] > 1] or list(range(n))
        count = len(sample)
        orientations = []
        for axis, span in enumerate((view.width, view.height)):
            for sign in (1, -1):
                start_axis = sorted(sign * starts[i][axis] for i in sample)
                goal_axis = sorted(sign * goals[i][axis] for i in sample)
                shift = sum(goal_axis) - sum(start_axis)
                if (
                    100 * shift >= 23 * span * count
                    and start_axis[9 * count // 10] <= goal_axis[count // 10] + 2
                ):
                    orientations.append(
                        (shift / span, axis, sign, goal_axis[count // 10] - 2)
                    )
        if not orientations:
            return None
        if any(
            not view.free(x, y)
            for y in range(view.height)
            for x in range(view.width)
        ):
            return None

        _, axis, sign, inlet = max(orientations)
        cross = 1 - axis
        front = []
        stripes = []
        occupied = set()
        for i, goal in enumerate(goals):
            if not view.fits(i, goal):
                return None
            body = cells(i, goal)
            if any(cell in occupied for cell in body):
                return None
            occupied.update(body)
            front.append(max(sign * cell[axis] for cell in body))
            stripes.append(tuple(sorted({cell[cross] for cell in body})))

        sequence = tuple(sorted(range(n), key=lambda i: (-front[i], -areas[i], i)))
        predecessor = [()] * n
        last_in_stripe = {}
        for i in sequence:
            predecessor[i] = tuple(sorted({
                last_in_stripe[row] for row in stripes[i] if row in last_in_stripe
            }))
            for row in stripes[i]:
                last_in_stripe[row] = i
        return axis, sign, inlet, starts, goals, sequence, predecessor

    if "dense_layout" not in memory:
        memory["dense_layout"] = dense_layout()
    layout = memory["dense_layout"] if not fixed else None

    parked = set()
    waiting_depth = [0] * n
    thaw = False
    jam = 0
    if layout is not None:
        axis, sign, inlet, starts, goals, sequence, predecessor = layout
        cross = 1 - axis
        for i in sequence:
            waiting_depth[i] = max(
                (1 + waiting_depth[j] for j in predecessor[i] if j not in parked),
                default=0,
            )
            if at_goal[i] and waiting_depth[i] == 0:
                parked.add(i)
        peak, last_parked = memory.get("packing_progress", (-1, now))
        if len(parked) > peak:
            peak, last_parked = len(parked), now
        memory["packing_progress"] = peak, last_parked
        jam = now - last_parked
        thaw = jam >= 24 and (jam - 24) % 18 < 4

    def parking_order():
        targets = []
        owners = {}
        for i in range(n):
            x, y, h = view.agents[i]["goal"]
            target = (x, y, poses[i][2] if h is None else h)
            targets.append(target)
            for cell in cells(i, target):
                owners.setdefault(cell, []).append(i)

        counts = [[] for i in range(n)]
        affected = [[] for i in range(n)]
        for i, target in enumerate(targets):
            for pose in view.neighbours(i, target):
                if pose == target:
                    continue
                blockers = {j for cell in cells(i, pose) for j in owners.get(cell, ())}
                blockers.discard(i)
                entrance = len(counts[i])
                counts[i].append(len(blockers))
                for j in blockers:
                    affected[j].append((i, entrance))

        def key(i):
            return min(counts[i], default=n + 1), areas[i], i

        heap = []
        for i in range(n):
            heappush(heap, key(i))
        remaining = set(range(n))
        last_first = []
        while remaining:
            entry = heappop(heap)
            i = entry[2]
            if i not in remaining or entry != key(i):
                continue
            remaining.remove(i)
            last_first.append(i)
            for j, entrance in affected[i]:
                if j in remaining:
                    counts[j][entrance] -= 1
                    heappush(heap, key(j))
        return tuple(reversed(last_first))

    def route_score(paths, start):
        offset = now - start
        covered = [i for i in active if i in paths]
        eta = sum(max(0, len(paths[i]) - 1 - offset) for i in covered)
        moving = sum(path_pose(paths[i], offset + 1) != poses[i] for i in covered)
        return len(covered), -eta, moving, len(paths)

    if active and not fixed and not step.exhausted() and now >= memory.get("retry", now):
        round_number = memory.get("round", 0)
        memory["round"] = round_number + 1
        if layout is None:
            delay = 3 if repeats >= 2 else 5
        else:
            delay = 9 if n - len(parked) <= 24 else 21
        memory["retry"] = now + delay

        by_size = tuple(sorted(order, key=lambda i: (
            at_goal[i], -areas[i], -distances[i]
        )))
        by_priority = tuple(sorted(order, key=lambda i: at_goal[i]))
        by_distance = tuple(sorted(order, key=lambda i: (
            at_goal[i], -distances[i], -areas[i]
        )))
        phase = round_number % 5
        priority = by_size
        if layout is not None:
            if phase == 0 or phase == 2:
                priority = sequence
            elif phase == 1:
                priority = tuple(sorted(sequence, key=lambda i: (waiting_depth[i], -areas[i])))
            elif phase == 3:
                failed = memory.get("failed")
                if failed in rank:
                    priority = (failed,) + tuple(i for i in sequence if i != failed)
        elif phase == 1:
            priority = by_priority
        elif phase == 2:
            if "parking" not in memory:
                memory["parking"] = parking_order()
            priority = memory["parking"]
        elif phase == 3:
            priority = by_distance
            failed = memory.get("failed")
            if failed in rank:
                priority = (failed,) + tuple(i for i in priority if i != failed)
        elif phase == 4:
            rng = random.Random(
                (now + 1) * 1000003 + n * 257 + view.width * 17 + view.height
            )
            shuffled = list(order)
            rng.shuffle(shuffled)
            shuffled.sort(key=lambda i: at_goal[i])
            priority = tuple(shuffled)

        retained = {}
        if layout is None and routes and phase == 1 and repeats < 2 and stale < 8:
            retained = {
                i: path[min(now - route_start, len(path) - 1):]
                for i, path in routes.items()
            }

        best_score = route_score(routes, route_start)
        tried = set()
        attempts = 3 if round_number == 0 else 2
        if layout is not None:
            attempts = 2 if round_number == 0 or n - len(parked) <= 24 else 1
        for attempt in range(attempts):
            if step.exhausted():
                break
            if not retained and priority in tried:
                break
            if not retained:
                tried.add(priority)
            table = view.toolbox.new_table()
            paths = dict(retained)
            if layout is not None and not thaw:
                paths.update((i, [poses[i]]) for i in sequence if i in parked)
            for i, path in paths.items():
                table.add_path(i, path)

            failed = None
            for i in priority:
                if i in paths:
                    continue
                if step.exhausted():
                    break
                if distances[i] >= view.INF:
                    continue
                cap = min(3600, 600 + 30 * min(distances[i], 70) + 10 * n)
                if layout is not None and n - len(parked) > 24:
                    cap = min(1600, 520 + 18 * distances[i])
                path = table.path(i, poses[i], cap=cap)
                if not path:
                    if failed is None:
                        failed = i
                    continue
                table.add_path(i, path)
                paths[i] = path

            if len(paths) == n and replay(paths, now):
                memory["routes"] = now, paths
                memory["lease"] = None
                memory.pop("dense_leaders", None)
                return

            score = route_score(paths, now)
            if score > best_score:
                routes, route_start, best_score = paths, now, score
            if failed is not None:
                memory["failed"] = failed
                promoted = (failed,) + tuple(i for i in priority if i != failed)
            else:
                promoted = priority
            priority = next(
                (p for p in (promoted, by_priority, by_distance, by_size) if p not in tried),
                priority,
            )
            retained = {}

    memory["routes"] = route_start, routes
    offset = now - route_start
    targets = {i: path_pose(path, offset + 1) for i, path in routes.items()}

    def wait_if_clear(i):
        ok, blockers = step.check(i, poses[i])
        if ok and not blockers:
            step.assign(i, poses[i])

    def dense_step():
        ready = [i for i in active if waiting_depth[i] == 0]
        ready_set = set(ready)
        locked = set() if thaw else parked
        owners = {cell: i for i in order for cell in cells(i, poses[i])}
        locked_cells = {cell for cell, i in owners.items() if i in locked}

        for i in sequence:
            if i in locked:
                wait_if_clear(i)

        leaders = {}
        for i, entry in memory.get("dense_leaders", {}).items():
            start, best, gain, last_edge = entry
            if i not in ready_set:
                continue
            if distances[i] < best:
                best, gain = distances[i], now
            stalled = now - gain >= 8
            if stalled or now - start >= 20:
                if stalled and last_edge is not None and last_edge[0] == poses[i]:
                    denied[i].append(last_edge)
                cooldown[i] = now + (6 if stalled else 2)
            else:
                leaders[i] = start, best, gain, last_edge

        def leader_priority(i):
            return (
                -min(28, now - gains[i]) - 2 * areas[i] + distances[i] // 3,
                -sign * goals[i][axis],
                rank[i],
            )

        available = sorted(
            (i for i in ready if i not in leaders and now >= cooldown[i]),
            key=leader_priority,
        )
        for i in available:
            if len(leaders) >= 3:
                break
            if all(
                abs(goals[i][cross] - goals[j][cross]) >= 6
                and abs(poses[i][cross] - poses[j][cross]) >= 4
                for j in leaders
            ):
                leaders[i] = now, distances[i], now, None
        if not leaders and ready:
            i = min(ready, key=lambda j: (cooldown[j], leader_priority(j)))
            leaders[i] = now, distances[i], now, None

        pressure = {}
        contact = {}
        lead_next = {}
        horizon = 7

        def lane(i):
            start = poses[i]
            heap = [(10 * distances[i], distances[i], 0, 0, start)]
            nodes = {start: (0, None)}
            best = None
            end = start
            expansions = 0
            while heap and expansions < 68:
                estimate, distance, cost, depth, pose = heappop(heap)
                if cost != nodes[pose][0]:
                    continue
                expansions += 1
                if depth:
                    key = estimate, distance, -depth
                    if best is None or key < best:
                        best, end = key, pose
                    if depth == horizon or distance == 0:
                        end = pose
                        break
                for nxt in view.neighbours(i, pose):
                    if nxt == pose:
                        continue
                    body = cells(i, nxt)
                    if any(cell in locked_cells for cell in body):
                        continue
                    occupants = {owners[cell] for cell in body if cell in owners}
                    occupants.discard(i)
                    cost_next = cost + 8 + min(16, sum(
                        2 + areas[j] // 3 + (4 if j in parked else 0)
                        for j in occupants
                    ))
                    cost_next += min(8, max((pressure.get(cell, 0) for cell in body), default=0))
                    if depth < 2:
                        cost_next += (2 + min(3, jam // 12)) * trails[i].count(nxt)
                        cost_next += 16 * denied[i].count((pose, nxt))
                    if depth == 0 and targets.get(i) == nxt:
                        cost_next -= 2
                    if nxt in nodes and nodes[nxt][0] <= cost_next:
                        continue
                    remaining = view.dist(i, nxt)
                    if remaining >= view.INF:
                        continue
                    nodes[nxt] = cost_next, pose
                    heappush(heap, (cost_next + 10 * remaining, remaining, cost_next, depth + 1, nxt))

            result = []
            while end != start:
                result.append(end)
                end = nodes[end][1]
            return result[::-1]

        for i in leaders:
            if step.exhausted():
                break
            route = lane(i)
            if not route:
                continue
            lead_next[i] = route[0]
            start, best, gain, edge = leaders[i]
            leaders[i] = start, best, gain, (poses[i], route[0])
            for depth, pose in enumerate(route, 1):
                weight = horizon + 2 - depth
                for cell in cells(i, pose):
                    pressure[cell] = max(weight, pressure.get(cell, 0))
                    j = owners.get(cell)
                    if j is not None and j not in leaders and j not in locked:
                        contact[j] = min(depth, contact.get(j, depth))

        memory["dense_leaders"] = leaders
        leader_cells = {cell for i in leaders for cell in cells(i, poses[i])}
        exposure_cache = {}

        def exposure(i, pose):
            key = i, pose
            if key not in exposure_cache:
                exposure_cache[key] = sum(pressure.get(cell, 0) for cell in cells(i, pose))
            return exposure_cache[key]

        def refuge_field(i):
            start = poses[i]
            incoming = {start: []}
            metrics = {start: (exposure(i, start), 0)}
            queue = deque([(start, 0)])
            while queue:
                pose, depth = queue.popleft()
                if depth == 6:
                    continue
                for nxt in view.neighbours(i, pose):
                    if nxt == pose:
                        continue
                    if nxt not in incoming:
                        if len(incoming) >= 44:
                            continue
                        body = cells(i, nxt)
                        if any(cell in locked_cells or cell in leader_cells for cell in body):
                            continue
                        occupants = {owners[cell] for cell in body if cell in owners}
                        occupants.discard(i)
                        incoming[nxt] = []
                        metrics[nxt] = exposure(i, nxt), len(occupants)
                        queue.append((nxt, depth + 1))
                    incoming[nxt].append(pose)

            initial_danger = metrics[start][0]
            costs = {}
            heap = []
            for pose, (danger, occupied) in metrics.items():
                if danger >= initial_danger:
                    continue
                retreat = max(0, view.dist(i, pose) - distances[i])
                cost = 3 * danger + 5 * occupied + min(8, retreat)
                costs[pose] = cost
                heappush(heap, (cost, pose))
            while heap:
                cost, pose = heappop(heap)
                if cost != costs[pose]:
                    continue
                danger, occupied = metrics[pose]
                through = cost + 4 + 3 * occupied + danger // 8
                for prev in incoming[pose]:
                    if prev not in costs or through < costs[prev]:
                        costs[prev] = through
                        heappush(heap, (through, prev))
            return costs

        clearing = sorted(contact, key=lambda i: (
            contact[i], -exposure(i, poses[i]), -areas[i], rank[i]
        ))
        refuge = {}
        for i in clearing[:8]:
            if step.exhausted():
                break
            field = refuge_field(i)
            if field:
                refuge[i] = field

        def staging_cost(i, pose):
            advance = 6 if waiting_depth[i] == 1 else 2
            limit = min(inlet, sign * starts[i][axis] + advance)
            along = sign * pose[axis]
            across = abs(pose[cross] - goals[i][cross])
            return across + 2.4 * max(0, along - limit)

        ranked = {}

        def dense_moves(i, direction):
            key = i, direction
            if key in ranked:
                return ranked[key]

            current = poses[i]
            field = refuge.get(i, {})
            current_field = field.get(current, view.INF)
            stage = staging_cost(i, current) if waiting_depth[i] else 0
            current_danger = exposure(i, current) if pressure else 0
            visit_weight = 0.25 + min(1.25, jam * 0.035)

            def preference(option):
                pose = option["pose"]
                danger = exposure(i, pose) if pressure else 0
                value = 0.8 * option["blockers"]
                if waiting_depth[i]:
                    value += staging_cost(i, pose) - stage
                    if option["wait"] and not current_danger:
                        value -= 0.65
                else:
                    value += 5 * (option["dist"] - distances[i])
                    if option["wait"] and not at_goal[i]:
                        value += 0.6

                if i not in leaders:
                    value += 1.6 * danger / max(1, areas[i] // 2)
                if not waiting_depth[i] or current_danger:
                    value += visit_weight * trails[i].count(pose)
                if pose == targets.get(i) and i in ready_set and danger <= current_danger:
                    value -= 0.6
                if direction == (pose[0] - current[0], pose[1] - current[1]):
                    value -= 1.7

                if i in lead_next:
                    if pose == lead_next[i]:
                        return 0, value
                    if option["wait"] and now - leaders[i][2] < 4:
                        return 1, value
                    return 2, value

                cost = field.get(pose, view.INF)
                if cost < current_field:
                    return 0, cost + 0.22 * value
                return 1, value

            ranked[key] = sorted(options_for(i), key=preference)
            return ranked[key]

        def push_order(i):
            return i not in refuge, len(options_for(i)), -areas[i], rank[i]

        def place_dense(root):
            urgent = root in leaders or root in refuge
            allowance = 144 if urgent else (54 if root in ready_set else 20)

            def resolve(pending):
                nonlocal allowance
                while pending and step.assigned(pending[0][0]) is not None:
                    pending = pending[1:]
                if not pending:
                    return True
                if allowance <= 0 or step.exhausted():
                    return False

                i, direction = pending[0]
                current = poses[i]
                rest = pending[1:]
                for option in dense_moves(i, direction):
                    if i != root and option["wait"]:
                        continue
                    if allowance <= 0 or step.exhausted():
                        return False
                    allowance -= 1
                    pose = option["pose"]
                    ok, blockers = step.check(i, pose)
                    if not ok:
                        continue
                    mark = step.mark()
                    step.assign(i, pose)
                    shift = pose[0] - current[0], pose[1] - current[1]
                    pushed = tuple((j, shift) for j in sorted(blockers, key=push_order))
                    if resolve(pushed + rest):
                        return True
                    step.undo(mark)
                return False

            return resolve(((root, None),))

        dense_order = dict.fromkeys((*leaders, *clearing, *ready, *order))
        for i in dense_order:
            if step.assigned(i) is not None:
                continue
            if i not in parked and not step.exhausted() and place_dense(i):
                continue
            wait_if_clear(i)

    if layout is not None:
        dense_step()
        return

    demand = {}
    own_demand = {}
    for i, path in routes.items():
        own = {}
        previous = targets[i]
        for dt, weight in ((2, 3), (3, 2), (4, 1)):
            pose = path_pose(path, offset + dt)
            if pose != previous:
                for cell in cells(i, pose):
                    own[cell] = own.get(cell, 0) + weight
                    demand[cell] = demand.get(cell, 0) + weight
            previous = pose
        own_demand[i] = own

    lease = memory.get("lease")
    if lease is not None:
        i = lease["leader"]
        lane = lease["lane"]
        if len(lane) > 1 and lane[1] == poses[i]:
            lane = lane[1:]
        elif lane and lane[0] != poses[i]:
            lane = []
        lease["lane"] = lane
        if distances[i] < lease["best"]:
            lease["best"], lease["gain"] = distances[i], now
        stalled = now - lease["gain"] >= 7
        if at_goal[i] or stalled or now - lease["start"] >= 20:
            if stalled and len(lane) > 1:
                denied[i].append((lane[0], lane[1]))
            cooldown[i] = now + (6 if stalled else 3)
            lease = None

    if lease is None and (stale >= 6 or repeats >= 2):
        candidates = [i for i in active if now >= cooldown[i] and step.assigned(i) is None]
        if candidates:
            i = min(candidates, key=lambda j: (
                -min(24, now - gains[j]), -areas[j], rank[j]
            ))
            lease = dict(leader=i, lane=[], best=distances[i], start=now, gain=now)
    memory["lease"] = lease

    pressure = {}
    refuge = {}
    leader = None
    lead_next = None
    clearance_time = False
    follow_routes = repeats < 2 or now % 5 >= 2

    def exposure(i, pose):
        return max((pressure.get(cell, 0) for cell in cells(i, pose)), default=0)

    if lease is not None and not step.exhausted():
        leader = lease["leader"]
        current = poses[leader]
        horizon = 7
        owners = {cell: i for i in order for cell in cells(i, poses[i])}
        leader_body = set(cells(leader, current))

        def lane_search():
            heap = [(5 * distances[leader], 0, 0, current)]
            nodes = {current: (0, None)}
            best_key = (view.INF * 10, view.INF, 0, current)
            end = current
            expansions = 0
            while heap and expansions < 64:
                estimate, cost, depth, pose = heappop(heap)
                if nodes[pose][0] != cost:
                    continue
                expansions += 1
                distance = view.dist(leader, pose)
                key = (estimate, distance, -depth, pose)
                if depth and key < best_key:
                    best_key, end = key, pose
                if depth == horizon or distance == 0:
                    end = pose
                    break
                for nxt in view.neighbours(leader, pose):
                    if nxt == pose:
                        continue
                    distance = view.dist(leader, nxt)
                    if distance >= view.INF:
                        continue
                    occupants = {owners[cell] for cell in cells(leader, nxt) if cell in owners}
                    occupants.discard(leader)
                    edge = 4 + min(8, sum(1 + areas[j] // 3 for j in occupants))
                    if depth < 2:
                        edge += 2 * trails[leader].count(nxt)
                        edge += 14 * denied[leader].count((pose, nxt))
                    cost_next = cost + edge
                    if nxt in nodes and nodes[nxt][0] <= cost_next:
                        continue
                    nodes[nxt] = cost_next, pose
                    heappush(heap, (cost_next + 5 * distance, cost_next, depth + 1, nxt))
            result = []
            while end is not None:
                result.append(end)
                end = nodes[end][1]
            return result[::-1]

        lane = lease["lane"]
        if len(lane) < 3:
            lane = [current]
            if leader in routes and follow_routes:
                path = routes[leader]
                for dt in range(1, horizon + 1):
                    nxt = path_pose(path, offset + dt)
                    if nxt in lane or (lane[-1], nxt) in denied[leader]:
                        break
                    lane.append(nxt)
            if len(lane) == 1:
                lane = lane_search()
            lease["lane"] = lane

        contact = {}
        for depth, pose in enumerate(lane[1:], 1):
            weight = horizon + 2 - depth
            for cell in cells(leader, pose):
                pressure[cell] = max(weight, pressure.get(cell, 0))
                j = owners.get(cell)
                if j is not None and j != leader:
                    contact.setdefault(j, depth)

        if len(lane) > 1:
            lead_next = lane[1]
            clearance_time = bool(contact) and now - lease["gain"] <= 2

        def refuge_field(i):
            start = poses[i]
            incoming = {start: []}
            metrics = {start: (exposure(i, start), 0)}
            queue = deque([(start, 0)])
            limit = 56 if n > 28 else 80
            while queue:
                pose, depth = queue.popleft()
                if depth >= 10:
                    continue
                for nxt in view.neighbours(i, pose):
                    if nxt == pose:
                        continue
                    if nxt not in incoming:
                        if len(incoming) >= limit:
                            continue
                        body = cells(i, nxt)
                        if any(cell in leader_body for cell in body):
                            continue
                        occupants = {owners[cell] for cell in body if cell in owners}
                        occupants.discard(i)
                        metrics[nxt] = exposure(i, nxt), len(occupants)
                        incoming[nxt] = []
                        queue.append((nxt, depth + 1))
                    incoming[nxt].append(pose)

            safest = min(danger for danger, occupied in metrics.values())
            if safest >= metrics[start][0]:
                return {}

            costs = {}
            heap = []
            for pose, (danger, occupied) in metrics.items():
                if danger == safest:
                    cost = 5 * occupied + min(6, max(0, view.dist(i, pose) - distances[i]))
                    costs[pose] = cost
                    heappush(heap, (cost, pose))
            while heap:
                cost, pose = heappop(heap)
                if cost != costs[pose]:
                    continue
                danger, occupied = metrics[pose]
                through = cost + 4 + 3 * occupied + danger // 3
                for prev in incoming[pose]:
                    if prev not in costs or through < costs[prev]:
                        costs[prev] = through
                        heappush(heap, (through, prev))
            return costs

        obstructors = sorted(contact, key=lambda i: (contact[i], -areas[i], rank[i]))
        for i in obstructors[:4]:
            if step.exhausted():
                break
            if step.assigned(i) is None:
                field = refuge_field(i)
                if field:
                    refuge[i] = field

    ranked = {}
    visit_weight = 0.4 + min(2.8, 0.14 * stale + 0.45 * repeats)

    def moves(i):
        if i in ranked:
            return ranked[i]
        own = own_demand.get(i, {})
        field = refuge.get(i, {})
        guided = bool(pressure) and i != leader
        current_danger = exposure(i, poses[i]) if guided else 0

        def preference(option):
            pose = option["pose"]
            traffic = max(
                (demand.get(cell, 0) - own.get(cell, 0) for cell in cells(i, pose)),
                default=0,
            ) if demand else 0
            danger = exposure(i, pose) if guided else 0
            delta = max(-4, min(4, option["dist"] - distances[i]))
            value = (
                5 * delta + visit_weight * trails[i].count(pose)
                + 1.8 * min(traffic, 8) + 0.5 * option["blockers"]
                + 2 * danger
            )
            if option["wait"]:
                if at_goal[i] and danger == 0 and traffic == 0:
                    value -= 24
                elif not at_goal[i]:
                    value += 0.8

            if i == leader and lead_next is not None:
                if pose == lead_next:
                    return 0, value
                if clearance_time and option["wait"]:
                    return 1, value
                return 2, value
            if pose in field:
                return 0, field[pose] + 0.18 * value
            preferred = follow_routes and targets.get(i) == pose and danger <= current_danger
            return (1 if preferred else 2), value

        ranked[i] = sorted(options_for(i), key=preference)
        return ranked[i]

    def blocker_order(i):
        return len(options_for(i)), -areas[i], rank[i]

    def place(pending, root):
        allowance = min(240, 62 + 6 * n)

        def resolve(todo):
            nonlocal allowance
            while todo and step.assigned(todo[0]) is not None:
                todo = todo[1:]
            if not todo:
                return True
            if allowance <= 0 or step.exhausted():
                return False

            i = todo[0]
            rest = todo[1:]
            for option in moves(i):
                if i != root and option["wait"]:
                    continue
                if allowance <= 0 or step.exhausted():
                    return False
                allowance -= 1
                pose = option["pose"]
                ok, blockers = step.check(i, pose)
                if not ok:
                    continue
                mark = step.mark()
                step.assign(i, pose)
                pushed = tuple(sorted(blockers, key=blocker_order))
                if resolve(pushed + rest):
                    return True
                step.undo(mark)
            return False

        return resolve(pending)

    required = {j for i in fixed for j in step.blockers_of(i)}
    if required and not place(tuple(sorted(required, key=blocker_order)), None):
        return

    for i in order:
        if step.assigned(i) is not None:
            continue
        if not step.exhausted() and place((i,), i):
            continue
        wait_if_clear(i)
