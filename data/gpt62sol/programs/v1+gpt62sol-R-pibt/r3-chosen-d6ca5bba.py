import random


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    now = step.time
    poses = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())
    if memory.get("time") != now - 1:
        memory.clear()
    memory["time"] = now
    previous = memory.get("previous", poses)
    memory["previous"] = poses

    age = now - memory.get("origin", now)
    paths = {
        i: path
        for i, path in memory.get("paths", {}).items()
        if path[min(age, len(path) - 1)] == poses[i]
    }

    def replay():
        mark = step.mark()
        for root in order:
            pending = [root]
            while pending:
                i = pending.pop()
                if step.assigned(i) is not None:
                    continue
                if step.exhausted():
                    step.undo(mark)
                    return False
                path = paths[i]
                target = path[min(age + 1, len(path) - 1)]
                ok, blockers = step.check(i, target)
                if not ok:
                    step.undo(mark)
                    return False
                step.assign(i, target)
                pending.extend(blockers)
        memory["last_replay"] = now
        return True

    if not fixed and len(paths) == n and replay():
        return

    distances = [view.dist(i, pose) for i, pose in enumerate(poses)]
    total = sum(min(d, view.INF) for d in distances)
    settled = distances.count(0)
    if settled == n and not fixed:
        return

    if total < memory.get("best_total", total + 1):
        memory["best_total"] = total
        memory["gain_time"] = now
    if settled > memory.get("best_settled", -1):
        memory["best_settled"] = settled
        memory["gain_time"] = now
        memory["goal_gain"] = now
    stalled = now - max(memory["gain_time"], memory.get("last_replay", -1))

    recent = memory.setdefault("configurations", {})
    last_seen = recent.pop(poses, now - 32)
    recent[poses] = now
    if len(recent) > 24:
        del recent[next(iter(recent))]
    repeated = now - last_seen <= 12
    pressure = min(6, stalled // 4 + 2 * repeated)

    options = {}

    def choices(i):
        if i not in options:
            options[i] = step.options(i)
        return options[i]

    def delivery_geometry():
        if n < 96:
            return None
        agents = view.agents
        areas = [agents[i]["area"] for i in range(n)]
        large = [i for i in range(n) if areas[i] > 1]
        if len(large) < 24 or 10 * sum(areas) < 3 * view.width * view.height:
            return None
        if any(agents[i]["motion"] != "translate4" for i in range(n)):
            return None

        starts = [agents[i]["start"] for i in range(n)]
        goals = [agents[i]["goal"] for i in range(n)]
        drift = [
            sum(goals[i][axis] - starts[i][axis] for i in large)
            for axis in (0, 1)
        ]
        travel = sum(
            abs(goals[i][axis] - starts[i][axis])
            for i in large
            for axis in (0, 1)
        )
        axis = int(abs(drift[1]) > abs(drift[0]))
        if not travel or 5 * abs(drift[axis]) < 2 * travel:
            return None

        direction = 1 if drift[axis] > 0 else -1
        if 4 * sum(
            direction * (goals[i][axis] - starts[i][axis]) >= 3
            for i in large
        ) < 3 * len(large):
            return None

        start_depths = sorted(direction * starts[i][axis] for i in large)
        goal_depths = sorted(direction * goals[i][axis] for i in large)
        entrance = start_depths[3 * len(large) // 4] + 1
        if goal_depths[len(large) // 4] < entrance + 1:
            return None

        # This scan runs once, after the checks on density and flow.
        if not all(
            view.free(x, y)
            for y in range(view.height)
            for x in range(view.width)
        ):
            return None

        across = 1 - axis
        bounds = []
        for i, (x, y, heading) in enumerate(goals):
            if heading is not None and heading != starts[i][2]:
                return None
            cells = view.cells(i, (x, y, starts[i][2]))
            along = [direction * cell[axis] for cell in cells]
            lateral = [cell[across] for cell in cells]
            bounds.append((min(along), max(along), min(lateral), max(lateral)))

        deepest = sorted(range(n), key=lambda i: -bounds[i][0])
        dependencies = [set() for _ in range(n)]
        unlocks = [0] * n
        for position, i in enumerate(deepest):
            rear, _, low, high = bounds[i]
            for j in deepest[position + 1:]:
                _, front, other_low, other_high = bounds[j]
                if front < rear and low <= other_high and other_low <= high:
                    dependencies[j].add(i)
                    unlocks[i] += 1 + (areas[j] > 1)

        main = {i for i in range(n) if bounds[i][0] >= entrance - 1}
        limits = [
            min(
                direction * goals[i][axis],
                entrance - 1 - (bounds[i][1] - direction * goals[i][axis]),
            )
            for i in range(n)
        ]
        return areas, goals, axis, direction, deepest, dependencies, unlocks, main, limits

    def deliver(geometry):
        areas, goals, axis, direction, deepest, deps, unlocks, main, limits = geometry
        across = 1 - axis
        state = memory.setdefault("delivery", {})
        if now < state.get("retry", 0):
            return False
        if not state.get("active"):
            jammed = repeated or now - memory["goal_gain"] >= 10
            if now < 12 or not (jammed or (now >= 30 and settled * 3 < n)):
                return False
            state.clear()
            state.update(active=True, best=-1, gain=now, planned=now - 8)

        parked = set()
        main_complete = True
        for i in deepest:
            if i in main or main_complete:
                if distances[i] == 0 and deps[i].issubset(parked):
                    parked.add(i)
                elif i in main:
                    main_complete = False

        if len(parked) > state["best"]:
            state["best"] = len(parked)
            state["gain"] = now
        dry = now - state["gain"]
        if dry >= 86:
            state.clear()
            state["retry"] = now + 14
            return False

        ready = [
            i for i in order
            if 0 < distances[i] < view.INF
            and (main_complete or i in main)
            and deps[i].issubset(parked)
        ]
        ready_set = set(ready)
        old_leaders = state.get("leaders", ())
        protected = parked
        if dry >= 24 and (dry - 24) % 20 < 7 and parked and ready:
            anchors = [i for i in old_leaders if i in ready_set] or ready
            focus = anchors[((dry - 24) // 20) % len(anchors)]
            x, y, _ = poses[focus]
            gx, gy, _ = goals[focus]

            def thaw_distance(i):
                px, py, _ = poses[i]
                return min(abs(px - x) + abs(py - y), 3 + abs(px - gx) + abs(py - gy))

            nearby = sorted(parked, key=lambda i: (thaw_distance(i), i))
            count = min(9, 4 + (dry - 24) // 10)
            protected = parked.difference(
                i for i in nearby[:count] if thaw_distance(i) <= 10
            )

        origin = state.get("origin", now)
        offset = now - origin
        routes = {
            i: path
            for i, path in state.get("routes", {}).items()
            if i in ready_set and offset < len(path) - 1 and path[offset] == poses[i]
        }
        progress = state.setdefault("progress", {})
        cooldown = state.setdefault("cooldown", {})
        leaders = []
        for i in old_leaders:
            if i not in ready_set:
                progress.pop(i, None)
                continue
            best_distance, improved = progress[i]
            if distances[i] < best_distance:
                progress[i] = distances[i], now
            elif now - improved >= (21 if i in routes else 13):
                cooldown[i] = now + 8
                del progress[i]
                continue
            leaders.append(i)

        def bid(i):
            lane_error = abs(poses[i][across] - goals[i][across])
            return (
                3 * distances[i] + lane_error
                - min(30, 3 * unlocks[i]) - 7 * (areas[i] > 1)
            )

        ready.sort(key=bid)
        limit = min(12, max(6, n // 14))
        if dry >= 18 and (dry // 9) % 3 == 2:
            limit = max(4, limit // 2)
        leaders = leaders[:limit]
        leader_set = set(leaders)
        for i in ready:
            if len(leaders) >= limit:
                break
            if i not in leader_set and cooldown.get(i, 0) <= now:
                leaders.append(i)
                leader_set.add(i)
                progress[i] = distances[i], now
        if not leaders and ready:
            i = min(ready, key=lambda j: (cooldown.get(j, 0), bid(j)))
            leaders.append(i)
            leader_set.add(i)
            progress[i] = distances[i], now

        state["leaders"] = tuple(leaders)
        routes = {i: path for i, path in routes.items() if i in leader_set}
        changed = protected != state.get("protected")
        since_plan = now - state["planned"]
        interval = 2 if len(routes) * 2 < len(leaders) else 5
        if leaders and not step.exhausted() and (
            changed or since_plan >= interval
            or (since_plan >= 2 and leader_set != set(old_leaders))
        ):
            serial = state.get("serial", 0)
            state["serial"] = serial + 1
            state["planned"] = now
            table = view.toolbox.new_table()
            for i in deepest:
                if i in protected:
                    table.add_path(i, [poses[i]])

            candidate = {}
            hold_traffic = dry >= 8 and serial % 4 == 1
            if hold_traffic:
                for i in order:
                    if i not in protected and i not in leader_set:
                        table.hold(i, poses[i], 2)
            elif not changed and (dry < 12 or serial % 4 != 3):
                for i in leaders:
                    if i in routes:
                        suffix = routes[i][offset:]
                        table.add_path(i, suffix)
                        candidate[i] = suffix

            allowance = 19000 if dry < 18 else 27000
            for i in leaders:
                if allowance < 300 or step.exhausted():
                    break
                if i in candidate:
                    continue
                cap = min(allowance, 4400, max(950, 420 + 32 * distances[i] + 35 * dry))
                allowance -= cap
                path = table.path(i, poses[i], cap)
                if path is not None:
                    table.add_path(i, path)
                    candidate[i] = path

            routes, offset, origin = candidate, 0, now
            state["protected"] = protected

        state["routes"] = routes
        state["origin"] = origin

        targets, claims, clearance = {}, {}, {}
        for i, path in routes.items():
            target = path[offset + 1]
            targets[i] = target
            if target != poses[i]:
                for cell in view.cells(i, target):
                    claims[cell] = i
            for ahead, weight in enumerate((26, 17, 11, 7, 4, 2), 1):
                index = offset + ahead
                if index >= len(path):
                    break
                future = path[index]
                if future == poses[i] and index < len(path) - 1:
                    continue
                for cell in view.cells(i, future):
                    old = clearance.get(cell)
                    if old is None or weight > old[0]:
                        clearance[cell] = weight, i

        trails = state.setdefault("trails", [{} for _ in range(n)])
        for i, pose in enumerate(poses):
            trail = trails[i]
            if pose != previous[i] or not trail:
                count, stamp = trail.pop(pose, (0, now))
                trail[pose] = (min(4, count + 1) if now - stamp <= 16 else 1, now)
                if len(trail) > 12:
                    del trail[next(iter(trail))]

        ranks, pushes = {}, {}

        def delivery_rank(i):
            if i in ranks:
                return ranks[i]
            current = poses[i]
            current_depth = direction * current[axis]
            lateral = abs(current[across] - goals[i][across])
            old_overrun = max(0, current_depth - limits[i])
            active = i in leader_set
            d = min(distances[i], view.INF)
            opts = choices(i)
            ranked = []
            for k in step.rank(i, opts):
                option = opts[k]
                target = option["pose"]
                dx = target[0] - current[0]
                dy = target[1] - current[1]
                delta = min(option["dist"], view.INF) - d
                score = (11 if active else 2) * delta + 2 * min(option["blockers"], 4)

                if option["wait"]:
                    if active:
                        score += 13 + min(7, dry // 4)
                else:
                    new_depth = direction * target[axis]
                    new_lateral = abs(target[across] - goals[i][across])
                    if not active:
                        score += 6 + 8 * (i in parked)
                        depth_weight = 8 if i in ready_set else 13
                        score += depth_weight * (
                            max(0, new_depth - limits[i]) - old_overrun
                        )
                        if limits[i] - 4 <= current_depth <= limits[i]:
                            score += 2 * (new_lateral - lateral)
                    elif i not in routes and current_depth >= limits[i] - 2:
                        score += 4 * (new_lateral - lateral)
                        if lateral:
                            score += 3 * (new_depth - current_depth)

                    count, stamp = trails[i].get(target, (0, now - 30))
                    if now - stamp <= 12:
                        score += count * (2 + min(4, dry // 5))
                    if target == previous[i]:
                        score += 5 + min(6, dry // 4)
                    if active and dry >= 9:
                        move = 0 if dx > 0 else 1 if dy > 0 else 2 if dx < 0 else 3
                        if move == (5 * i + now // 5) % 4:
                            score -= min(10, dry // 2)

                conflict = False
                if claims or clearance:
                    peak = weight_sum = 0
                    for cell in view.cells(i, target):
                        conflict = conflict or claims.get(cell, i) != i
                        hazard = clearance.get(cell)
                        if hazard is not None and hazard[1] != i:
                            weight = hazard[0]
                            peak = max(peak, weight)
                            weight_sum += weight
                    score += 35 * conflict + peak + weight_sum // 3
                if target == targets.get(i):
                    score -= 72

                ranked.append((score, dx, dy, conflict, option))
            ranked.sort(key=lambda entry: entry[0])
            ranks[i] = ranked
            return ranked

        def push_rank(i, dx, dy):
            key = i, dx, dy
            if key not in pushes:
                moves = [entry for entry in delivery_rank(i) if not entry[4]["wait"]]
                moves.sort(key=lambda entry: entry[0] - 8 * (dx * entry[1] + dy * entry[2]))
                pushes[key] = moves
            return pushes[key]

        budget = 0

        def push(tasks, strict, depth=0):
            nonlocal budget
            while tasks and step.assigned(tasks[-1][0]) is not None:
                tasks = tasks[:-1]
            if not tasks:
                return True
            if depth >= 76 or budget <= 0 or step.exhausted():
                return False

            i, dx, dy, forced = tasks[-1]
            if i in protected:
                return False
            ranked = push_rank(i, dx, dy) if forced else delivery_rank(i)
            rest = tasks[:-1]
            for _, vx, vy, conflict, option in ranked:
                if budget <= 0 or step.exhausted():
                    break
                if strict and conflict:
                    continue
                budget -= 1
                target = option["pose"]
                ok, blockers = step.check(i, target)
                if not ok or not protected.isdisjoint(blockers):
                    continue
                mark = step.mark()
                step.assign(i, target)
                todo = rest
                if blockers:
                    pending = sorted(blockers, key=lambda j: (len(choices(j)), -areas[j], j))
                    todo += tuple((j, vx, vy, True) for j in reversed(pending))
                if push(todo, strict, depth + 1):
                    return True
                step.undo(mark)
            return False

        deferred = []
        for i in order:
            if step.exhausted():
                break
            if i in protected or step.assigned(i) is not None:
                continue
            budget = 100 + min(55, dry) if i in leader_set else 24 + 3 * areas[i]
            if not push(((i, 0, 0, False),), bool(claims)) and claims:
                deferred.append(i)

        for i in deferred:
            if step.exhausted():
                break
            if step.assigned(i) is None:
                budget = 65 if i in leader_set else 30
                push(((i, 0, 0, False),), False)
        return True

    if n >= 96 and not fixed:
        if "delivery_geometry" not in memory:
            memory["delivery_geometry"] = delivery_geometry()
        geometry = memory["delivery_geometry"]
        if geometry is not None and deliver(geometry):
            memory["paths"] = {}
            memory["packing"] = False
            return

    def lane_geometry(starts, goals, areas, axis, flow, dense):
        large = [i for i, area in enumerate(areas) if area > 1]
        early = n >= 80 and 4 * len(large) >= n
        if not dense or not flow or n < 48 or (not early and len(large) < 16):
            return None
        if any(agent["motion"] != "translate4" for agent in view.agents):
            return None

        across = 1 - axis
        start_depths = sorted(flow * p[axis] for p in starts)
        goal_depths = sorted(flow * p[axis] for p in goals)
        entrance = start_depths[3 * n // 4]
        if goal_depths[n // 4] < entrance - 2:
            return None

        bounds = []
        for i, (gx, gy, gh) in enumerate(goals):
            goal = (gx, gy, starts[i][2] if gh is None else gh)
            along_goal = flow * goal[axis]
            for depth in range(entrance, along_goal + 1):
                coordinate = flow * depth
                pose = (
                    (coordinate, gy, goal[2])
                    if axis == 0
                    else (gx, coordinate, goal[2])
                )
                if not view.fits(i, pose):
                    return None

            cells = view.cells(i, goal)
            along = [flow * cell[axis] for cell in cells]
            lateral = [cell[across] for cell in cells]
            bounds.append((min(along), max(along), min(lateral), max(lateral)))

        deepest = sorted(range(n), key=lambda i: -bounds[i][0])
        dependencies = [set() for _ in range(n)]
        unlocks = [0] * n
        for position, i in enumerate(deepest):
            rear, _, low, high = bounds[i]
            for j in deepest[position + 1:]:
                _, front, other_low, other_high = bounds[j]
                if front < rear and low <= other_high and other_low <= high:
                    dependencies[j].add(i)
                    unlocks[i] += 1

        lane_front = {}
        for i in large:
            rear, _, low, high = bounds[i]
            for lane in range(low, high + 1):
                lane_front[lane] = min(rear, lane_front.get(lane, rear))

        entries = []
        for i, (rear, front, low, high) in enumerate(bounds):
            along_goal = flow * goals[i][axis]
            seam = min(
                lane_front.get(lane, rear) for lane in range(low, high + 1)
            )
            entries.append(min(along_goal, seam - (front - along_goal) - 1))
        return early, deepest, dependencies, unlocks, entries

    if "geometry" not in memory:
        areas = [view.agents[i]["area"] for i in range(n)]
        goals = [view.agents[i]["goal"] for i in range(n)]
        starts = [view.agents[i]["start"] for i in range(n)]
        dx = [g[0] - p[0] for g, p in zip(goals, starts)]
        dy = [g[1] - p[1] for g, p in zip(goals, starts)]
        travel = sum(abs(x) + abs(y) for x, y in zip(dx, dy))
        drift = sum(dx), sum(dy)
        axis = int(abs(drift[1]) > abs(drift[0]))
        flow = 0
        if drift[axis] and 100 * abs(drift[axis]) >= 43 * travel:
            flow = 1 if drift[axis] > 0 else -1
        depths = [flow * goal[axis] for goal in goals]
        dense = 10 * sum(areas) >= 3 * view.width * view.height
        lanes = lane_geometry(starts, goals, areas, axis, flow, dense)
        memory["geometry"] = areas, goals, axis, flow, depths, dense, lanes

    areas, goals, axis, flow, depths, dense, lanes = memory["geometry"]
    across = 1 - axis

    was_packing = memory.get("packing", False)
    packing = False
    staging = False
    parked = set()
    leaders = set()
    dry = 0
    if lanes is not None and not fixed:
        early, deepest, dependencies, unlocks, entries = lanes
        early_trigger = early and now >= 18 and (
            stalled >= 9 or (now >= 30 and settled * 6 < n)
        )
        late_trigger = (
            now >= 56 and now - memory["goal_gain"] >= 20 and settled * 3 <= n
        )
        packing = was_packing or (
            now >= memory.get("retry_packing", 0) and (early_trigger or late_trigger)
        )
        if packing:
            for i in deepest:
                if distances[i] == 0 and dependencies[i].issubset(parked):
                    parked.add(i)
            if not was_packing or len(parked) > memory["parked_best"]:
                memory["parked_best"] = len(parked)
                memory["parked_gain"] = now
            dry = now - memory["parked_gain"]
            if dry >= 64:
                packing = False
                memory["retry_packing"] = now + 18
            else:
                staging = (
                    not early or dry >= 16 or
                    (was_packing and memory.get("staging", False))
                )

    if packing != was_packing:
        paths = {}
        age = 0
        memory.update(
            origin=now, last_plan=now - 100, leaders=(),
            leader_progress={}, leader_cooldown={}, route_parked=set(),
        )
    memory["packing"] = packing
    memory["staging"] = staging

    if packing:
        pressure = max(pressure, min(6, dry // 5))
        ready = [
            i for i in order
            if 0 < distances[i] < view.INF and dependencies[i].issubset(parked)
        ]
        ready_set = set(ready)
        old_leaders = memory["leaders"]
        progress = memory["leader_progress"]
        cooldown = memory["leader_cooldown"]
        selected = []
        expired = False
        for i in old_leaders:
            if i not in ready_set:
                progress.pop(i, None)
                continue
            best_distance, improved_at = progress[i]
            if distances[i] < best_distance:
                progress[i] = distances[i], now
            elif now - improved_at >= 12:
                cooldown[i] = now + 9
                del progress[i]
                expired = True
                continue
            selected.append(i)

        ready.sort(key=lambda i: distances[i] - min(12, unlocks[i]) - areas[i])
        selected_set = set(selected)
        limit = min(14, max(6, n // 12))
        for i in ready:
            if len(selected) >= limit:
                break
            if i not in selected_set and cooldown.get(i, 0) <= now:
                selected.append(i)
                selected_set.add(i)
                progress[i] = distances[i], now
        if not selected and ready:
            i = ready[0]
            selected.append(i)
            progress[i] = distances[i], now

        leaders = set(selected)
        memory["leaders"] = tuple(selected)
        paths = {i: path for i, path in paths.items() if i in leaders}
        parked_changed = parked != memory["route_parked"]
        interval = 3 if len(paths) * 2 < len(leaders) else 6
        since_plan = now - memory["last_plan"]
        if leaders and not step.exhausted() and (
            expired or parked_changed or since_plan >= interval
            or (since_plan >= 2 and leaders != set(old_leaders))
        ):
            memory["last_plan"] = now
            serial = memory.get("approach_serial", 0)
            memory["approach_serial"] = serial + 1
            table = view.toolbox.new_table()
            for i in deepest:
                if i in parked:
                    table.add_path(i, [poses[i]])

            candidate = {}
            refresh = expired or parked_changed or (dry >= 14 and serial % 3 == 0)
            if not refresh:
                for i in selected:
                    if i in paths and age < len(paths[i]) - 1:
                        suffix = paths[i][age:]
                        table.add_path(i, suffix)
                        candidate[i] = suffix
            elif serial % 3 == 0:
                for i in order:
                    if i not in parked and i not in leaders:
                        table.hold(i, poses[i], 2 if staging else 3)

            allowance = 18000
            for i in selected:
                if i in candidate:
                    continue
                if allowance < 256 or step.exhausted():
                    break
                cap = min(allowance, 3000, max(780, 26 * distances[i] + 320))
                allowance -= cap
                path = table.path(i, poses[i], cap)
                if path is not None:
                    table.add_path(i, path)
                    candidate[i] = path

            paths = candidate
            age = 0
            memory["origin"] = now
            memory["route_parked"] = parked

    def plan_quality(bundle, offset):
        coverage = risk = delay = moving = 0
        for i, path in bundle.items():
            if distances[i] == 0:
                continue
            coverage += 20 + areas[i]
            delay += max(0, len(path) - 1 - offset - distances[i])
            target = path[min(offset + 1, len(path) - 1)]
            if target != poses[i]:
                moving += 1
                for option in choices(i):
                    if option["pose"] == target:
                        risk += sum(j not in bundle for j in option["blocker_ids"])
                        break
        return len(bundle) == n, coverage + 2 * moving - 5 * risk, len(bundle), -delay

    interval = 3 if repeated or not paths else 6
    if (
        not packing and not fixed and not step.exhausted()
        and now - memory.get("last_plan", -100) >= interval
    ):
        memory["last_plan"] = now
        serial = memory.get("serial", 0)
        misses = memory.get("misses", ())
        attempts = 2 if n <= 60 and (serial == 0 or pressure >= 4) else 1
        best = plan_quality(paths, age)
        toolbox = view.toolbox
        base_cap = max(440, min(4200, 24000 // n))

        for _ in range(attempts):
            phase = serial % 8
            serial += 1
            failed_before = set(misses)
            if flow and phase in (0, 3, 6):
                priority = sorted(
                    order, key=lambda i: (
                        distances[i] == 0, -(depths[i] // 3), -areas[i], -distances[i]
                    )
                )
            elif phase in (1, 4) and failed_before:
                priority = sorted(
                    order, key=lambda i: (distances[i] == 0, i not in failed_before)
                )
            elif phase in (2, 6):
                priority = sorted(
                    order, key=lambda i: (distances[i] == 0, -areas[i], -distances[i])
                )
            elif phase == 7:
                rng = random.Random(1000003 * (now + 1) + 9176 * serial + n)
                priority = list(order)
                rng.shuffle(priority)
                priority.sort(key=lambda i: distances[i] == 0)
            else:
                priority = sorted(
                    order, key=lambda i: (distances[i] == 0, -distances[i], -areas[i])
                )

            table = toolbox.new_table()
            candidate = {}
            if phase in (1, 4, 5):
                for i, path in paths.items():
                    if age < len(path) - 1:
                        suffix = path[age:]
                        table.add_path(i, suffix)
                        candidate[i] = suffix

            allowance = 26000 + min(74000, 490 * n)
            misses = []

            def find(reservations, i):
                nonlocal allowance
                d = distances[i]
                if d >= view.INF or allowance < 192:
                    return None
                cap = min(6500, max(base_cap, 16 * d + 180))
                if phase == 7:
                    cap += cap // 2
                if d == 0:
                    cap = min(cap, 1000)
                cap = min(cap, allowance)
                allowance -= cap
                return reservations.path(i, poses[i], cap)

            if phase in (2, 6) and n > 2:
                wave = [i for i in priority if 0 < distances[i] < view.INF]
                wave = wave[:max(1, min(12, n // 8))]
                if wave:
                    members = set(wave)
                    scout = toolbox.new_table()
                    for j in order:
                        if j not in members:
                            scout.hold(j, poses[j], 3)
                    for i in wave:
                        path = find(scout, i)
                        if path is not None:
                            scout.add_path(i, path)
                            table.add_path(i, path)
                            candidate[i] = path

            for i in priority:
                if allowance < 192 or step.exhausted():
                    break
                if i in candidate or distances[i] >= view.INF:
                    continue
                path = find(table, i)
                if path is None:
                    misses.append(i)
                    continue
                table.add_path(i, path)
                candidate[i] = path

            score = plan_quality(candidate, 0)
            if score > best:
                paths, age, best = candidate, 0, score
                memory["origin"] = now
            if len(paths) == n:
                break

        memory["serial"] = serial
        memory["misses"] = misses

    memory["paths"] = paths
    if not fixed and len(paths) == n and replay():
        return

    targets, arrivals, approaching, clearance = {}, {}, {}, {}
    for i, path in paths.items():
        last = len(path) - 1
        first = path[min(age + 1, last)]
        second = path[min(age + 2, last)]
        targets[i] = first
        if first != poses[i] or second != first:
            for cell in view.cells(i, first):
                arrivals[cell] = i
            if second != first:
                for cell in view.cells(i, second):
                    approaching[cell] = i
        if packing:
            for offset, weight in enumerate((42, 25, 14, 8, 4), 1):
                if age + offset > last:
                    break
                target = path[age + offset]
                if target != poses[i]:
                    for cell in view.cells(i, target):
                        clearance[cell] = max(weight, clearance.get(cell, 0))

    visits = memory.setdefault("visits", [{} for _ in range(n)])
    yield_until = memory.setdefault("yield_until", [0] * n)
    for i, pose in enumerate(poses):
        trail = visits[i]
        if pose != previous[i] or not trail:
            count, stamp = trail.pop(pose, (0, now))
            trail[pose] = (min(4, count + 1) if now - stamp <= 18 else 1, now)
            if len(trail) > 18:
                del trail[next(iter(trail))]
            if pose != previous[i] and distances[i] > 0:
                gx, gy, gh = goals[i]
                old = previous[i]
                if old[0] == gx and old[1] == gy and (gh is None or old[2] == gh):
                    yield_until[i] = now + 2

    escape = []
    if pressure >= 3:
        rng = random.Random(1000003 * (now // 6 + 1) + 9176 * n + view.width)
        escape = [rng.randrange(4) for _ in range(n)]

    protected = (
        parked if staging and (dry < 30 or (dry - 30) % 16 >= 5) else set()
    )
    base_ranks, push_ranks = {}, {}

    def staging_cost(i, pose, queued):
        lateral = abs(pose[across] - goals[i][across])
        overrun = max(0, flow * pose[axis] - entries[i])
        if queued:
            return 5 * lateral + 13 * overrun
        return 4 * lateral + (9 * overrun if lateral else 0)

    def scored_options(i):
        if i in base_ranks:
            return base_ranks[i]
        result = []
        current = poses[i]
        d = distances[i]
        queued = packing and i not in leaders
        lane_bias = staging and i not in parked
        current_cost = staging_cost(i, current, queued) if lane_bias else 0
        opts = choices(i)

        for k in step.rank(i, opts):
            option = opts[k]
            target = option["pose"]
            next_dist = min(option["dist"], view.INF)
            dx = target[0] - current[0]
            dy = target[1] - current[1]
            delta = next_dist - min(d, view.INF)
            score = (2 if queued else 12) * delta
            score += (1 if dense else 3) * min(option["blockers"], 5)

            if option["wait"]:
                if not queued and d > 0 and now >= yield_until[i]:
                    score += 13 + pressure
            else:
                if queued:
                    score += 8 + 60 * (i in parked)
                if lane_bias:
                    score += staging_cost(i, target, queued) - current_cost
                count, stamp = visits[i].get(target, (0, now - 30))
                if next_dist > 0 and now - stamp <= 8 + 2 * pressure:
                    score += min(3, count) * (2 + pressure)
                    if now - stamp <= 3:
                        score += 4 + pressure
                if target == previous[i] and next_dist > 0:
                    score += 5 + pressure
                if now < yield_until[i] and next_dist == 0:
                    score += 25
                if not queued and flow and depths[i] > flow * current[axis]:
                    score -= (5 if dense else 3) * flow * (dx if axis == 0 else dy)
                if not queued and escape and d > 0:
                    direction = 0 if dx > 0 else 1 if dy > 0 else 2 if dx < 0 else 3
                    if direction == escape[i]:
                        score -= 2 * pressure

            if arrivals or approaching or (queued and clearance):
                conflict = future = False
                clearance_sum = clearance_peak = 0
                for cell in view.cells(i, target):
                    conflict = conflict or arrivals.get(cell, i) != i
                    future = future or approaching.get(cell, i) != i
                    if queued:
                        weight = clearance.get(cell, 0)
                        clearance_sum += weight
                        clearance_peak = max(clearance_peak, weight)
                score += 30 * conflict + 8 * future
                score += clearance_peak + clearance_sum // 5
            if target == targets.get(i):
                score -= 58

            result.append((score, dx, dy, option))

        result.sort(key=lambda entry: entry[0])
        base_ranks[i] = result
        return result

    def push_options(i, dx, dy):
        key = i, dx, dy
        if key not in push_ranks:
            weight = 10 if dense else 7
            moves = [entry for entry in scored_options(i) if not entry[3]["wait"]]
            moves.sort(
                key=lambda entry: entry[0] - weight * (dx * entry[1] + dy * entry[2])
            )
            push_ranks[key] = moves
        return push_ranks[key]

    budget = 0

    def resolve(tasks, depth=0):
        nonlocal budget
        while tasks and step.assigned(tasks[-1][0]) is not None:
            tasks = tasks[:-1]
        if not tasks:
            return True
        if depth >= 80 or budget <= 0 or step.exhausted():
            return False

        i, dx, dy, forced = tasks[-1]
        rest = tasks[:-1]
        if i in protected:
            return False

        ranked = push_options(i, dx, dy) if forced else scored_options(i)
        for _, vx, vy, option in ranked:
            if budget <= 0 or step.exhausted():
                break
            budget -= 1
            target = option["pose"]
            ok, blockers = step.check(i, target)
            if not ok or (protected and any(j in protected for j in blockers)):
                continue
            mark = step.mark()
            step.assign(i, target)
            todo = rest
            if blockers:
                pending = sorted(blockers, key=lambda j: (len(choices(j)), -areas[j]))
                todo += tuple((j, vx, vy, True) for j in reversed(pending))
            if resolve(todo, depth + 1):
                return True
            step.undo(mark)
        return False

    if fixed:
        tasks = []
        for i in fixed:
            target = step.assigned(i)
            dx = target[0] - poses[i][0]
            dy = target[1] - poses[i][1]
            tasks.extend((j, dx, dy, True) for j in step.blockers_of(i))
        budget = min(220, 80 + 8 * len(tasks))
        mark = step.mark()
        if not resolve(tuple(reversed(tasks))):
            step.undo(mark)
            return

    for i in order:
        if step.exhausted():
            break
        if i not in protected and step.assigned(i) is None:
            budget = 45 + 5 * pressure + 3 * areas[i]
            resolve(((i, 0, 0, False),))
