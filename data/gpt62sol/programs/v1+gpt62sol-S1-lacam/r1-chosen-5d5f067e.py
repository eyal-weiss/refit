from collections import OrderedDict, deque


memory = {
    "visits": OrderedDict(),
    "arrivals": OrderedDict(),
    "tails": OrderedDict(),
    "stages": OrderedDict(),
    "refuges": OrderedDict(),
    "plans": OrderedDict(),
    "calls": 0,
    "schedule_attempts": 0,
    "schedule_after": 0,
}


def generate(order, step, view) -> None:
    if step.exhausted():
        return

    n = step.n_agents
    depth = step.time
    current = tuple(step.pose(i) for i in range(n))
    key = depth, current
    inf = view.INF
    fixed = tuple(step.constrained())
    memory["calls"] += 1

    def remember(cache, cache_key, value, limit):
        cache[cache_key] = value
        cache.move_to_end(cache_key)
        if len(cache) > limit:
            cache.popitem(last=False)

    visit = memory["visits"].get(current, 0)
    remember(memory["visits"], current, visit + 1, 3072)
    recent = memory["arrivals"].get(key, ())

    if "goals" not in memory:
        memory["goals"] = tuple(view.agents[i]["goal"] for i in range(n))
        memory["areas"] = tuple(view.agents[i]["area"] for i in range(n))
    areas = memory["areas"]
    at_goal = tuple(
        x == gx and y == gy and (gh is None or h == gh)
        for (x, y, h), (gx, gy, gh) in zip(current, memory["goals"])
    )
    unfinished = [i for i in order if not at_goal[i]]

    option_cache = {}
    footprint_cache = {}
    lane_cache = {}
    protected = set()
    active = None
    staged = None
    push_left = min(260, 55 + 2 * n)
    searches_left = 6 if n > 24 else 9
    repairs_left = 2
    stages_left = 3

    def options_for(i):
        if i not in option_cache:
            options = step.options(i)
            moves = [option for option in options if not option["wait"]]
            distance = next(option["dist"] for option in options if option["wait"])
            option_cache[i] = options, moves, distance
        return option_cache[i]

    def footprint(i, pose):
        cache_key = i, pose
        if cache_key not in footprint_cache:
            footprint_cache[cache_key] = frozenset(view.cells(i, pose))
        return footprint_cache[cache_key]

    def backtrack_cost(i, pose):
        for age, configuration in enumerate(recent):
            if configuration[i] == pose:
                return len(recent) - age
        return 0

    def mobility(i):
        return len(options_for(i)[1]), -areas[i], i

    def blocker_cost(ids, pending=()):
        return sum(
            1 + 2 * at_goal[j] + (areas[j] > 1)
            for j in ids
            if j not in pending and step.assigned(j) is None
        )

    def lane_after(i, target, distance, length=2):
        cache_key = i, target, length
        if cache_key in lane_cache:
            return lane_cache[cache_key]

        before, pose = current[i], target
        lane = set()
        for _ in range(length):
            if not 0 < distance < inf:
                break
            dx, dy = pose[0] - before[0], pose[1] - before[1]
            straight = pose[0] + dx, pose[1] + dy, pose[2]
            if (
                abs(dx) + abs(dy) == 1
                and view.fits(i, straight)
                and view.dist(i, straight) == distance - 1
            ):
                ahead = straight
            else:
                ahead = next(
                    (p for p in view.neighbours(i, pose)
                     if p != pose and view.dist(i, p) == distance - 1),
                    None,
                )
            if ahead is None:
                break
            lane.update(footprint(i, ahead))
            before, pose = pose, ahead
            distance -= 1

        lane.difference_update(footprint(i, target))
        lane_cache[cache_key] = lane
        return lane

    def can_push(budget):
        return budget[0] > 0 and push_left > 0 and not step.exhausted()

    def commit(i, pose, pending, lane, budget):
        if not pending:
            step.assign(i, pose)
            return True
        if not can_push(budget):
            return False

        mark = step.mark()
        step.assign(i, pose)
        if resolve(pending, lane, budget):
            return True
        step.undo(mark)
        return False

    def resolve(pending, lane, budget, first_moves=None):
        nonlocal push_left
        if not pending:
            return True
        if not can_push(budget):
            return False

        i = min(pending, key=mobility) if len(pending) > 1 else next(iter(pending))
        remaining = pending - {i}
        _, moves, distance = options_for(i)

        def preference(option):
            pose = option["pose"]
            extra = blocker_cost(option["blocker_ids"], remaining)
            overlap = len(footprint(i, pose) & lane) if lane else 0
            back = backtrack_cost(i, pose)
            tie = (-pose[0], -pose[1], pose[2]) if visit & 1 else pose
            return (
                3 * (option["dist"] - distance) + 4 * extra + 3 * overlap + 2 * back,
                extra, back, tie,
            )

        choices = sorted(moves, key=preference) if first_moves is None else first_moves
        for option in choices:
            if not can_push(budget):
                break
            budget[0] -= 1
            push_left -= 1
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok and commit(i, pose, remaining.union(blockers), lane, budget):
                return True
        return False

    def push(i, option, budget, allow_blockers=True):
        if step.exhausted():
            return False
        pose = option["pose"]
        ok, blockers = step.check(i, pose)
        if not ok or (blockers and not allow_blockers):
            return False
        if not blockers:
            step.assign(i, pose)
            return True
        lane = protected | lane_after(i, pose, option["dist"])
        return commit(i, pose, set(blockers), lane, budget)

    def synchronized(bundle):
        if not bundle:
            return ()
        horizon = max(len(path) for _, path in bundle)
        times = [0]
        for t in range(1, horizon):
            if any(t < len(path) and path[t] != path[t - 1] for _, path in bundle):
                times.append(t)
        if len(times) == 1:
            return ()
        return tuple(
            (i, tuple(path[min(t, len(path) - 1)] for t in times))
            for i, path in bundle
        )

    def install(bundle, index=0, pending=(), hint=()):
        nonlocal active
        if not bundle or index + 1 >= len(bundle[0][1]):
            return False

        for i, path in bundle:
            assigned = step.assigned(i)
            if path[index] != current[i] or (
                assigned is not None and assigned != path[index + 1]
            ):
                return False

        future = set()
        if len(bundle) < n and index + 2 < len(bundle[0][1]):
            for i, path in bundle:
                a, b = path[index + 1], path[index + 2]
                if a != b:
                    future.update(footprint(i, b) - footprint(i, a))

        mark = step.mark()
        remaining = set(pending)
        for i, path in bundle:
            if step.assigned(i) is None:
                if step.exhausted():
                    break
                pose = path[index + 1]
                ok, blockers = step.check(i, pose)
                if not ok:
                    break
                step.assign(i, pose)
                remaining.update(blockers)
            remaining.discard(i)
        else:
            lane = future.union(hint)
            if resolve(remaining, lane, [min(90, 32 + 5 * len(remaining))]):
                active = bundle, index
                protected.update(future)
                return True

        step.undo(mark)
        return False

    def whole_schedule():
        if fixed or not unfinished or memory["schedule_attempts"] >= 14:
            return False
        if n > 16 and len(unfinished) > 9:
            return False
        if memory["calls"] < memory["schedule_after"]:
            return False

        group = tuple(range(n)) if n <= 16 else tuple(unfinished)
        distances = {i: options_for(i)[2] for i in group}
        if any(distance >= inf for distance in distances.values()):
            return False

        group_set = set(group)
        parked = tuple(i for i in range(n) if i not in group_set)
        by_size = tuple(sorted(
            group, key=lambda i: (at_goal[i], -areas[i], -distances[i], i)
        ))
        by_distance = tuple(sorted(
            group, key=lambda i: (at_goal[i], -distances[i], -areas[i], i)
        ))
        by_arrival = tuple(sorted(
            group, key=lambda i: (at_goal[i], distances[i], -areas[i], i)
        ))
        inherited = tuple(i for i in order if i in group_set)
        seeds = by_size, by_distance, inherited, by_arrival
        used = set()
        attempt = memory["schedule_attempts"]
        priority = seeds[attempt % len(seeds)]
        rounds = 4 if attempt == 0 and n <= 16 else 2
        memory["schedule_after"] = memory["calls"] + (32 if n <= 16 else 128)

        for _ in range(rounds):
            if step.exhausted() or memory["schedule_attempts"] >= 14:
                break
            if priority in used:
                priority = next((seed for seed in seeds if seed not in used), ())
                if not priority:
                    break
            used.add(priority)
            memory["schedule_attempts"] += 1

            table = view.toolbox.new_table()
            for j in parked:
                table.add_path(j, [current[j]])

            bundle = []
            failed = None
            for k, i in enumerate(priority):
                if step.exhausted():
                    return False
                cap = 750 + min(5200, 46 * distances[i] + 125 * len(group))
                path = table.path(i, current[i], cap=cap)
                if not path:
                    failed = i
                    break
                if k + 1 < len(priority):
                    table.add_path(i, path)
                bundle.append((i, tuple(path)))

            if failed is None:
                if install(synchronized(bundle)):
                    return True
            else:
                priority = (failed,) + tuple(i for i in priority if i != failed)

        return False

    def search(table, i, extra=0, slack=0):
        nonlocal searches_left
        distance = options_for(i)[2]
        if distance >= inf or searches_left <= 0 or step.exhausted():
            return None
        searches_left -= 1
        cap = 240 + min(1600, 13 * distance + extra)
        path = table.path(i, current[i], cap=cap)
        if path and len(path) - 1 <= distance + 17 + min(22, distance // 3) + slack:
            return path
        return None

    def goal_plan(group, parked=(), delay=0):
        plans = memory["plans"]
        cache_key = "goal", tuple((i, current[i]) for i in group), parked, delay
        if cache_key in plans:
            return plans[cache_key]
        if searches_left < len(group) or step.exhausted():
            return ()

        table = view.toolbox.new_table()
        for j, pose in parked:
            table.add_path(j, [pose])

        bundle = []
        for k, i in enumerate(group):
            path = search(table, i)
            if not path:
                if not step.exhausted():
                    remember(plans, cache_key, (), 1024)
                return ()
            if k == 0 and delay and len(path) > 1:
                path = [path[0]] * delay + list(path)
            if k + 1 < len(group):
                table.add_path(i, path)
            bundle.append((i, tuple(path[:20])))

        result = synchronized(bundle)
        remember(plans, cache_key, result, 1024)
        return result

    def refuge_routes(passer, yielder, target):
        routes = memory["refuges"]
        start = current[yielder]
        approach = current[passer]
        cache_key = passer, approach, yielder, start, target
        if cache_key in routes:
            return routes[cache_key]

        standing = footprint(passer, approach)
        entrance = footprint(passer, target)
        corridor = entrance | lane_after(passer, target, view.dist(passer, target), 18)
        dx, dy = target[0] - approach[0], target[1] - approach[1]
        distance = options_for(yielder)[2]
        previous = {start: None}
        queue = deque([(start, 0, start)])
        candidates = []

        for _ in range(140):
            if not queue:
                break
            if step.exhausted():
                return ()
            pose, length, departure = queue.popleft()
            if length:
                body = footprint(yielder, pose)
                if body.isdisjoint(entrance):
                    side = dx * (pose[1] - start[1]) - dy * (pose[0] - start[0])
                    overlap = len(body & corridor)
                    detour = max(0, view.dist(yielder, pose) - distance)
                    sector = departure, (side > 0) - (side < 0), length // 6
                    score = 2 * length + 8 * overlap + min(10, detour)
                    candidates.append((score, overlap, length, pose, sector))
            if length >= 25:
                continue
            for neighbour in view.neighbours(yielder, pose):
                if neighbour not in previous and footprint(yielder, neighbour).isdisjoint(standing):
                    previous[neighbour] = pose
                    first = departure if length else neighbour
                    queue.append((neighbour, length + 1, first))

        preferred, backups, sectors = [], [], set()
        for _, _, _, pose, sector in sorted(candidates):
            if sector in sectors:
                backups.append(pose)
            else:
                preferred.append(pose)
                sectors.add(sector)

        result = []
        for pose in preferred[:6] + backups[:2]:
            route = [pose]
            while pose != start:
                pose = previous[pose]
                route.append(pose)
            result.append(tuple(reversed(route)))

        result = tuple(result)
        remember(routes, cache_key, result, 512)
        return result

    def passing_plan(passer, yielder, target, route):
        plans = memory["plans"]
        start = current[passer]
        cache_key = "pass", passer, start, yielder, target, route
        if cache_key in plans:
            return plans[cache_key]
        if searches_left <= 0 or step.exhausted():
            return ()

        table = view.toolbox.new_table()
        table.add_path(yielder, list(route))
        path = search(table, passer, extra=45 * len(route), slack=len(route))
        if not path:
            if not step.exhausted():
                remember(plans, cache_key, (), 1024)
            return ()

        dx, dy = target[0] - start[0], target[1] - start[1]
        edge = max(x * dx + y * dy for x, y in footprint(yielder, route[0]))
        stop = min(len(path) - 1, max(14, len(route) + 7))
        for t in range(len(route) - 1, stop + 1):
            if all(x * dx + y * dy > edge for x, y in footprint(passer, path[t])):
                stop = t
                break

        result = synchronized(((passer, tuple(path[:stop + 1])), (yielder, route)))
        remember(plans, cache_key, result, 1024)
        return result

    def contact(i, jams):
        best = None
        for option, blockers in jams:
            for j in blockers:
                _, moves, distance = options_for(j)
                progress = [move for move in moves if move["dist"] < distance]
                opposing = [move for move in progress if i in move["blocker_ids"]]
                reverse = min((move["pose"] for move in opposing), default=None)
                forced = bool(opposing) and len(opposing) == len(progress)
                preference = (
                    not forced, reverse is None, len(blockers), not at_goal[j],
                    len(moves), backtrack_cost(i, option["pose"]), j, option["pose"],
                )
                if best is None or preference < best[0]:
                    best = preference, option, blockers, j, reverse, forced
        return best

    def repair(i, encounter, stalled):
        nonlocal repairs_left
        if encounter is None or active or repairs_left <= 0 or step.exhausted():
            return False
        repairs_left -= 1

        _, option, blockers, peer, reverse, forced = encounter
        target = option["pose"]
        lane = lane_after(i, target, option["dist"])
        parked = tuple((j, current[j]) for j in sorted(blockers) if at_goal[j])
        if parked and install(goal_plan((i,), parked=parked), hint=lane):
            return True

        roles = [(i, peer, target)]
        if reverse is not None:
            roles.append((peer, i, reverse))
        if visit & 1:
            roles.reverse()

        def try_refuges(round_index):
            for passer, yielder, entrance in roles:
                if searches_left <= 0 or step.exhausted():
                    break
                candidates = refuge_routes(passer, yielder, entrance)
                if round_index < len(candidates):
                    index = (round_index + visit // 2) % len(candidates)
                    bundle = passing_plan(passer, yielder, entrance, candidates[index])
                    if install(bundle, hint=lane):
                        return True
            return False

        refuge_first = forced or (stalled and reverse is not None)
        if refuge_first and (try_refuges(0) or try_refuges(1)):
            return True

        others = sorted((j for j in blockers if j != peer), key=mobility)[:1]
        primary = (i, peer) + tuple(others)
        secondary = (peer, i) + tuple(others)
        groups = (secondary, primary) if visit & 1 else (primary, secondary)
        for group in groups:
            if install(goal_plan(group), hint=lane):
                return True

        if try_refuges(2 if refuge_first else 0):
            return True
        return install(goal_plan((i, peer), delay=2 + int(stalled)), hint=lane)

    def stage(i, option, blockers, remaining_steps):
        nonlocal stages_left, staged
        if stages_left <= 0 or push_left <= 0 or step.exhausted():
            return False
        stages_left -= 1
        here, target = current[i], option["pose"]
        ok, waiting_blockers = step.check(i, here)
        if not ok or waiting_blockers:
            return False

        standing = footprint(i, here)
        entrance = footprint(i, target) - standing
        lane = entrance | lane_after(i, target, option["dist"]) | protected
        mark = step.mark()
        step.assign(i, here)
        moved = False

        for j in sorted(blockers, key=mobility):
            if push_left <= 0 or step.exhausted():
                break
            if step.assigned(j) is not None:
                continue

            x, y, _ = current[j]
            old_overlap = len(footprint(j, current[j]) & entrance)
            choices = []
            for move in options_for(j)[1]:
                pose = move["pose"]
                body = footprint(j, pose)
                if body & standing:
                    continue
                overlap = len(body & entrance)
                back = backtrack_cost(j, pose)
                clearance = 0
                if overlap:
                    clearance = 5
                    dx, dy = pose[0] - x, pose[1] - y
                    for k in range(1, 5):
                        ahead = pose[0] + k * dx, pose[1] + k * dy, pose[2]
                        if not view.fits(j, ahead):
                            break
                        future = footprint(j, ahead)
                        if future & standing:
                            break
                        if future.isdisjoint(entrance):
                            clearance = k
                            break
                    if overlap >= old_overlap and (clearance == 5 or back):
                        continue

                extra = blocker_cost(move["blocker_ids"])
                score = 5 * clearance + 4 * extra + len(body & lane) + 2 * back
                choices.append(((score, overlap, move["dist"], pose), move))

            if choices:
                choices.sort(key=lambda entry: entry[0])
                if resolve({j}, lane, [20], [move for _, move in choices]):
                    moved = True

        if moved:
            protected.update(entrance)
            if staged is None and remaining_steps > 0:
                staged = i, target, remaining_steps
            return True

        step.undo(mark)
        return False

    def enters_protected(i, pose):
        return bool(
            protected
            and (footprint(i, pose) & protected) - footprint(i, current[i])
        )

    pending, fixed_lane = set(), set()
    moving = False
    for i in fixed:
        target = step.assigned(i)
        moving = moving or target != current[i]
        blockers = step.blockers_of(i)
        if blockers:
            pending.update(blockers)
            fixed_lane.update(lane_after(i, target, view.dist(i, target)))

    tail = memory["tails"].get(key)
    if tail and install(tail[0], tail[1], pending, fixed_lane):
        pending.clear()
        moving = True
    if pending:
        if not resolve(pending, fixed_lane, [min(130, 48 + 7 * len(pending))]):
            return
        moving = True

    if active is None and whole_schedule():
        moving = True

    old_stage = memory["stages"].get(key)
    if old_stage and active is None and not step.exhausted():
        i, target, remaining_steps = old_stage
        if step.assigned(i) is None:
            option = next((move for move in options_for(i)[1] if move["pose"] == target), None)
            if option is not None:
                if push(i, option, [36]):
                    moving = True
                elif not step.exhausted():
                    ok, blockers = step.check(i, target)
                    if ok and blockers and stage(i, option, blockers, remaining_steps - 1):
                        moving = True

    deferred = []
    rank = 0
    for i in unfinished:
        if step.exhausted():
            break
        if step.assigned(i) is not None:
            continue

        rank += 1
        stalled = visit >= 2 or (len(recent) >= 2 and recent[1][i] == current[i])
        options, moves, distance = options_for(i)
        ranked = [options[k] for k in step.rank(i, options)]
        progress = [option for option in ranked if option["dist"] < distance]
        if visit & 1:
            progress.reverse()
        if recent and len(progress) > 1:
            progress.sort(key=lambda option: backtrack_cost(i, option["pose"]))

        jams, pushable = [], []
        for option in progress:
            if step.exhausted():
                break
            pose = option["pose"]
            if enters_protected(i, pose):
                continue
            ok, blockers = step.check(i, pose)
            if ok and not blockers:
                step.assign(i, pose)
                moving = True
                break
            if ok:
                pushable.append((option, blockers))
            else:
                blockers = tuple(j for j in option["blocker_ids"] if step.assigned(j) is None)
            if blockers:
                jams.append((option, blockers))

        if step.assigned(i) is not None:
            continue

        encounter = None
        if jams and rank <= 7 and repairs_left > 0 and not active and not step.exhausted():
            encounter = contact(i, jams)
        early = False
        if encounter is not None:
            _, _, _, peer, _, forced = encounter
            early = stalled or (forced and min(len(moves), mobility(peer)[0]) <= 2)
        if early and repair(i, encounter, stalled):
            moving = True
            continue

        pushable.sort(key=lambda entry: (
            blocker_cost(entry[1]), backtrack_cost(i, entry[0]["pose"])
        ))
        budget = [38 if rank <= 5 else 16]
        for option, _ in pushable:
            if not can_push(budget):
                break
            if push(i, option, budget):
                break
        if step.assigned(i) is not None:
            moving = True
            continue

        if not early and repair(i, encounter, stalled):
            moving = True
            continue

        for option, blockers in pushable[:2 if rank <= 5 else 1]:
            if rank <= 5 or len(blockers) == 1:
                if stage(i, option, blockers, 4):
                    break
        if step.assigned(i) is not None:
            moving = True
            continue

        if progress:
            alternatives = [
                option for option in ranked
                if not option["wait"] and distance <= option["dist"] < inf
            ]
            if alternatives:
                deferred.append((i, progress[0]["pose"], alternatives, stalled))

    detours = 0
    for i, target, alternatives, stalled in deferred:
        if step.exhausted() or detours >= (2 if n > 24 and visit >= 2 else 1):
            break
        if step.assigned(i) is not None or (moving and not stalled):
            continue

        x, y, _ = current[i]
        dx, dy = target[0] - x, target[1] - y

        def detour_key(option):
            pose = option["pose"]
            parallel = abs((pose[0] - x) * dx + (pose[1] - y) * dy)
            return backtrack_cost(i, pose), blocker_cost(option["blocker_ids"]), option["dist"], parallel

        budget = [14]
        for option in sorted(alternatives, key=detour_key):
            if step.exhausted():
                break
            if not enters_protected(i, option["pose"]) and push(
                i, option, budget, allow_blockers=not moving
            ):
                detours += 1
                moving = True
                break

    if moving:
        successor = tuple(step.assigned(i) or current[i] for i in range(n))
        if successor != current:
            next_key = depth + 1, successor
            remember(memory["arrivals"], next_key, (current,) + recent[:2], 1536)
            if active:
                bundle, index = active
                if index + 2 < len(bundle[0][1]):
                    remember(memory["tails"], next_key, (bundle, index + 1), 1024)
            if staged:
                remember(memory["stages"], next_key, staged, 768)
