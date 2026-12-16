from collections import OrderedDict


pair_routes = OrderedDict()
detour_routes = OrderedDict()
pair_next = OrderedDict()
detour_next = OrderedDict()
jam_visits = OrderedDict()


def generate(order, step, view) -> None:
    options_by_agent = {}
    pushes_by_agent = {}
    distances = {}
    planning_left = 960
    push_checks_left = 128 + 4 * len(order)
    retry = []

    def remember(cache, key, value, limit):
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > limit:
            cache.popitem(last=False)

    def ranked(i):
        if i not in options_by_agent:
            options = step.options(i)
            options_by_agent[i] = tuple(options[k] for k in step.rank(i, options))
        return options_by_agent[i]

    def distance(i):
        if i not in distances:
            distances[i] = view.dist(i, step.pose(i))
        return distances[i]

    def push_options(i):
        if i not in pushes_by_agent:
            here = distance(i)

            def cost(option):
                change = option["dist"] - here
                direction_cost = 0 if change < 0 else 1 if change == 0 else 2
                return (
                    option["dist"] >= view.INF,
                    direction_cost + 2 * min(option["blockers"], 3),
                    direction_cost,
                )

            moves = (option for option in ranked(i) if not option["wait"])
            pushes_by_agent[i] = tuple(sorted(moves, key=cost))
        return pushes_by_agent[i]

    def resolve(pending, limit):
        checks_left = limit

        def urgency(i):
            moves = push_options(i)
            fewest_blockers = min((o["blockers"] for o in moves), default=0)
            return len(moves), -fewest_blockers, -view.agents[i]["area"], i

        def push(todo):
            nonlocal checks_left, push_checks_left

            todo = tuple(j for j in dict.fromkeys(todo) if step.assigned(j) is None)
            if not todo:
                return True
            if checks_left <= 0 or push_checks_left <= 0 or step.exhausted():
                return False
            if len(todo) > 1:
                todo = tuple(sorted(todo, key=urgency))

            i, rest = todo[0], todo[1:]
            for option in push_options(i):
                if checks_left <= 0 or push_checks_left <= 0 or step.exhausted():
                    break
                checks_left -= 1
                push_checks_left -= 1
                pose = option["pose"]
                ok, blockers = step.check(i, pose)
                if not ok:
                    continue

                mark = step.mark()
                step.assign(i, pose)
                if push(rest + tuple(blockers)):
                    return True
                step.undo(mark)
            return False

        return push(tuple(pending))

    def place(i, pose):
        ok, blockers = step.check(i, pose)
        if not ok:
            return False
        if not blockers:
            step.assign(i, pose)
            return True
        if step.exhausted() or push_checks_left <= 0:
            return False

        blockers = tuple(blockers)
        mark = step.mark()
        step.assign(i, pose)
        if resolve(blockers, min(68, 27 + 10 * len(blockers))):
            return True
        step.undo(mark)
        return False

    def pair_route(a, b, delay):
        nonlocal planning_left

        pa, pb = step.pose(a), step.pose(b)
        key = a, pa, b, pb, delay
        if key in pair_routes:
            pair_routes.move_to_end(key)
            return pair_routes[key]

        longest = max(distance(a), distance(b))
        if longest >= view.INF:
            return ()
        cap = min(350, max(88, 5 * (longest + 1)))
        if planning_left < 2 * cap or step.exhausted():
            return ()

        tb = view.toolbox
        table = tb.new_table()
        table.hold(b, pb, delay)
        planning_left -= cap
        first = table.path(a, pa, cap=cap)
        frames = []

        if first:
            table = tb.new_table()
            table.add_path(a, first)
            planning_left -= cap
            second = table.path(b, pb, cap=cap)
            if second:
                frames.append((pa, pb))
                for t in range(1, max(len(first), len(second))):
                    frame = first[min(t, len(first) - 1)], second[min(t, len(second) - 1)]
                    if frame != frames[-1]:
                        frames.append(frame)
                        if len(frames) == 9:
                            break

        result = tuple(frames) if len(frames) > 1 else ()
        remember(pair_routes, key, result, 384)
        return result

    def apply_pair(a, b, frames, t):
        if frames[t] != (step.pose(a), step.pose(b)):
            return False

        mark = step.mark()
        pending = []
        for i, pose in zip((a, b), frames[t + 1]):
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned != pose:
                    step.undo(mark)
                    return False
                continue

            ok, blockers = step.check(i, pose)
            if not ok:
                step.undo(mark)
                return False
            step.assign(i, pose)
            pending.extend(blockers)

        if pending and not resolve(pending, min(76, 33 + 10 * len(pending))):
            step.undo(mark)
            return False

        if t + 2 < len(frames):
            continuation = a, b, frames, t + 1
            for i, pose in zip((a, b), frames[t + 1]):
                remember(pair_next, (i, pose), continuation, 512)
        return True

    def coordinate(i, j, visits):
        if step.exhausted():
            return False
        phase = (visits - 1) % 3
        if phase == 1 and distance(j) > 0:
            a, b, delay = j, i, 2
        else:
            a, b, delay = i, j, 2 if phase == 0 else 4
        frames = pair_route(a, b, delay)
        return bool(frames) and apply_pair(a, b, frames, 0)

    def apply_detour(i, path, t):
        if path[t] != step.pose(i):
            return False
        pose = path[t + 1]
        ok, blockers = step.check(i, pose)
        if not ok or blockers:
            return False
        step.assign(i, pose)
        if t + 2 < len(path):
            remember(detour_next, (i, pose), (path, t + 1), 384)
        return True

    def detour(i, obstacles):
        nonlocal planning_left

        here = step.pose(i)
        stationary = tuple(sorted((j, step.pose(j)) for j in obstacles[:3]))
        key = i, here, stationary
        if key in detour_routes:
            detour_routes.move_to_end(key)
            path = detour_routes[key]
            return bool(path) and apply_detour(i, path, 0)

        d = distance(i)
        if d >= view.INF or step.exhausted():
            return False
        cap = min(400, max(104, 5 * (d + 1)))
        if planning_left < cap:
            return False

        table = view.toolbox.new_table()
        for j, pose in stationary:
            table.add_path(j, [pose])
        planning_left -= cap
        found = table.path(i, here, cap=cap)
        path = tuple(found[:8]) if found and len(found) > 1 else ()
        remember(detour_routes, key, path, 384)
        return bool(path) and apply_detour(i, path, 0)

    def choose(i):
        here = step.pose(i)
        key = i, here
        continuation = pair_next.get(key)
        if continuation is not None and apply_pair(*continuation):
            return

        d = distance(i)
        if d == 0:
            return

        continuation = detour_next.get(key)
        if continuation is not None and apply_detour(i, *continuation):
            return

        downhill = []
        blocked = []
        for option in ranked(i):
            if option["dist"] >= d or option["wait"]:
                continue
            downhill.append(option)
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if not ok:
                continue
            if not blockers:
                step.assign(i, pose)
                return
            blocked.append((pose, tuple(blockers)))

        pressure = {}
        for option in downhill:
            for j in option["blocker_ids"]:
                assigned = step.assigned(j)
                if assigned is None or assigned == step.pose(j):
                    pressure[j] = pressure.get(j, 0) + 1

        obstacles = sorted(
            pressure, key=lambda j: (-pressure[j], -view.agents[j]["area"], j)
        )
        visits = 0
        head_on = None
        partner = None
        if obstacles and not step.exhausted():
            jam = i, here, tuple((j, step.pose(j)) for j in obstacles[:3])
            visits = jam_visits.get(jam, 0) + 1
            remember(jam_visits, jam, visits, 4096)

            rivals = [j for j in obstacles if step.assigned(j) is None]
            if rivals:
                partner = rivals[0]
            for j in rivals[:2]:
                other_dist = distance(j)
                if other_dist == 0:
                    continue
                advances = [o for o in ranked(j) if o["dist"] < other_dist]
                if advances and all(i in o["blocker_ids"] for o in advances):
                    head_on = j
                    break

        if head_on is not None and coordinate(i, head_on, visits):
            return

        tried_detour = visits >= 3 and (len(obstacles) > 1 or head_on is not None)
        if tried_detour and detour(i, obstacles):
            return

        for pose, _ in blocked:
            if step.exhausted() or push_checks_left <= 0:
                break
            if place(i, pose):
                return

        if visits >= 2 and not tried_detour and detour(i, obstacles):
            return
        if head_on is None and partner is not None:
            if (visits >= 2 or distance(partner) == 0) and coordinate(i, partner, visits):
                return

        if visits % 4 == 3:
            for option in ranked(i):
                if option["wait"] or not d <= option["dist"] <= d + 1:
                    continue
                pose = option["pose"]
                ok, blockers = step.check(i, pose)
                if not ok or blockers:
                    continue
                if any(
                    q != here and view.dist(i, q) < option["dist"]
                    for q in view.neighbours(i, pose)
                ):
                    step.assign(i, pose)
                    return

        for option in ranked(i):
            if option["wait"]:
                break
            if option["dist"] >= d and place(i, option["pose"]):
                return

        if blocked:
            retry.append((i, blocked))

    forced = set()
    for i in step.constrained():
        forced.update(step.blockers_of(i))
    if forced and not resolve(forced, min(160, 70 + 15 * len(forced))):
        return

    for i in order:
        if step.assigned(i) is None:
            choose(i)

    for i, blocked in retry:
        if step.assigned(i) is not None:
            continue
        for pose, blockers in blocked:
            if not all(step.assigned(j) is not None for j in blockers):
                continue
            ok, remaining = step.check(i, pose)
            if ok and not remaining:
                step.assign(i, pose)
                break
