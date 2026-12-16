from collections import deque


memory = {}


def generate(order, step, view) -> None:
    order = tuple(order)
    if not order:
        return

    n = step.n_agents
    time = step.time
    states = [step.state(i) for i in range(n)]
    poses = [state["pose"] for state in states]
    distances = [state["dist"] for state in states]
    areas = [agent["area"] for agent in view.agents]
    priority = {i: k for k, i in enumerate(order)}
    fixed = tuple(step.constrained())
    tb = view.toolbox

    if memory.get("time") != time - 1:
        memory.clear()
        memory.update(
            best=distances[:],
            age=[0] * n,
            recent=[deque(maxlen=16) for i in range(n)],
            direct_due=[time] * n,
            misses=[0] * n,
            repair_due=[time] * n,
            attempts=[0] * n,
            next_seed=time,
            next_direct=time,
            next_repair=time + 2,
            seed_attempt=0,
            sequence=None,
            plan=None,
        )
    elif memory.get("expected") != poses:
        memory["plan"] = None

    memory["time"] = time
    age = memory["age"]
    best = memory["best"]
    recent = memory["recent"]
    for i, distance in enumerate(distances):
        if distance == 0 or best[i] == 0 or distance < best[i]:
            best[i] = distance
            age[i] = 0
        else:
            age[i] += 1
        recent[i].append(poses[i])

    options_cache = {}
    parking_cache = {}
    rank_cache = {}

    def options(i):
        if i not in options_cache:
            options_cache[i] = step.options(i)
        return options_cache[i]

    def at(track, t):
        return track[min(t, len(track) - 1)]

    def reserve(routes, omitted):
        table = tb.new_table()
        for j, route in routes.items():
            if j not in omitted:
                table.add_path(j, route)
        return table

    def pack(routes, complete=False):
        tracks = routes if complete else {
            i: route for i, route in routes.items()
            if any(pose != route[0] for pose in route[1:])
        }
        horizon = max((len(route) - 1 for route in tracks.values()), default=0)
        if not horizon:
            return None
        table = None if complete else reserve(tracks, ())
        return time, horizon, tracks, table, {}

    def remaining(plan):
        routes = {i: [poses[i]] for i in order}
        if plan is not None:
            offset = time - plan[0]
            for i, track in plan[2].items():
                suffix = track[offset:]
                if any(pose != poses[i] for pose in suffix[1:]):
                    routes[i] = suffix
        return routes

    def seed(attempt):
        sequence = memory["sequence"]
        if sequence is None or attempt % 6 == 0:
            variant = (attempt // 6) % 4
            sequence = sorted(
                order,
                key=lambda i: (
                    distances[i] == 0,
                    -areas[i] if variant != 2 else 0,
                    -distances[i] if variant != 3 else -min(age[i], 60),
                    priority[i],
                ),
            )

        hold = (5, 8, 3, 10, 6, 2)[attempt % 6]
        routes = {}
        for index, i in enumerate(sequence):
            if step.exhausted():
                return None, None
            table = reserve(routes, ())
            for j in sequence[index + 1:]:
                table.hold(j, poses[j], hold)
            cap = min(4800, 950 + 40 * distances[i])
            route = table.path(i, poses[i], cap)
            if route is not None:
                routes[i] = route
                continue

            insertion = 0
            if index and attempt % 3 != 2:
                solo = tb.new_table().path(i, poses[i], min(cap, 1400))
                if solo is not None:
                    corridor = {
                        cell for pose in solo for cell in view.cells(i, pose)
                    }
                    insertion = next(
                        (k for k, j in enumerate(sequence[:index])
                         if any(cell in corridor for cell in view.cells(j, routes[j][-1]))),
                        0,
                    )

            if index:
                memory["sequence"] = (
                    sequence[:insertion] + [i] + sequence[insertion:index]
                    + sequence[index + 1:]
                )
            else:
                memory["sequence"] = sequence[1:] + sequence[:1]
                return None, None

            cut = min(14, max(len(route) - 1 for route in routes.values()))
            for j in sequence[index:]:
                for t in range(cut):
                    if not table.step_ok(j, poses[j], poses[j], t):
                        cut = t
                        break
                if cut == 0:
                    break
            prefix = {j: route[:cut + 1] for j, route in routes.items()}
            gain = sum(distances[j] - view.dist(j, route[-1])
                       for j, route in prefix.items())
            return None, (gain, pack(prefix)) if gain > 0 else None

        memory["sequence"] = sequence
        delayed = max(order, key=lambda i: len(routes[i]) - 1 - distances[i])
        if len(routes[delayed]) - 1 >= distances[delayed] + 3 and not step.exhausted():
            shorter = reserve(routes, {delayed}).path(delayed, poses[delayed], 1700)
            if shorter is not None and len(shorter) < len(routes[delayed]):
                routes[delayed] = shorter
        return pack(routes, True), None

    def parking_candidates(i):
        if i in parking_cache:
            return parking_cache[i]

        start = poses[i]
        start_path = (start,)
        candidates = [start_path]
        queue = deque([start_path])
        seen = {start}
        limit = 105 if areas[i] > 1 else 83
        while queue and len(candidates) < limit:
            route = queue.popleft()
            if len(route) >= 12:
                continue
            for pose in view.neighbours(i, route[-1]):
                if pose in seen:
                    continue
                seen.add(pose)
                extended = route + (pose,)
                candidates.append(extended)
                queue.append(extended)
                if len(candidates) >= limit:
                    break

        parking_cache[i] = [
            (route, max(-7, min(22, view.dist(i, route[-1]) - distances[i])),
             view.cells(i, route[-1]), recent[i].count(route[-1]))
            for route in candidates
        ]
        return parking_cache[i]

    def park(i, table, horizon, pending):
        start = poses[i]
        occupied = {cell for j in pending for cell in view.cells(j, poses[j])}
        candidates = sorted(
            (3 * delta + 2 * (len(route) - 1) + visits
             + 7 * sum(cell in occupied for cell in cells), index, route)
            for index, (route, delta, cells, visits) in enumerate(parking_candidates(i))
            if len(route) - 1 <= horizon
        )
        if not pending and all(table.step_ok(i, start, start, t)
                               for t in range(horizon)):
            return [start]

        def schedule(route, delay, safe_from):
            track = [start]
            for t in range(delay):
                if not table.step_ok(i, start, start, t):
                    return None
                track.append(start)
            for k, pose in enumerate(route[1:], 1):
                here = track[-1]
                t = len(track) - 1
                earliest = safe_from if k == len(route) - 1 else 0
                while t < horizon:
                    if t + 1 >= earliest and table.step_ok(i, here, pose, t):
                        track.append(pose)
                        break
                    if not table.step_ok(i, here, here, t):
                        return None
                    track.append(here)
                    t += 1
                else:
                    return None
            return track

        chosen = None
        best_score = None
        for index, (score, _, route) in enumerate(candidates):
            if (best_score is not None and score >= best_score) or step.exhausted():
                break
            arrival = len(route) - 1
            end = route[-1]
            safe_from = next(
                (t + 1 for t in range(horizon - 1, arrival - 1, -1)
                 if not table.step_ok(i, end, end, t)),
                arrival,
            )
            if not arrival:
                if safe_from == 0:
                    chosen, best_score = [start], score
                continue
            delays = (0, 1, 3) if index < 24 else (0,)
            for delay in delays:
                if arrival + delay > horizon:
                    break
                if best_score is not None and score + 2 * delay >= best_score:
                    break
                track = schedule(route, delay, safe_from)
                if track is not None:
                    cost = score + 2 * (len(track) - len(route))
                    if best_score is None or cost < best_score:
                        chosen, best_score = track, cost
                    if len(track) == len(route):
                        break
        return chosen

    def conflict_times(i, track, routes, others, horizon):
        table = tb.new_table()
        table.add_path(i, track)
        moving = [at(track, t) != at(track, t + 1) for t in range(horizon)]
        hits = {}
        for j in others:
            rival = routes[j]
            for t in range(horizon):
                before, after = at(rival, t), at(rival, t + 1)
                if (moving[t] or before != after) and not table.step_ok(j, before, after, t):
                    hits[j] = t
                    break
        return hits

    def repair(leader, attempt, base):
        others = [j for j in order if j != leader]
        active = {j: base[j] for j in others if len(base[j]) > 1}
        base_horizon = max(len(route) - 1 for route in base.values())
        cap = min(3400, 900 + 35 * distances[leader])
        capacity = min(len(others), 16 if n <= 24 else 13)
        fallback = None
        fallback_gain = 1
        goal_searches = 0

        for variant in range(2):
            if step.exhausted():
                break
            if variant == 0 and (active or attempt % 3 != 0):
                table = reserve(active, ())
                for j in others:
                    if j not in active:
                        table.hold(j, poses[j], 2 + attempt % 4)
            else:
                table = tb.new_table()

            route = table.path(leader, poses[leader], cap)
            if route is None or len(route) < 2:
                continue
            lead = 0
            while lead + 1 < len(route) and route[lead + 1] == route[0]:
                lead += 1
            delay = (2, 4, 1, 5, 3, 6)[attempt % 6] + 2 * variant
            delay = max(delay, min(8, lead))
            span = (11 if n <= 24 else 9) + attempt % 4 - 3 * variant
            guide = [poses[leader]] * delay + route[lead:lead + span + 1]
            gain = distances[leader] - view.dist(leader, guide[-1])
            if gain <= 0:
                continue

            horizon = max(base_horizon, len(guide) - 1)
            hits = conflict_times(leader, guide, base, others, horizon)
            if not hits:
                updated = base.copy()
                updated[leader] = guide
                return updated

            prefix = guide[:min(hits.values()) + 1]
            prefix_gain = distances[leader] - view.dist(leader, prefix[-1])
            if prefix_gain > fallback_gain:
                table = reserve(base, {leader})
                if all(table.step_ok(leader, prefix[-1], prefix[-1], t)
                       for t in range(len(prefix) - 1, base_horizon)):
                    fallback = base.copy()
                    fallback[leader] = prefix
                    fallback_gain = prefix_gain

            if len(hits) > capacity:
                continue
            movers = sorted(hits, key=lambda j: (hits[j], -areas[j], priority[j]))
            promoted = set()
            for retry in range(6 if n <= 24 else 5):
                if step.exhausted():
                    return fallback
                updated = base.copy()
                updated[leader] = guide
                selected = set(movers)
                unplanned = selected.copy()
                placed = [leader]
                failed = None

                for index, i in enumerate(movers):
                    if step.exhausted():
                        return fallback
                    pending = movers[index + 1:]
                    table = reserve(updated, unplanned)
                    for j in pending:
                        table.hold(j, poses[j], 1)

                    track = None
                    if distances[i] < view.INF and goal_searches < (10 if n <= 24 else 7):
                        goal_searches += 1
                        bound = min(1750, 450 + 25 * distances[i])
                        track = table.path(i, poses[i], bound)
                    if track is None:
                        track = park(i, table, horizon, pending)
                    if track is None:
                        failed = i
                        break
                    updated[i] = track[:horizon + 1]
                    unplanned.remove(i)
                    placed.append(i)

                if failed is None:
                    return updated

                room = min(4, capacity - len(movers))
                extra = []
                if room:
                    outside = [j for j in others if j not in selected]
                    relaxed = tb.new_table()
                    for j in placed:
                        relaxed.add_path(j, updated[j])
                    for j in order:
                        if j != failed and j not in placed:
                            relaxed.hold(j, poses[j], 1)

                    pending = [j for j in movers if j in unplanned and j != failed]
                    escape = park(failed, relaxed, horizon, pending + outside)
                    if escape is not None:
                        chain = conflict_times(failed, escape, base, outside, horizon)
                        extra = sorted(chain, key=lambda j: (chain[j], -areas[j], priority[j]))
                        extra = extra[:room]
                    if not extra and failed not in promoted:
                        nearby = {}
                        for option in options(failed):
                            if not option["wait"]:
                                for j in option["blocker_ids"]:
                                    if j != leader and j not in selected:
                                        nearby[j] = nearby.get(j, 0) + 1
                        extra = sorted(nearby, key=lambda j: (-nearby[j], priority[j]))
                        extra = extra[:min(2, room)]

                if extra:
                    index = movers.index(failed)
                    if retry % 2:
                        movers[index:index] = extra
                    else:
                        movers[index + 1:index + 1] = extra
                elif failed != movers[0] and failed not in promoted:
                    promoted.add(failed)
                    movers.remove(failed)
                    movers.insert(0, failed)
                else:
                    break

        return fallback

    plan = None if fixed else memory["plan"]
    if plan is not None and time - plan[0] >= plan[1]:
        plan = None

    unfinished = [i for i in order if 0 < distances[i] < view.INF]
    partial = None
    if (
        not fixed and unfinished and (plan is None or plan[3] is not None)
        and time >= memory["next_seed"] and not step.exhausted()
        and (time == 0 or max(age[i] for i in unfinished) >= 6)
        and all(distance < view.INF for distance in distances)
    ):
        memory["next_seed"] = time + (13 if n <= 24 else 29)
        for _ in range(2 if time == 0 and n <= 20 else 1):
            attempt = memory["seed_attempt"]
            memory["seed_attempt"] = attempt + 1
            full, proposal = seed(attempt)
            if full is not None:
                plan = full
                break
            if proposal is not None and (partial is None or proposal[0] > partial[0]):
                partial = proposal
    if plan is None and partial is not None:
        plan = partial[1]

    if not fixed and unfinished and (plan is None or plan[3] is not None):
        base = remaining(plan)
        idle = sorted(
            (i for i in unfinished if len(base[i]) == 1),
            key=lambda i: (-min(age[i], 45), -areas[i], priority[i]),
        )
        misses = memory["misses"]
        direct_due = memory["direct_due"]
        if time >= memory["next_direct"] and not step.exhausted():
            memory["next_direct"] = time + (1 if n <= 20 else 2)
            ready = [i for i in idle if time >= direct_due[i]]
            window = max(15, max(len(track) - 1 for track in base.values()))
            changed = False
            for i in ready[:(4 if n <= 20 else 3)]:
                if step.exhausted():
                    break
                cap = min(2900, 560 + 29 * distances[i] + 130 * min(7, misses[i]))
                route = reserve(base, {i}).path(i, poses[i], cap)
                if route is None:
                    misses[i] += 1
                    direct_due[i] = time + 5 + (i + misses[i]) % 5
                else:
                    base[i] = route[:window + 1]
                    misses[i] = 0
                    direct_due[i] = time + 2
                    changed = True
            if changed:
                plan = pack(base)

        if time >= memory["next_repair"] and not step.exhausted():
            due = memory["repair_due"]
            leaders = [
                i for i in idle
                if len(base[i]) == 1 and time >= due[i] and (age[i] >= 4 or misses[i])
            ]
            if leaders:
                leader = leaders[0]
                attempt = memory["attempts"][leader]
                memory["attempts"][leader] = attempt + 1
                memory["next_repair"] = time + (2 if n <= 24 else 3)
                due[leader] = time + 6 + attempt % 4
                updated = repair(leader, attempt, base)
                if updated is not None:
                    plan = pack(updated)

    prescribed = {}
    offset = 0
    if plan is not None:
        offset = time - plan[0]
        prescribed = {i: at(track, offset + 1) for i, track in plan[2].items()}

    permit_cache = {}

    def permits(i, pose):
        if plan is None or i in prescribed or plan[3] is None:
            return True
        key = (i, pose)
        if key not in permit_cache:
            _, horizon, _, table, last_conflict = plan
            ok = table.step_ok(i, poses[i], pose, offset)
            if ok:
                if key not in last_conflict:
                    last_conflict[key] = next(
                        (t for t in range(horizon - 1, offset, -1)
                         if not table.step_ok(i, pose, pose, t)),
                        -1,
                    )
                ok = last_conflict[key] <= offset
            permit_cache[key] = ok
        return permit_cache[key]

    def ranked(i, pushed):
        key = (i, pushed)
        if key not in rank_cache:
            opts = options(i)

            def score(k):
                option = opts[k]
                if option["wait"]:
                    if distances[i] == 0 or distances[i] >= view.INF:
                        return -100
                    return 4 + min(20, 2 * age[i])
                return (
                    (6 if pushed else 9) * (option["dist"] - distances[i])
                    + (1 + min(6, age[i] // 4)) * recent[i].count(option["pose"])
                    + (3 if pushed else 2) * min(option["blockers"], 5)
                )

            rank_cache[key] = sorted(
                (k for k in step.rank(i, opts) if not pushed or not opts[k]["wait"]),
                key=score,
            )
        return rank_cache[key]

    budget = 0

    def satisfy(pending, depth):
        for index, i in enumerate(pending):
            if step.assigned(i) is None:
                if depth >= 64 or budget <= 0 or step.exhausted():
                    return False
                return place(i, pending[index + 1:], depth)
        return True

    def place(i, pending, depth):
        nonlocal budget
        if i in prescribed:
            choices = ((prescribed[i], False),)
        else:
            opts = options(i)
            choices = (
                (opts[k]["pose"],
                 depth == 0 and not prescribed and opts[k]["turn"]
                 and 0 < distances[i] < view.INF
                 and (opts[k]["dist"] < distances[i]
                      or (age[i] >= 6 and opts[k]["dist"] <= distances[i] + 1)))
                for k in ranked(i, depth > 0)
            )

        for pose, may_clear in choices:
            if depth:
                if budget <= 0 or step.exhausted():
                    return False
                budget -= 1
            if not permits(i, pose):
                continue
            ok, blockers = step.check(i, pose)
            if ok:
                mark = step.mark()
                step.assign(i, pose)
                if satisfy(tuple(blockers) + pending, depth + 1):
                    return True
                step.undo(mark)
            elif may_clear and budget > 0 and not step.exhausted():
                if step.sweepers(i, pose) is not None:
                    mark = step.mark()
                    displaced = step.clear(i, pose)
                    if displaced is not None and satisfy(tuple(displaced) + pending, depth + 1):
                        return True
                    step.undo(mark)
        return False

    if fixed:
        mark = step.mark()
        budget = max(64, 3 * n)
        pending = tuple(j for i in fixed for j in step.blockers_of(i))
        if not satisfy(pending, 1):
            step.undo(mark)
            memory["plan"] = None
            memory["expected"] = None
            return

    if prescribed:
        mark = step.mark()
        for i in order:
            if i in prescribed and step.assigned(i) is None:
                budget = max(72, 3 * n)
                if not place(i, (), 0):
                    step.undo(mark)
                    plan = None
                    prescribed.clear()
                    permit_cache.clear()
                    break

    for i in order:
        if step.assigned(i) is None:
            budget = 52 if areas[i] > 1 else 34
            place(i, (), 0)

    memory["plan"] = plan
    memory["expected"] = [step.assigned(i) or poses[i] for i in range(n)]
