route_memory = {}


def generate(order, step, view):
    n = step.n_agents
    if not n:
        return

    order = tuple(order)
    now = step.time
    fixed = tuple(step.constrained())
    current = tuple(step.pose(i) for i in range(n))
    distance = tuple(view.dist(i, current[i]) for i in range(n))
    area = tuple(view.agents[i]["area"] for i in range(n))
    priority = {i: rank for rank, i in enumerate(order)}
    active = tuple(i for i in order if distance[i] > 0)
    parked = tuple(i for i in order if distance[i] == 0)
    progress = (len(active), sum(min(d, view.INF) for d in distance))

    if route_memory.get("time") != now - 1:
        route_memory.clear()

    history = route_memory.get("history", ())
    repeats = history.count(current)
    previous = history[-1] if history else current
    best_progress = route_memory.get("best_progress", progress)
    quiet = (
        0 if progress < best_progress
        else min(40, route_memory.get("quiet", -1) + 1)
    )
    old_floor = route_memory.get("floor", distance)
    old_stall = route_memory.get("stall", (0,) * n)
    stall = tuple(
        min(40, old_stall[i] + 1)
        if history and 0 < distance[i] and distance[i] >= old_floor[i]
        else 0
        for i in range(n)
    )
    route_memory.update(
        time=now,
        history=(*history[-15:], current),
        best_progress=min(best_progress, progress),
        quiet=quiet,
        floor=tuple(min(old_floor[i], distance[i]) for i in range(n)),
        stall=stall,
    )

    option_cache = {}

    def options_for(i):
        if i not in option_cache:
            option_cache[i] = step.options(i)
        return option_cache[i]

    def advice_for(record):
        if record is None:
            return {}
        origin, paths, _, _ = record
        offset = now - origin
        advice = {}
        for i, path in paths.items():
            end = len(path) - 1
            if path[min(offset, end)] == current[i]:
                advice[i] = path[min(offset + 1, end)]
        return advice

    def fits_constraints(advice):
        return all(advice.get(i) == step.assigned(i) for i in fixed)

    def schedule_score(paths):
        mismatches = sum(
            i in paths and paths[i][min(1, len(paths[i]) - 1)] != step.assigned(i)
            for i in fixed
        )
        exposed = 0
        if len(paths) < n:
            for i, path in paths.items():
                if len(path) < 2 or path[1] == path[0]:
                    continue
                for option in options_for(i):
                    if option["pose"] == path[1]:
                        exposed += sum(j not in paths for j in option["blocker_ids"])
                        break
        delay = sum(len(path) - 1 - distance[i] for i, path in paths.items())
        return (
            len(paths) == n and mismatches == 0,
            sum(i in paths for i in active),
            len(paths) - mismatches,
            -exposed,
            -delay,
        )

    def routing_order(mode, failures):
        if mode == 0:
            return sorted(active, key=lambda i: (-area[i], -distance[i])) + list(parked)
        if mode == 2:
            return sorted(active, key=lambda i: (-area[i], distance[i])) + list(parked)
        if mode == 4:
            return sorted(
                active,
                key=lambda i: (len(view.neighbours(i, current[i])), -area[i], -stall[i]),
            ) + list(parked)

        failed_rank = {i: rank for rank, i in enumerate(failures)}
        if mode == 3:
            return sorted(
                order,
                key=lambda i: (i not in failed_rank, not distance[i], -stall[i]),
            )
        return sorted(
            order,
            key=lambda i: (
                i not in failed_rank,
                failed_rank.get(i, n),
                not distance[i],
                -area[i] if mode == 1 else -stall[i],
            ),
        )

    def build(seed, queue, guard, failures):
        paths = dict(seed)
        queue = [i for i in queue if i not in paths and distance[i] < view.INF]
        hard = set(failures)
        missed = []
        small = n <= 16
        batch = (2 if small else 14) if guard else max(1, len(queue))
        work = (36000 + 1500 * len(queue)) if small else (21000 + 570 * len(queue))
        table = view.toolbox.new_table()
        for i, path in paths.items():
            table.add_path(i, path)

        for start in range(0, len(queue), batch):
            end = min(start + batch, len(queue))
            if start:
                table = view.toolbox.new_table()
                for i, path in paths.items():
                    table.add_path(i, path)

            if guard:
                for i in queue[end:]:
                    table.hold(i, current[i], guard)

            for index in range(start, end):
                i = queue[index]
                remaining = len(queue) - index
                desired = (
                    (2600 if small else 850)
                    + (36 if small else 21) * min(distance[i], 100)
                    + (900 if small else 400) * (i in hard)
                    + (100 if small else 45) * min(quiet, 14)
                )
                cap = min(desired, 2 * work // remaining, work - 300 * (remaining - 1))
                path = table.path(i, current[i], cap)
                if path is None:
                    missed.append(i)
                    work -= cap
                    continue

                table.add_path(i, path)
                paths[i] = path
                work -= min(cap, 75 + 10 * len(path))

        return paths, table, tuple(missed)

    record = route_memory.get("routes")
    advice = advice_for(record)
    full = len(advice) == n and fits_constraints(advice)
    last_retry = route_memory.get("last_retry", -100)
    gap = (2 if repeats else 4) if n <= 16 else (4 if repeats else 7)
    if active and not full and now - last_retry >= gap and not step.exhausted():
        serial = route_memory.get("serial", 0)
        cycle = route_memory.get("cycle", 0)
        failures = route_memory.get("failures", ())
        seed = {}
        if record is not None:
            origin, old_paths, _, _ = record
            for i in advice:
                path = old_paths[i]
                seed[i] = path[min(now - origin, len(path) - 1):]

        best_score = schedule_score(seed)
        if n <= 16:
            attempts = 4 if not history else (3 if repeats or quiet >= 8 else 2)
        else:
            attempts = 2 if not history or (quiet >= 12 and cycle % 3 == 0) else 1

        for attempt in range(attempts):
            repair = (
                attempt == 0
                and len(seed) >= max(1, n // 4)
                and len(seed) < n
                and cycle % 3 != 2
                and all(i not in seed or advice[i] == step.assigned(i) for i in fixed)
            )
            if repair:
                mode = 1
                guard = 0
                initial = seed
            else:
                mode = serial % 6
                serial += 1
                guard = 2 if mode in (0, 1, 4) else (1 if mode in (2, 5) else 0)
                initial = {}

            queue = routing_order(mode, failures)
            paths, table, failures = build(initial, queue, guard, failures)
            score = schedule_score(paths)
            if score > best_score or (score == best_score and repeats and not repair):
                horizon = max((len(path) - 1 for path in paths.values()), default=0)
                record = (now, paths, table, horizon)
                best_score = score
            if score[0]:
                break

        route_memory.update(routes=record, serial=serial, cycle=cycle + 1,
                            failures=failures, last_retry=now)
        advice = advice_for(record)
        full = len(advice) == n and fits_constraints(advice)

    required = tuple(dict.fromkeys(j for i in fixed for j in step.blockers_of(i)))

    if full:
        mark = step.mark()
        agenda = [(i, False) for i in reversed(order)]
        agenda.extend((i, True) for i in reversed(required))
        while agenda:
            i, pushed = agenda.pop()
            if step.assigned(i) is not None:
                continue
            if pushed and step.exhausted():
                break
            target = advice[i]
            ok, blockers = step.check(i, target)
            if not ok:
                break
            step.assign(i, target)
            agenda.extend((j, True) for j in reversed(tuple(blockers)))
        else:
            return
        step.undo(mark)
        route_memory["routes"] = None
        record = None

    reference_table = None
    offset = 0
    if record is not None:
        origin, paths, table, horizon = record
        offset = now - origin
        if paths and len(paths) == len(advice) < n and offset < horizon:
            reference_table = table

    ranking_cache = {}
    recent = history[-10:]
    trial_limit = 128 if n <= 16 else 90
    trials = 0

    def ranked_options(i):
        if i not in ranking_cache:
            options = options_for(i)
            pressure = min(5, max(stall[i] // 5, quiet // 9, repeats))
            target = advice.get(i)

            def score(k):
                option = options[k]
                pose = option["pose"]
                visits = sum(state[i] == pose for state in recent)
                cost = (
                    (5.5 - 0.3 * pressure) * min(option["dist"], view.INF)
                    + 0.9 * option["blockers"]
                    + (0.25 + 0.52 * pressure) * visits
                )
                if option["wait"]:
                    cost += 1.25 + pressure if distance[i] else -13
                elif pose == previous[i]:
                    cost += 0.5 + 0.55 * pressure
                if reference_table is not None and target is None:
                    if not reference_table.step_ok(i, current[i], pose, offset):
                        cost += 6.5
                return pose != target, cost

            ranking_cache[i] = [
                options[k] for k in sorted(step.rank(i, options), key=score)
            ]
        return ranking_cache[i]

    def hardest_first(ids):
        ids = tuple(ids)
        if len(ids) < 2:
            return ids
        return tuple(sorted(
            ids, key=lambda i: (len(options_for(i)), -area[i], priority[i])
        ))

    def settle(pending, depth):
        for index, i in enumerate(pending):
            if step.assigned(i) is None:
                return place(i, pending[index + 1:], depth, True)
        return True

    def place(i, pending, depth, pushed):
        nonlocal trials
        if pushed and depth >= 72:
            return False

        for option in ranked_options(i):
            if pushed:
                if trials >= trial_limit or step.exhausted():
                    return False
                if option["wait"]:
                    continue

            pose = option["pose"]
            trials += 1
            ok, blockers = step.check(i, pose)
            if ok:
                if blockers and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if settle(hardest_first(blockers) + pending, depth + 1):
                    return True
                step.undo(mark)
                continue

            if pushed or not option["turn"] or step.exhausted():
                continue
            if pose != advice.get(i) and option["dist"] >= distance[i]:
                continue
            if not step.sweepers(i, pose):
                continue
            wait_ok, wait_blockers = step.check(i, current[i])
            if not wait_ok or wait_blockers:
                continue

            mark = step.mark()
            displaced = step.clear(i, pose)
            if displaced is not None and settle(
                hardest_first(displaced) + pending, depth + 1
            ):
                return True
            step.undo(mark)

        return False

    if required and not settle(hardest_first(required), 0):
        return

    for i in order:
        if step.assigned(i) is None:
            trials = 0
            place(i, (), 0, False)
