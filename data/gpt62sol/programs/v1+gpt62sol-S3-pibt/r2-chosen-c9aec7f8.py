from collections import deque
from itertools import permutations


memory = {}


def generate(order, step, view) -> None:
    now = step.time
    n = view.n_agents
    ids = range(n)
    order = tuple(order)
    current = tuple(step.pose(i) for i in ids)
    fixed = tuple(step.constrained())
    dense = n >= 20
    previous = memory.get("time", -1)

    if now < previous or (now == previous and current != memory.get("current")):
        memory.clear()
        previous = -1
    memory["time"] = now
    memory["current"] = current

    distances = tuple(view.dist(i, current[i]) for i in ids)
    if not fixed and not any(distances):
        return

    history = memory.setdefault("history", deque(maxlen=36 if dense else 24))
    repeated = current in history
    if now != previous:
        history.append(current)
    total = sum(distances)
    if total < memory.get("best_distance", total + 1):
        memory["best_distance"] = total
        memory["progress_at"] = now
    stalled = now - memory["progress_at"]
    escaping = repeated or stalled >= 4
    endpoints = memory.setdefault("endpoints", deque(maxlen=12))

    def frame(paths, t):
        return tuple(path[min(t, len(path) - 1)] for path in paths)

    def replay(targets):
        mark = step.mark()
        pending = [i for i in reversed(order) if targets[i] != current[i]]
        while pending:
            i = pending.pop()
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned == targets[i]:
                    continue
                step.undo(mark)
                return False
            if targets[i] == current[i] or step.exhausted():
                step.undo(mark)
                return False
            ok, blockers = step.check(i, targets[i])
            if not ok:
                step.undo(mark)
                return False
            step.assign(i, targets[i])
            pending.extend(reversed(tuple(blockers)))
        return True

    def install(paths, complete):
        duration = max(map(len, paths)) - 1
        if duration > 0 and replay(frame(paths, 1)):
            memory["schedule"] = (now, duration, tuple(paths), complete)
            if dense and not complete:
                end = frame(paths, duration)
                if not endpoints or end != endpoints[-1]:
                    endpoints.append(end)
            return True
        return False

    incumbent = None
    saved = memory.pop("schedule", None)
    if saved is not None and not fixed:
        start, duration, paths, complete = saved
        offset = now - start
        if 0 <= offset < duration and frame(paths, offset) == current:
            if complete or now < memory.get("retry_at", 0):
                if replay(frame(paths, offset + 1)):
                    memory["schedule"] = saved
                    return
                memory["retry_at"] = now
            else:
                incumbent = [path[min(offset, len(path) - 1):] for path in paths]
        elif offset < duration:
            memory["retry_at"] = now

    def plan(incumbent):
        tb = view.toolbox
        areas = tuple(view.agents[i]["area"] for i in ids)
        cap = min(
            9500,
            max(2800, 5 * view.width * view.height) + 140 * min(stalled, 25),
        )
        searches_left = n + min(52, 15 + 5 * n) + (24 if dense else 0)
        repair_budget = min(42, n + 12) if dense else 0
        if dense:
            memory["retry_at"] = now + (8 if repeated else 10)
        else:
            memory["retry_at"] = now + (4 if n <= 8 and stalled < 12 else 7)

        base = tuple(sorted(
            order, key=lambda i: (distances[i] == 0, -areas[i], -distances[i])
        ))
        long_first = tuple(sorted(
            base, key=lambda i: (distances[i] == 0, -distances[i])
        ))
        short_first = tuple(sorted(
            base, key=lambda i: (distances[i] == 0, distances[i])
        ))
        guides = {}
        staging = {}

        def guide(i):
            if i not in guides:
                path = [current[i]]
                distance = distances[i]
                if distance < view.INF:
                    for _ in range(min(72, distance)):
                        pose = path[-1]
                        candidates = []
                        for nxt in view.neighbours(i, pose):
                            nd = view.dist(i, nxt)
                            if nd < distance:
                                candidates.append((nd, nxt[2] != pose[2], nxt))
                        if not candidates:
                            break
                        distance, _, nxt = min(candidates)
                        path.append(nxt)
                guides[i] = path
            return guides[i]

        def traffic_order():
            common = memory.get("goal_cells")
            if common is None:
                common = []
                for i in ids:
                    x, y, heading = view.agents[i]["goal"]
                    headings = range(4) if heading is None else (heading,)
                    footprints = []
                    for h in headings:
                        pose = (x, y, h)
                        if view.fits(i, pose) and view.dist(i, pose) == 0:
                            footprints.append(set(view.cells(i, pose)))
                    common.append(set.intersection(*footprints) if footprints else set())
                memory["goal_cells"] = common
            routes = [
                {cell for pose in guide(i)[1:] for cell in view.cells(i, pose)}
                for i in ids
            ]
            pressure = [
                sum(j != i and bool(common[i] & routes[j]) for j in ids)
                for i in ids
            ]
            return tuple(sorted(
                long_first, key=lambda i: (distances[i] == 0, pressure[i])
            ))

        def reserve(paths, excluded):
            table = tb.new_table()
            for j in ids:
                if j not in excluded:
                    table.add_path(j, paths[j])
            return table

        def find(i, table, limit):
            nonlocal searches_left
            if searches_left <= 0 or step.exhausted() or distances[i] >= view.INF:
                return None
            searches_left -= 1
            return table.path(i, current[i], cap=limit)

        def can_park(i, table, pose, t, tail):
            return table.step_ok(i, pose, pose, max(t, tail)) and all(
                table.step_ok(i, pose, pose, k) for k in range(t, tail)
            )

        def valid_path(i, table, path, tail):
            return can_park(i, table, path[-1], len(path) - 1, tail) and all(
                table.step_ok(i, a, b, t)
                for t, (a, b) in enumerate(zip(path, path[1:]))
            )

        def advance(i, table, tail):
            route = guide(i)
            path = [current[i]]
            next_index = 1
            waits_left = 6
            for t in range(20):
                if next_index == len(route):
                    break
                pose = path[-1]
                nxt = route[next_index]
                if table.step_ok(i, pose, nxt, t):
                    path.append(nxt)
                    next_index += 1
                elif waits_left and table.step_ok(i, pose, pose, t):
                    path.append(pose)
                    waits_left -= 1
                else:
                    break
            for t in range(len(path) - 1, 0, -1):
                if path[t] != path[t - 1] and can_park(i, table, path[t], t, tail):
                    return path[:t + 1]
            return None

        best_partial = incumbent
        best_partial_value = (0, 0)
        best_full = None
        best_cost = None

        def offer(paths, bonus=0):
            nonlocal best_partial, best_partial_value, best_full, best_cost
            duration = max(map(len, paths)) - 1
            if not duration:
                return
            end = tuple(path[-1] for path in paths)
            remaining = tuple(view.dist(i, end[i]) for i in ids)
            if not any(remaining):
                cost = 0
                for i, path in enumerate(paths):
                    arrival = len(path) - 1
                    while arrival and view.dist(i, path[arrival - 1]) == 0:
                        arrival -= 1
                    cost += arrival
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_full = list(paths)
                return
            early = sum(
                distances[i] - view.dist(i, path[min(6, len(path) - 1)])
                for i, path in enumerate(paths)
            )
            settled = sum(
                (remaining[i] == 0) - (distances[i] == 0) for i in ids
            )
            value = (
                6 * (total - sum(remaining)) + 3 * early + 5 * settled
                + bonus - 18 * (end in history) - duration // 5
                - 12 * (dense and end in endpoints and paths is not incumbent),
                -duration,
            )
            if value > best_partial_value:
                best_partial_value = value
                best_partial = list(paths)

        if incumbent is not None:
            offer(incumbent)

        def salvage(paths, finished, unresolved):
            parked = tb.new_table()
            for j in unresolved:
                parked.add_path(j, [current[j]])
            horizon = min(14, max(len(paths[j]) - 1 for j in finished))
            for t in range(horizon):
                if any(
                    not parked.step_ok(
                        j, paths[j][min(t, len(paths[j]) - 1)],
                        paths[j][min(t + 1, len(paths[j]) - 1)], t,
                    )
                    for j in finished
                ):
                    break
                offer([
                    path[:t + 2] if path is not None else [current[j]]
                    for j, path in enumerate(paths)
                ])

            if dense:
                # A rejected route becomes another stationary reservation.
                parked_ids = list(unresolved)
                active = set(finished)
                for j in parked_ids:
                    if not active or step.exhausted():
                        return
                    table = tb.new_table()
                    table.add_path(j, [current[j]])
                    for i in finished:
                        if i in active and not valid_path(i, table, paths[i], 0):
                            active.remove(i)
                            parked_ids.append(i)
                offer([paths[i] if i in active else [current[i]] for i in ids])

        learned = memory.get("priority", base)
        traffic = traffic_order() if n <= 12 or dense else long_first
        menu = deque([
            (learned, 1), (long_first, 1), (traffic, 2),
            (base, 2), (short_first, 1), (order, 1), (long_first, 4),
        ])
        if dense:
            menu.insert(1, (traffic, 1))
        if n <= 4:
            alternatives = tuple(permutations(base))
            start = memory.get("permutation", 0)
            for k in range(min(6, len(alternatives))):
                priority = alternatives[(start + k) % len(alternatives)]
                menu.insert(min(4 + 2 * k, len(menu)), (priority, 1))
            memory["permutation"] = (start + 5) % len(alternatives)
        elif stalled >= 8:
            shift = (now // 4) % n
            menu.insert(3, (base[shift:] + base[:shift], 1))

        attempted = set()
        first_complete_trial = None
        trials = 7 if n <= 4 else 4
        for trial in range(trials):
            while menu and menu[0] in attempted:
                menu.popleft()
            if not menu or searches_left <= max(4, n // 2) or step.exhausted():
                break
            if dense and trial and searches_left <= repair_budget + n:
                break
            priority, guard = menu.popleft()
            attempted.add((priority, guard))
            paths = [None] * n
            failed_at = n

            for index, i in enumerate(priority):
                table = tb.new_table()
                for j in priority[:index]:
                    if paths[j] is None:
                        table.hold(j, current[j], guard)
                    else:
                        table.add_path(j, paths[j])
                for j in priority[index + 1:]:
                    table.hold(j, current[j], guard)
                path = find(i, table, cap)
                if path:
                    paths[i] = path
                    continue
                failed_at = min(failed_at, index)
                if not dense or trial or searches_left <= repair_budget or step.exhausted():
                    break

            if failed_at == n:
                offer(paths)
                if first_complete_trial is None:
                    first_complete_trial = trial
            else:
                failed = priority[failed_at]
                if failed_at:
                    learned = (failed,) + priority[:failed_at] + priority[failed_at + 1:]
                else:
                    learned = priority[1:] + priority[:1]
                memory["priority"] = learned
                if trial < 2:
                    menu.insert(1, (learned, 1))

                finished = [j for j in priority if paths[j] is not None]
                unresolved = [j for j in priority if paths[j] is None]
                if finished:
                    salvage(paths, finished, unresolved)

            if first_complete_trial is not None and (
                best_cost <= total + max(2, n // 2) or trial > first_complete_trial
            ):
                break

        if best_full is not None and install(best_full, True):
            return True

        safe = list(best_partial) if best_partial is not None else [[p] for p in current]
        repair_order = tuple(dict.fromkeys(learned[:1] + long_first + base))
        for i in repair_order:
            if step.exhausted():
                break
            previous_end = view.dist(i, safe[i][-1])
            if previous_end == 0:
                continue
            table = reserve(safe, (i,))
            tail = max(map(len, safe)) - 1
            path = None
            if not dense or searches_left > 24:
                path = find(i, table, min(cap, 3200))
            if not path:
                path = advance(i, table, tail)
            if path and view.dist(i, path[-1]) < previous_end:
                safe[i] = path
                offer(safe)

        if best_full is not None and install(best_full, True):
            return True

        def stage(i, table, tail):
            if dense and can_park(i, table, current[i], 0, tail):
                return [current[i]]
            if i not in staging:
                queue = deque([[current[i]]])
                seen = {current[i]}
                candidates = []
                depth_limit = 16 if dense else 11
                pose_limit = 160 if dense else 84
                while queue:
                    path = queue.popleft()
                    pose = path[-1]
                    distance = view.dist(i, pose)
                    if len(path) > 1 and distance < view.INF:
                        candidates.append((distance + 2 * len(path), len(path), path))
                    if len(path) >= depth_limit:
                        continue
                    for nxt in view.neighbours(i, pose):
                        if len(seen) >= pose_limit:
                            break
                        if nxt not in seen:
                            seen.add(nxt)
                            queue.append(path + [nxt])
                staging[i] = [path for _, _, path in sorted(candidates)]

            for index, path in enumerate(staging[i]):
                if valid_path(i, table, path, tail):
                    return path
                if dense and index < 32:
                    for delay in (1, 3):
                        delayed = [current[i]] * delay + path
                        if valid_path(i, table, delayed, tail):
                            return delayed
            return None

        def blockers_on_guide(i):
            route = guide(i)
            others = [j for j in ids if j != i]
            if not dense and len(others) > 10:
                x, y, _ = current[i]
                others.sort(key=lambda j: (
                    abs(x - current[j][0]) + abs(y - current[j][1]), j
                ))
                others = others[:10]
            conflicts = []
            for j in others:
                table = tb.new_table()
                table.add_path(j, safe[j])
                for t, (a, b) in enumerate(zip(route, route[1:])):
                    if not table.step_ok(i, a, b, t):
                        conflicts.append((t, areas[j], j))
                        break
            return [j for _, _, j in sorted(conflicts)]

        def route_around_group(i, group, guard):
            previous_end = view.dist(i, safe[i][-1])
            excluded = (i,) + group
            table = reserve(safe, excluded)
            tail = max(len(safe[j]) - 1 for j in ids if j not in excluded)
            for j in group:
                table.hold(j, current[j], guard)
            tail = max(tail, guard - 1)
            focus = find(i, table, min(cap, 4800))
            if not focus:
                focus = advance(i, table, tail)
            if not focus or view.dist(i, focus[-1]) >= previous_end:
                return None

            routes = [focus]
            for t in dict.fromkeys((2 * (len(focus) - 1) // 3, (len(focus) - 1) // 3)):
                if 2 <= t < len(focus) - 1 and view.dist(i, focus[t]) < previous_end:
                    if can_park(i, table, focus[t], t, tail):
                        routes.append(focus[:t + 1])

            def place_blockers(route, push_order):
                candidate = list(safe)
                candidate[i] = route
                for index, j in enumerate(push_order):
                    if step.exhausted():
                        return None, j
                    pending = push_order[index:]
                    reserved = reserve(candidate, pending)
                    end_time = max(
                        len(candidate[k]) - 1 for k in ids if k not in pending
                    )
                    for k in pending[1:]:
                        reserved.hold(k, current[k], 1)
                    path = find(j, reserved, min(cap, 2800))
                    if not path:
                        path = stage(j, reserved, end_time)
                    if not path:
                        return None, j
                    candidate[j] = path
                return candidate, None

            for route in routes:
                if step.exhausted():
                    break
                needed = []
                for j in group:
                    parked = tb.new_table()
                    parked.add_path(j, safe[j])
                    if not valid_path(i, parked, route, len(safe[j]) - 1):
                        needed.append(j)
                push_order = tuple(sorted(needed, key=lambda j: -areas[j]))
                candidate, failed = place_blockers(route, push_order)
                if candidate is not None:
                    return candidate

                reordered = (failed,) + tuple(j for j in push_order if j != failed)
                delayed = [current[i]] * (4 if stalled < 16 else 7) + route
                if valid_path(i, table, delayed, tail):
                    # A delay can encounter paths that were clear at the original times.
                    candidate, _ = place_blockers(delayed, tuple(sorted(
                        group, key=lambda j: (j != failed, -areas[j])
                    )))
                elif reordered != push_order:
                    candidate, _ = place_blockers(route, reordered)
                if candidate is not None:
                    return candidate
            return None

        if dense:
            last_probe = memory.setdefault("last_probe", {})
            priorities = sorted(
                repair_order,
                key=lambda i: (last_probe.get(i, -1), -areas[i], -distances[i]),
            )
            probes = 0
            for i in priorities:
                if probes >= 8 or searches_left <= 0 or step.exhausted():
                    break
                previous_end = view.dist(i, safe[i][-1])
                if previous_end == 0:
                    continue
                blockers = blockers_on_guide(i)
                last_probe[i] = now
                if not blockers:
                    continue
                widths = tuple(dict.fromkeys((min(7, len(blockers)), min(3, len(blockers)))))
                for width in widths:
                    if probes >= 8 or searches_left <= 0 or step.exhausted():
                        break
                    probes += 1
                    candidate = route_around_group(i, tuple(blockers[:width]), 2)
                    if candidate is None:
                        continue
                    focus_end = view.dist(i, candidate[i][-1])
                    end = tuple(path[-1] for path in candidate)
                    bonus = 0
                    if escaping and end not in history and end not in endpoints:
                        bonus = min(36, 6 + 4 * (previous_end - focus_end))
                    offer(candidate, bonus)
                    if best_partial is not None and candidate == best_partial:
                        safe = list(best_partial)
                    break
                if best_full is not None:
                    break
        elif escaping or best_partial is None or n <= 4:
            probes = 0
            for i in repair_order:
                if probes >= 6 or step.exhausted():
                    break
                previous_end = view.dist(i, safe[i][-1])
                if previous_end == 0:
                    continue
                blockers = blockers_on_guide(i)[:3]
                groups = [(j,) for j in blockers]
                if len(blockers) >= 2:
                    groups.insert(2, tuple(blockers[:2]))
                elif len(blockers) == 1:
                    groups.append((blockers[0],))

                for group in groups:
                    if probes >= 6 or step.exhausted():
                        break
                    probes += 1
                    guard = 3 + (now + probes) % 4
                    table = reserve(safe, (i,) + group)
                    for j in group:
                        table.hold(j, current[j], guard)

                    focus = find(i, table, min(cap, 4400))
                    if not focus:
                        focus = advance(i, table, max(guard, max(map(len, safe)) - 1))
                    if not focus:
                        continue
                    focus_end = view.dist(i, focus[-1])
                    if focus_end >= previous_end:
                        continue

                    candidate = list(safe)
                    candidate[i] = focus
                    for index, j in enumerate(group):
                        tail = max(guard, max(map(len, candidate)) - 1)
                        table = reserve(candidate, group[index:])
                        for k in group[index + 1:]:
                            table.hold(k, current[k], 2)
                        path = find(j, table, min(cap, 3000))
                        if not path:
                            path = stage(j, table, tail)
                        if not path:
                            break
                        candidate[j] = path
                    else:
                        bonus = 0
                        if escaping and frame(candidate, max(map(len, candidate)) - 1) not in history:
                            bonus = min(42, 8 + 5 * (previous_end - focus_end))
                        offer(candidate, bonus)
                        safe = candidate
                        break

                if best_full is not None:
                    break

        if best_full is not None and install(best_full, True):
            return True
        return best_partial is not None and install(best_partial, False)

    if (
        not fixed
        and now != previous
        and now >= memory.get("retry_at", 0)
        and not step.exhausted()
        and plan(incumbent)
    ):
        return

    checks_left = 0
    visits = {}
    turn_intents = memory.setdefault("turn_intents", {})

    def resolve(pending):
        while pending and step.assigned(pending[0]) is not None:
            pending = pending[1:]
        if not pending:
            return True
        if checks_left <= 0 or step.exhausted():
            return False
        return choose(pending[0], pending[1:], True)

    def choose(i, pending, pushed):
        nonlocal checks_left
        options = step.options(i)
        ranked = step.rank(i, options)
        distance = distances[i]

        if pushed or (escaping and distance > 0):
            if escaping and i not in visits:
                counts = {}
                for configuration in history:
                    pose = configuration[i]
                    counts[pose] = counts.get(pose, 0) + 1
                visits[i] = counts
            counts = visits.get(i, {})
            weight = 3 if stalled >= 9 or repeated else 5

            def rank_key(k):
                option = options[k]
                return (
                    weight * (option["dist"] - distance)
                    + 3 * min(5, counts.get(option["pose"], 0))
                    + min(3, option["blockers"])
                    + 3 * (escaping and option["wait"])
                )

            ranked = sorted(ranked, key=rank_key)
        elif distance == 0:
            ranked = sorted(ranked, key=lambda k: not options[k]["wait"])

        if not pushed and i in turn_intents:
            deadline, start, target = turn_intents[i]
            if deadline == now and start == current[i]:
                ranked = sorted(ranked, key=lambda k: options[k]["pose"] != target)

        for k in ranked:
            if checks_left <= 0 or step.exhausted():
                break
            option = options[k]
            if pushed and option["wait"]:
                continue
            if distance < view.INF <= option["dist"]:
                continue
            pose = option["pose"]
            checks_left -= 1
            ok, blockers = step.check(i, pose)
            if ok:
                mark = step.mark()
                step.assign(i, pose)
                if resolve(tuple(blockers) + pending):
                    return True
                step.undo(mark)
            elif (
                not pushed
                and option["turn"]
                and distance > 0
                and (option["dist"] < distance or (escaping and option["dist"] == distance))
                and not step.exhausted()
                and step.sweepers(i, pose) is not None
            ):
                mark = step.mark()
                blockers = step.clear(i, pose)
                if blockers is not None and resolve(tuple(blockers) + pending):
                    turn_intents[i] = (now + 1, current[i], pose)
                    return True
                step.undo(mark)
        return False

    if fixed:
        pending = tuple(dict.fromkeys(j for i in fixed for j in step.blockers_of(i)))
        checks_left = 72
        if not resolve(pending):
            return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is not None:
            continue
        checks_left = 54 if escaping else 30
        if not choose(i, (), False) and not step.exhausted():
            ok, blockers = step.check(i, current[i])
            if ok and not blockers:
                step.assign(i, current[i])
