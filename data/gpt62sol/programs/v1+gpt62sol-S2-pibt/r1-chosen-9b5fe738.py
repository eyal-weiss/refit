import math
import random


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    now = step.time
    poses = [step.pose(i) for i in range(n)]
    priority = {i: k for k, i in enumerate(order)}
    fixed = sorted(step.constrained(), key=priority.get)

    if now != memory.get("time", -2) + 1:
        memory.clear()
    memory["time"] = now

    history = memory.setdefault("history", [[] for _ in range(n)])
    for i, pose in enumerate(poses):
        history[i].append(pose)
        if len(history[i]) > 12:
            del history[i][0]

    configurations = memory.setdefault("configurations", [])
    configuration = tuple(poses)
    configurations.append(configuration)
    if len(configurations) > 9:
        del configurations[0]

    pending_turns = memory.pop("turns", {})
    cleared_turns = {}
    memory["turns"] = cleared_turns

    def tail(route, limit=None):
        start, path = route
        offset = min(now - start, len(path) - 1)
        if limit is None:
            return path[offset:]
        return path[offset:offset + limit]

    def next_pose(route):
        start, path = route
        return path[min(now + 1 - start, len(path) - 1)]

    def follow_schedule(schedule):
        targets = [next_pose(schedule[i]) for i in range(n)]
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        def follow(i):
            assigned = step.assigned(i)
            if assigned is not None:
                return assigned == targets[i]
            if step.exhausted():
                return False
            ok, blockers = step.check(i, targets[i])
            if not ok:
                return False
            step.assign(i, targets[i])
            return all(follow(j) for j in blockers)

        mark = step.mark()
        for i in fixed:
            if not all(follow(j) for j in step.blockers_of(i)):
                step.undo(mark)
                return False
        for i in order:
            if not follow(i):
                step.undo(mark)
                return False
        return True

    maneuver = memory.pop("maneuver", None)
    continuation = None
    if maneuver is not None and not fixed:
        end, schedule, focus, chunks_left = maneuver
        if now == end:
            continuation = focus if chunks_left else None
        elif now < end and all(tail(schedule[i], 1)[0] == poses[i] for i in order):
            if follow_schedule(schedule):
                memory["maneuver"] = maneuver
                return

    routes = {
        i: route for i, route in memory.get("routes", {}).items()
        if tail(route, 1)[0] == poses[i]
    }
    if len(routes) == n:
        if follow_schedule(routes):
            memory["routes"] = routes
            return
        if not fixed:
            routes = {}
            memory["retry"] = now

    distances = [view.dist(i, poses[i]) for i in range(n)]
    if not fixed and all(d == 0 for d in distances):
        return

    progress = sum(d + 2 * (d != 0) for d in distances)
    previous_best, progress_time = memory.get("progress", (progress, now))
    if progress < previous_best:
        previous_best, progress_time = progress, now
    memory["progress"] = (previous_best, progress_time)
    stalled = (
        now - progress_time >= (10 if n <= 16 else 14)
        or (now >= 8 and configurations.count(configuration) >= 3)
    )

    areas = [agent["area"] for agent in view.agents]
    toolbox = view.toolbox
    radii = memory.get("radii")
    if radii is None:
        radii = []
        for agent in view.agents:
            px, py = agent["pivot"]
            radii.append(math.hypot(
                max(px, agent["length"] - px),
                max(py, agent["width"] - py),
            ))
        memory["radii"] = radii

    def first_hit(i, path, j, other):
        last = len(path) - 1
        other_last = len(other) - 1
        reach = math.ceil(radii[i] + radii[j]) + 2
        table = None
        for t in range(max(last, other_last) + 1):
            a = path[min(t, last)]
            c = other[min(t, other_last)]
            if abs(a[0] - c[0]) > reach or abs(a[1] - c[1]) > reach:
                continue
            if table is None:
                table = toolbox.new_table()
                table.add_path(j, other)
            if not table.step_ok(i, a, path[min(t + 1, last)], t):
                return t
        return None

    def repair_order(sequence, finished, missed, attempt):
        missed = [i for i in missed if distances[i] < view.INF]
        if not missed:
            return sequence
        focus = missed[(attempt // 3) % len(missed)]
        index = sequence.index(focus)
        if index == 0:
            return sequence

        parked = {}
        for k, j in enumerate(sequence[:index]):
            if j in finished:
                for cell in view.cells(j, finished[j]):
                    parked[cell] = min(k, parked.get(cell, k))

        insertion = index
        pose = poses[focus]
        distance = distances[focus]
        for _ in range(min(distance, 96) + 1):
            for cell in view.cells(focus, pose):
                insertion = min(insertion, parked.get(cell, index))
            if insertion == 0 or distance == 0:
                break
            for candidate in view.neighbours(focus, pose):
                if view.dist(focus, candidate) < distance:
                    pose = candidate
                    distance -= 1
                    break
            else:
                break

        if insertion == index:
            insertion = 0
        return sequence[:insertion] + [focus] + sequence[insertion:index] + sequence[index + 1:]

    def goal_order(sequence, schedule, attempt):
        missing = [
            i for i in sequence
            if i not in schedule and 0 < distances[i] < view.INF
        ]
        if not schedule or not missing:
            return None

        offset = (attempt // 2) % len(missing)
        missing = missing[offset:] + missing[:offset]
        for i in missing[:2]:
            if step.exhausted():
                break
            index = sequence.index(i)
            if not index:
                continue
            table = toolbox.new_table()
            probe = table.path(i, poses[i], cap=min(4000, 900 + 28 * distances[i]))
            if not probe:
                continue
            for k, j in enumerate(sequence[:index]):
                if j in schedule and first_hit(i, probe, j, [schedule[j][1][-1]]) is not None:
                    return sequence[:k] + [i] + sequence[k:index] + sequence[index + 1:]
        return None

    def plan(sequence, keep, guard, attempt):
        planned = {i: tail(route) for i, route in keep.items()}
        for i in sequence:
            if step.exhausted():
                break
            if i in planned or distances[i] >= view.INF:
                continue
            table = toolbox.new_table()
            for j in sequence:
                if j in planned:
                    table.add_path(j, planned[j])
                elif j != i:
                    table.hold(j, poses[j], guard)
            cap = min(5200, 1400 + 34 * distances[i] + 250 * min(attempt, 5))
            path = table.path(i, poses[i], cap=cap)
            if path:
                planned[i] = path
        return {i: (now, path) for i, path in planned.items()}

    def path_merit(paths):
        covered = sum((areas[i] + 3) * min(distances[i], 96) for i in paths)
        arrival = sum(len(path) - 1 for path in paths.values())
        return len(paths), covered, -arrival

    def merit(schedule):
        return path_merit({i: tail(route) for i, route in schedule.items()})

    def improve(schedule, attempt):
        paths = {i: tail(route) for i, route in schedule.items()}
        best = paths.copy()
        best_merit = path_merit(best)
        calls = min(24, 10 + n // 4)
        waypoint_calls = 5 if n <= 16 else 3
        guard = 1 + attempt % 2
        tries = [0] * n
        evictions = set()
        probes = {}
        reachable = [i for i in order if distances[i] < view.INF]

        def table_for(reserved, skip, offset, hold):
            table = toolbox.new_table()
            for j, path in reserved.items():
                start = min(offset, len(path) - 1)
                table.add_path(j, path[start:])
            if hold > offset:
                for j in order:
                    if j != skip and j not in reserved:
                        table.hold(j, poses[j], hold - offset)
            return table

        def find(i, reserved, start, offset=0, hold=guard):
            nonlocal calls
            if calls <= 0 or step.exhausted():
                return None
            distance = view.dist(i, start)
            if distance >= view.INF:
                return None
            calls -= 1
            ceiling = 7200 if n <= 16 else 4200
            cap = min(ceiling, 2200 + 55 * distance + 350 * min(tries[i], 3))
            table = table_for(reserved, i, offset, hold)
            return table.path(i, start, cap=cap)

        def parking_paths(j, route, probe, hit_time):
            last = len(route) - 1
            indices = (max(0, last - 1), min(last, max(0, hit_time - 2)), last // 2, 0)
            endpoints = set()
            for index in indices:
                pose = route[index]
                if pose not in endpoints:
                    endpoints.add(pose)
                    yield route[:index + 1]

            if last > 2:
                return

            start = poses[j]
            queue = [(start,)]
            seen = {start}
            for prefix in queue:
                if len(queue) >= 48:
                    break
                if len(prefix) == 6:
                    continue
                for candidate in view.neighbours(j, prefix[-1]):
                    if candidate in seen or view.dist(j, candidate) >= view.INF:
                        continue
                    seen.add(candidate)
                    queue.append(prefix + (candidate,))
                    if len(queue) >= 48:
                        break

            nearby = probe[max(0, hit_time - 6):hit_time + 9]

            def parking_score(prefix):
                x, y, _ = prefix[-1]
                separation = min(abs(x - a[0]) + abs(y - a[1]) for a in nearby)
                return -separation, len(prefix), view.dist(j, prefix[-1])

            candidates = [p for p in queue[1:] if p[-1] not in endpoints]
            for prefix in sorted(candidates, key=parking_score)[:7]:
                yield list(prefix)

        def stage(i, j, probe, hit_time):
            nonlocal waypoint_calls
            others = {k: path for k, path in paths.items() if k != j}
            table = table_for(others, j, 0, 0)
            last_move = max((len(path) - 1 for path in others.values()), default=0)

            for prefix in parking_paths(j, paths[j], probe, hit_time):
                if calls < 2 or waypoint_calls <= 0 or step.exhausted():
                    break
                offset = len(prefix) - 1
                if any(
                    not table.step_ok(j, prefix[min(t, offset)], prefix[min(t + 1, offset)], t)
                    for t in range(max(offset, last_move) + 1)
                ):
                    continue

                waypoint_calls -= 1
                reserved = others.copy()
                reserved[j] = prefix
                crossing = find(i, reserved, poses[i])
                if not crossing:
                    continue

                reserved = others.copy()
                reserved[i] = crossing
                onward = find(j, reserved, prefix[-1], offset)
                if onward:
                    paths[i] = crossing
                    paths[j] = prefix[:-1] + onward
                    return True
            return False

        for _ in range(calls):
            missing = [i for i in reachable if i not in paths and tries[i] < 3]
            if not missing or calls <= 0 or step.exhausted():
                break
            i = min(missing, key=lambda j: (
                tries[j],
                distances[j] == 0,
                -(areas[j] * 8 + min(distances[j], 70)),
                (priority[j] + attempt) % n,
            ))
            tries[i] += 1
            direct = find(i, paths, poses[i])
            if direct:
                paths[i] = direct
            else:
                if i not in probes:
                    probes[i] = find(i, {}, poses[i], hold=2)
                probe = probes[i]
                if not probe or calls <= 0:
                    continue

                hits = []
                for j, other in paths.items():
                    if step.exhausted():
                        break
                    hit = first_hit(i, probe, j, other)
                    if hit is not None:
                        hits.append((j, hit, hit >= len(other) - 1))
                if not hits or step.exhausted():
                    continue
                hits.sort(key=lambda hit: (
                    (hit[0], i) not in evictions,
                    not hit[2],
                    hit[1],
                    priority[hit[0]],
                ))
                j, hit_time, _ = hits[0]
                reverse = (j, i) in evictions
                if reverse and waypoint_calls and stage(i, j, probe, hit_time):
                    direct = paths[i]

                if not direct:
                    victims = tuple(k for k, _, _ in hits if (k, i) not in evictions)
                    groups = []
                    if victims:
                        groups.append(victims[:1])
                    if 1 < len(victims) <= max(4, n // 5):
                        groups.append(victims)
                    elif len(victims) > 1:
                        groups.append(victims[:3])

                    for group in groups:
                        if calls <= 0 or step.exhausted():
                            break
                        omitted = set(group)
                        reserved = {k: path for k, path in paths.items() if k not in omitted}
                        reroute = find(i, reserved, poses[i])
                        if reroute:
                            for k in group:
                                del paths[k]
                                evictions.add((i, k))
                            paths[i] = reroute
                            direct = reroute
                            break

                if not direct and not reverse and len(hits) <= 3 and waypoint_calls:
                    stage(i, j, probe, hit_time)

            score = path_merit(paths)
            if score > best_merit:
                best, best_merit = paths.copy(), score
            if len(best) == n:
                break

        return {i: (now, path) for i, path in best.items()}

    if not fixed and now >= memory.get("retry", 0):
        attempt = memory.get("attempt", 0)
        best = routes
        best_merit = merit(best)
        rounds = (3 if n <= 16 else 2) if now == 0 else 1

        for _ in range(rounds):
            if step.exhausted():
                break
            phase = attempt % 6
            last = memory.get("sequence", list(order))
            missed = memory.get("missed", [])
            missed_set = set(missed)
            keep = {}
            if phase in (1, 3):
                sequence = goal_order(last, best, attempt) if stalled else None
                if sequence is None:
                    sequence = repair_order(last, memory.get("finished", {}), missed, attempt)
                    guard = 3 if phase == 1 else 5
                else:
                    guard = 1
            elif phase == 2 and best and (now == 0 or attempt % 12 == 2):
                sequence = last
                keep = best
                guard = 1
            else:
                rng = random.Random(
                    (attempt + 1) * 1000003 + view.width * 1009 + view.height * 31 + n
                )
                jitter = [rng.randrange(42) if attempt else 0 for _ in range(n)]
                sequence = sorted(
                    order,
                    key=lambda i: (
                        phase == 5 and i not in missed_set,
                        distances[i] == 0,
                        -(11 * areas[i] + min(distances[i], 80) + jitter[i]),
                        priority[i],
                    ),
                )
                guard = (2, 3, 2, 5, 6, 2)[phase]

            trial = plan(sequence, keep, guard, attempt)
            attempt += 1
            memory["attempt"] = attempt
            memory["sequence"] = sequence
            memory["missed"] = [i for i in sequence if i not in trial]
            memory["finished"] = {i: route[1][-1] for i, route in trial.items()}

            if len(trial) == n and follow_schedule(trial):
                memory["routes"] = trial
                return
            trial_merit = merit(trial)
            if len(trial) < n and trial_merit >= best_merit:
                best, best_merit = trial, trial_merit

        if not step.exhausted() and (n <= 16 or now >= 6 or len(best) >= n - 4):
            repaired = improve(best, attempt)
            if len(repaired) == n:
                if follow_schedule(repaired):
                    memory["routes"] = repaired
                    return
            elif merit(repaired) > best_merit:
                best = repaired
                memory["prefer_routes_until"] = now + 4

        routes = best
        memory["retry"] = now + (4 if n <= 16 else 6)

    def parked_table(config, skip):
        table = toolbox.new_table()
        for j in order:
            if j != skip:
                table.add_path(j, [config[j]])
        return table

    def safe_prefix():
        for horizon in (7, 4):
            paths = {}
            for i, route in routes.items():
                path = tail(route, horizon + 1)
                if any(p != path[0] for p in path[1:]):
                    paths[i] = path + [path[-1]] * (horizon + 1 - len(path))
            for _ in range(4):
                if len(paths) < 2 or step.exhausted():
                    break
                table = toolbox.new_table()
                for j in order:
                    if j not in paths:
                        table.add_path(j, [poses[j]])
                blocked = [
                    i for i, path in paths.items()
                    if any(not table.step_ok(i, path[t], path[t + 1], t) for t in range(horizon))
                ]
                if blocked:
                    for i in blocked:
                        del paths[i]
                    continue

                gains = [distances[i] - view.dist(i, path[-1]) for i, path in paths.items()]
                if sum(gains) >= max(5, len(paths)):
                    return {
                        i: (now, paths.get(i, [poses[i]]))
                        for i in order
                    }, horizon
                break
        return None

    def passage(focus, probe, horizon):
        route = probe[:horizon + 1]
        crossing = toolbox.new_table()
        crossing.add_path(focus, route)
        config = poses[:]
        moves = []
        best = []
        best_advance = 0
        anchors = []
        park_limit = 4 if n <= 16 else 3

        def parking(j):
            standing = parked_table(config, j)
            start = config[j]
            distance = view.dist(j, start)
            reach = math.ceil(radii[j] + radii[focus]) + 1
            queue = [(start,)]
            seen = {start}
            best_path = None
            best_cost = None
            node_cap = 72 if n <= 16 else 44
            depth_cap = 8 if n <= 16 else 6

            for path in queue:
                a = path[-1]
                travel = len(path) - 1
                if travel:
                    remaining = view.dist(j, a)
                    cost = (3 * travel + max(0, remaining - distance), remaining)
                    if best_cost is None or cost < best_cost:
                        clear = True
                        for t, p in enumerate(route):
                            if abs(a[0] - p[0]) <= reach and abs(a[1] - p[1]) <= reach:
                                if not crossing.step_ok(j, a, a, t):
                                    clear = False
                                    break
                        if clear:
                            best_path, best_cost = list(path), cost

                if travel >= depth_cap or len(queue) >= node_cap:
                    continue
                if best_cost is not None and 3 * (travel + 1) > best_cost[0]:
                    continue
                for b in view.neighbours(j, a):
                    if b in seen or view.dist(j, b) >= view.INF:
                        continue
                    if standing.step_ok(j, a, b, 0):
                        seen.add(b)
                        queue.append(path + (b,))
                        if len(queue) >= node_cap:
                            break
            return best_path

        while not step.exhausted():
            hits = []
            for j in order:
                if j == focus:
                    continue
                hit = first_hit(focus, route, j, [config[j]])
                if hit is not None:
                    hits.append((hit, j))
            hits.sort(key=lambda hit: (hit[0], areas[hit[1]], priority[hit[1]]))

            advance = min(hits[0][0], len(route) - 1) if hits else len(route) - 1
            if advance > best_advance:
                best = moves + [(focus, route[:advance + 1])]
                best_advance = advance
            if not hits or len(moves) >= park_limit:
                break

            anchors = []
            staged = []
            for _, j in hits[:3]:
                path = parking(j)
                if path:
                    staged = [(j, path)]
                    break
                anchors.append(j)

            if not staged and advance < 2 and len(moves) + 2 <= park_limit:
                j = hits[0][1]
                x, y, _ = config[j]
                blocked = {k for _, k in hits}
                helpers = sorted(
                    (k for k in order if k != focus and k not in blocked
                     and abs(config[k][0] - x) + abs(config[k][1] - y) <= 5),
                    key=lambda k: (areas[k], distances[k] == 0, priority[k]),
                )
                for k in helpers[:2]:
                    helper_path = parking(k)
                    if not helper_path:
                        continue
                    config[k] = helper_path[-1]
                    blocker_path = parking(j)
                    config[k] = helper_path[0]
                    if blocker_path:
                        staged = [(k, helper_path), (j, blocker_path)]
                        break

            if not staged:
                break
            for j, path in staged:
                config[j] = path[-1]
                moves.append((j, path))

        return best, anchors

    def escape(round_number):
        horizon = 15 if n <= 16 else 10
        cooldowns = memory.setdefault("focus_cooldowns", {})
        candidates = [
            i for i in order
            if 0 < distances[i] < view.INF
        ]
        candidates.sort(key=lambda i: (
            i != continuation,
            now < cooldowns.get(i, 0),
            i in routes,
            -(6 * areas[i] + min(distances[i], 45)) if round_number % 3 != 2 else distances[i],
            priority[i],
        ))

        for i in candidates[:3 if n <= 16 else 2]:
            if step.exhausted():
                break
            cap = min(4200, 1100 + 45 * distances[i])
            table = toolbox.new_table()
            probe = table.path(i, poses[i], cap=cap)
            if not probe:
                cooldowns[i] = now + 18
                continue

            moves, anchors = passage(i, probe, horizon)

            def value(candidate):
                if not candidate:
                    return (False, -view.INF, 0)
                end_dist = view.dist(i, candidate[-1][1][-1])
                gain = distances[i] - end_dist
                parking_cost = sum(len(path) - 1 + 2 * (distances[j] == 0)
                                   for j, path in candidate[:-1])
                return end_dist == 0, 4 * gain - parking_cost, gain

            if value(moves)[2] < min(5, distances[i]) and not step.exhausted():
                table = parked_table(poses, i)
                detour = table.path(i, poses[i], cap=cap)
                if detour:
                    alternative = [(i, detour[:horizon + 1])]
                    if value(alternative) > value(moves):
                        moves = alternative

            if anchors and value(moves)[2] < min(3, distances[i]) and not step.exhausted():
                table = toolbox.new_table()
                for j in anchors:
                    table.add_path(j, [poses[j]])
                detour = table.path(i, poses[i], cap=cap)
                if detour:
                    alternative, _ = passage(i, detour, horizon)
                    if value(alternative) > value(moves):
                        moves = alternative

            reached, score, gain = value(moves)
            if not reached and (gain < min(2, distances[i]) or score <= 0):
                cooldowns[i] = now + 18
                continue

            current = poses[:]
            paths = [[pose] for pose in poses]
            for j, path in moves:
                for pose in path[1:]:
                    current[j] = pose
                    for k in order:
                        paths[k].append(current[k])
            return {k: (now, paths[k]) for k in order}, len(paths[i]) - 1, i
        return None

    if not fixed and not step.exhausted() and (
        continuation is not None or (stalled and now >= memory.get("escape_retry", 0))
    ):
        round_number = memory.get("escape_round", 0)
        memory["escape_round"] = round_number + 1
        memory["escape_retry"] = now + (9 if n <= 16 else 13)
        candidate = safe_prefix() if continuation is None and round_number % 2 == 0 else None
        if candidate is None:
            recovered = escape(round_number)
            if recovered is not None:
                schedule, length, focus = recovered
                chunks_left = 1 if n <= 16 and continuation is None else 0
                candidate = schedule, length
            else:
                focus, chunks_left = None, 0
        else:
            focus, chunks_left = None, 0

        if candidate is not None:
            schedule, length = candidate
            if follow_schedule(schedule):
                memory["maneuver"] = (now + length, schedule, focus, chunks_left)
                memory["routes"] = {}
                memory["retry"] = now
                return

    memory["routes"] = routes
    targets = {i: next_pose(route) for i, route in routes.items()}
    prefer_routes = now < memory.get("prefer_routes_until", 0)

    forecast = None
    if 0 < len(routes) < n and not step.exhausted():
        forecast = toolbox.new_table()
        for i, route in routes.items():
            forecast.add_path(i, tail(route, 3))

    option_cache = {}
    ranked_cache = {}

    def options_for(i):
        if i not in option_cache:
            option_cache[i] = step.options(i)
        return option_cache[i]

    def ranked_options(i, inherited):
        key = (i, inherited)
        if key in ranked_cache:
            return ranked_cache[key]

        options = options_for(i)
        here = poses[i]
        recent = history[i]
        repeats = max(0, recent.count(here) - 2)
        previous = next((pose for pose in reversed(recent) if pose != here), None)
        preferred = targets.get(i)
        old_turn = pending_turns.get(i)
        turn = old_turn[1] if old_turn is not None and old_turn[0] == here else None

        def cost(k):
            option = options[k]
            pose = option["pose"]
            waiting = option["wait"]
            score = 10 * option["dist"] + min(6, 2 * option["blockers"])
            if waiting and distances[i] == 0:
                score -= 16
            else:
                score += (2 + min(repeats, 7)) * recent.count(pose)
                if waiting:
                    score += 3 + 2 * min(repeats, 8)
                elif pose == previous:
                    score += 5
            if pose == preferred:
                score -= 13 if waiting else 30
                if prefer_routes:
                    score -= 14
            if pose == turn and not inherited:
                score -= 34
            if forecast is not None and i not in routes:
                if not forecast.step_ok(i, here, pose, 0):
                    score += 18
                elif not forecast.step_ok(i, pose, pose, 1):
                    score += 12
            return score

        ranked = sorted(step.rank(i, options), key=cost)
        ranked_cache[key] = [options[k] for k in ranked]
        return ranked_cache[key]

    def extend(blockers, rest):
        pending = [j for j in blockers if step.assigned(j) is None]
        if len(pending) > 1:
            pending.sort(key=lambda j: (len(options_for(j)), -areas[j], priority[j]))
        return tuple(pending) + rest

    def resolve(pending):
        for k, j in enumerate(pending):
            if step.assigned(j) is None:
                if step.exhausted():
                    return False
                return choose(j, True, pending[k + 1:])
        return True

    def choose(i, inherited, rest):
        for option in ranked_options(i, inherited):
            if step.exhausted():
                return False
            if inherited and option["wait"]:
                continue

            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if (blockers or rest) and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if resolve(extend(blockers, rest)):
                    return True
                step.undo(mark)
                continue

            if inherited or not option["turn"] or step.exhausted():
                continue
            if pose != targets.get(i) and option["dist"] >= distances[i]:
                continue
            if not step.sweepers(i, pose):
                continue

            mark = step.mark()
            blockers = step.clear(i, pose)
            if blockers is not None and resolve(extend(blockers, rest)):
                cleared_turns[i] = (poses[i], pose)
                return True
            step.undo(mark)
        return False

    if fixed:
        mark = step.mark()
        pending = tuple(j for i in fixed for j in step.blockers_of(i))
        if not resolve(pending):
            step.undo(mark)
            return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is None:
            choose(i, False, ())
