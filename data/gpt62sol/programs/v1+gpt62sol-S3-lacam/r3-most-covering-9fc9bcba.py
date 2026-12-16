import heapq
import random


routes = {}
prefixes = {}
endpoints = {}
memory = {
    "areas": None,
    "crowded": False,
    "goal_cells": None,
    "seen": set(),
    "round": 0,
    "calls": 0,
    "next_probe": 2048,
    "probes": 0,
    "recoveries": 0,
    "partial": None,
}


def generate(order, step, view) -> None:
    agents = range(step.n_agents)
    fixed = tuple(step.constrained())
    if memory["areas"] is None:
        memory["areas"] = tuple(view.agents[i]["area"] for i in agents)
        large = sum(area > 1 for area in memory["areas"])
        memory["crowded"] = len(agents) >= 18 and 4 <= large <= len(agents) - 4
    areas = memory["areas"]
    crowded = memory["crowded"]

    def plan_from(joint, round_number, probe, carried):
        distances = tuple(view.dist(i, joint[i]) for i in agents)
        if not any(distances) or any(d >= view.INF for d in distances):
            return

        toolbox = view.toolbox
        priority_index = {i: k for k, i in enumerate(order)}
        tie = tuple(priority_index.get(i, len(agents) + i) for i in agents)
        large_first = sorted(
            agents, key=lambda i: (distances[i] == 0, -areas[i], -distances[i], tie[i])
        )
        long_first = sorted(
            agents, key=lambda i: (distances[i] == 0, -distances[i], -areas[i], tie[i])
        )
        short_first = sorted(
            agents, key=lambda i: (distances[i] == 0, -areas[i], distances[i], tie[i])
        )

        registered = {}
        owners = []
        poses = []
        single_tables = {}
        collision_times = {}

        def register(i, path):
            path = tuple(path)
            key = (i, path)
            token = registered.get(key)
            if token is None:
                token = len(poses)
                registered[key] = token
                owners.append(i)
                poses.append(path)
            return token

        def add(table, token):
            table.add_path(owners[token], poses[token])

        def find(i, kept, cap, waiting=(), hold=0):
            table = toolbox.new_table()
            for token in kept:
                add(table, token)
            if hold:
                for j in waiting:
                    table.hold(j, joint[j], hold)
            path = table.path(i, joint[i], cap)
            return None if path is None else register(i, path)

        def first_conflict(a, b):
            if a > b:
                a, b = b, a
            key = (a, b)
            cached = collision_times.get(key)
            if cached is not None:
                return cached

            table = single_tables.get(b)
            if table is None:
                table = toolbox.new_table()
                add(table, b)
                single_tables[b] = table

            path = poses[a]
            last = len(path) - 1
            for t in range(max(last, len(poses[b]) - 1)):
                if not table.step_ok(
                    owners[a], path[min(t, last)], path[min(t + 1, last)], t
                ):
                    collision_times[key] = t
                    return t
            collision_times[key] = -1
            return -1

        def remember(paths):
            ordered = [poses[paths[i]] for i in agents]
            frames = []
            for t in range(max(map(len, ordered))):
                frame = tuple(path[min(t, len(path) - 1)] for path in ordered)
                if not frames or frame != frames[-1]:
                    frames.append(frame)
            if len(routes) + len(frames) > 4096:
                routes.clear()

            goals = [view.agents[i]["goal"] for i in agents]
            unsettled = [False] * len(agents)
            active = 0
            cost = 0
            end = len(frames) - 1
            for t in range(end - 1, -1, -1):
                for i in agents:
                    if unsettled[i]:
                        continue
                    x, y, h = frames[t][i]
                    gx, gy, gh = goals[i]
                    if x != gx or y != gy or (gh is not None and h != gh):
                        unsettled[i] = True
                        active += 1
                cost += active
                score = (cost, end - t)
                previous = routes.get(frames[t])
                if previous is None or score < previous[0]:
                    routes[frames[t]] = (score, frames[t + 1])

        strategies = (
            (large_first, 4, 5000, 4),
            (long_first, 2, 8000, 3),
            (short_first, 6, 6000, 3),
        )
        if probe:
            rng = random.Random(hash((joint, round_number)))
            jitter = tuple(rng.random() for i in agents)
            mixed = sorted(
                agents,
                key=lambda i: (
                    distances[i] == 0,
                    -(4 * areas[i] + distances[i] / 6 + 24 * jitter[i]),
                    tie[i],
                ),
            )
            strategies = ((mixed, (0, 2, 5)[round_number % 3], 7500, 4),)
        elif round_number:
            base, hold, cap, _ = strategies[(round_number - 1) % len(strategies)]
            strategies = ((base, hold, cap, 3),)

        best_paths = {}
        best_score = (-1, -1)
        seeds = {}

        def record(paths):
            nonlocal best_paths, best_score
            score = (sum(distances[i] > 0 for i in paths), len(paths))
            if score > best_score:
                best_score = score
                best_paths = paths.copy()
            return score

        def save_seed(paths, pending):
            if not paths:
                return
            score = record(paths)
            previous = seeds.get(pending[0])
            if previous is None or score > previous[0]:
                seeds[pending[0]] = (score, paths, tuple(pending))

        if carried:
            paths = {i: register(i, path) for i, path in carried.items()}
            pending = [i for i in large_first if i not in paths]
            table = toolbox.new_table()
            for token in paths.values():
                add(table, token)
            for k, i in enumerate(pending):
                path = table.path(i, joint[i], 6500)
                if path is None:
                    save_seed(paths, pending[k:])
                    break
                paths[i] = register(i, path)
                add(table, paths[i])
            else:
                remember(paths)
                return

        for base, hold, cap, attempts in strategies:
            priority = base
            tried = set()
            for _ in range(attempts):
                key = tuple(priority)
                if key in tried:
                    break
                tried.add(key)
                paths = {}
                table = toolbox.new_table()
                for k, i in enumerate(priority):
                    if hold:
                        if k:
                            table = toolbox.new_table()
                        for token in paths.values():
                            add(table, token)
                        for j in priority[k + 1:]:
                            table.hold(j, joint[j], hold + int(areas[j] > 1))
                    path = table.path(i, joint[i], cap)
                    if path is None:
                        break
                    paths[i] = register(i, path)
                    if not hold:
                        add(table, paths[i])
                else:
                    remember(paths)
                    return

                save_seed(paths, priority[k:])
                priority = [i] + [j for j in priority if j != i]

        def repair(initial, pending, hold, cap):
            paths = initial.copy()
            recent = {}
            repairs = {}
            for iteration in range(min(24, 8 + 2 * len(pending))):
                i, waiting = pending[0], pending[1:]
                token = find(i, paths.values(), cap, waiting, hold)
                if token is None:
                    if not paths or repairs.get(i, 0) >= 3:
                        break
                    repairs[i] = repairs.get(i, 0) + 1
                    protected = sorted(paths, key=lambda j: -recent.get(j, 0))
                    token = find(i, (), cap, waiting, hold)
                    if token is None:
                        break

                    low, high = 0, len(protected)
                    while high - low > 1:
                        mid = (low + high) // 2
                        trial = find(i, (paths[j] for j in protected[:mid]), cap, waiting, hold)
                        if trial is None:
                            high = mid
                        else:
                            low, token = mid, trial

                    removed = tuple(
                        j for j in protected[low:] if first_conflict(token, paths[j]) >= 0
                    )
                    for j in removed:
                        del paths[j]
                    waiting = removed + waiting
                    recent[i] = iteration + 1

                paths[i] = token
                pending = waiting
                if not pending:
                    return paths
                record(paths)
            return None

        candidates = sorted(seeds.values(), key=lambda seed: seed[0], reverse=True)
        seed_count = 2 if round_number == 0 or probe else 1
        for k, (_, paths, pending) in enumerate(candidates[:seed_count]):
            hold = 0 if probe or k else 2
            cap = 6500 if round_number == 0 or probe else 4500
            repaired = repair(paths, pending, hold, cap)
            if repaired is not None:
                remember(repaired)
                return

        def search_repairs(budget, limit, cap):
            frontier = []
            seen = set()
            solo = {}
            pressure = {}
            failures = {}
            serial = 0

            def request(i, kept):
                nonlocal budget
                if budget == 0:
                    return None
                budget -= 1
                return find(i, kept, cap)

            def offer(paths, pending, depth):
                nonlocal serial
                if not pending:
                    remember(paths)
                    return True

                key = (pending[0], tuple(sorted(paths.values())))
                if key in seen:
                    return False
                seen.add(key)
                record(paths)
                cost = sum(len(poses[token]) - 1 for token in paths.values())
                serial += 1
                heapq.heappush(
                    frontier,
                    (6 * len(pending) + depth, len(pending), cost, serial,
                     depth, paths, pending),
                )
                return False

            for _, paths, pending in candidates[:6]:
                offer(paths, pending, 0)
            offer(best_paths, tuple(i for i in large_first if i not in best_paths), 0)

            for _ in range(limit):
                if not frontier or not budget:
                    break
                _, _, _, _, depth, paths, pending = heapq.heappop(frontier)
                i, waiting = pending[0], pending[1:]
                token = request(i, paths.values())
                if token is not None:
                    trial = paths.copy()
                    trial[i] = token
                    if offer(trial, waiting, depth + 1):
                        return True
                    continue

                failures[i] = failures.get(i, 0) + 1
                if waiting and depth < 6:
                    offer(paths, waiting + (i,), depth + 2)

                if i not in solo:
                    solo[i] = request(i, ())
                reference = solo[i]
                if reference is None:
                    continue

                hits = tuple(j for j in paths if first_conflict(reference, paths[j]) >= 0)
                for j in hits:
                    pressure[j] = pressure.get(j, 0) + 1

                def insert(token, removed):
                    trial = paths.copy()
                    for j in removed:
                        del trial[j]
                    trial[i] = token
                    displaced = tuple(sorted(
                        removed, key=lambda j: (-failures.get(j, 0), -areas[j], tie[j])
                    ))
                    return offer(trial, displaced + waiting, depth + 1)

                if insert(reference, hits):
                    return True

                anchors = sorted(hits, key=lambda j: (-pressure[j], -areas[j], tie[j]))
                if len(hits) > 1:
                    for j in anchors[:2]:
                        trial = request(i, (paths[k] for k in paths if k != j))
                        if trial is not None and insert(trial, (j,)):
                            return True

                for j in anchors[:2]:
                    trial = request(i, (paths[j],))
                    if trial is None:
                        continue
                    removed = tuple(
                        k for k in paths if k != j and first_conflict(trial, paths[k]) >= 0
                    )
                    if insert(trial, removed):
                        return True
            return False

        if best_paths and (probe or round_number in (0, 1, 4, 12)):
            if round_number == 0:
                budget, limit, cap = min(300, 84 + 8 * len(agents)), 115, 11000
            elif probe:
                budget, limit, cap = min(180, 48 + 4 * len(agents)), 70, 10000
            else:
                budget, limit, cap = 64, 30, 8500
            if search_repairs(budget, limit, cap):
                return

        def reroute_conflicts():
            remaining = len(agents) + min(64, 24 + 2 * len(agents))
            requests = {}
            frontier = []
            seen = set()
            serial = 0
            best_prefix = None
            prefix_score = (0, 0, 0)

            def request(i, kept):
                nonlocal remaining
                key = (i, tuple(sorted(kept)))
                if key not in requests:
                    if not remaining:
                        return None
                    remaining -= 1
                    requests[key] = find(i, key[1], 7500)
                return requests[key]

            def offer(paths, pairs, depth):
                nonlocal serial, best_prefix, prefix_score
                if paths in seen:
                    return
                seen.add(paths)
                earliest = min(pairs.values())
                cost = sum(len(poses[token]) - 1 for token in paths)
                safe = min(earliest, 24)
                score = (safe, -len(pairs), -cost)
                if score > prefix_score:
                    best_prefix = (paths, pairs, safe)
                    prefix_score = score
                serial += 1
                rank = (3 * len(pairs) + depth, -earliest, cost)
                heapq.heappush(frontier, (rank, serial, depth, paths, pairs))

            initial = tuple(
                best_paths[i] if i in best_paths else request(i, ()) for i in agents
            )
            if None in initial:
                return None, None

            pairs = {}
            for i in agents:
                for j in range(i + 1, len(agents)):
                    if i in best_paths and j in best_paths:
                        continue
                    t = first_conflict(initial[i], initial[j])
                    if t >= 0:
                        pairs[i, j] = t
            if not pairs:
                return dict(enumerate(initial)), None
            offer(initial, pairs, 0)

            for _ in range(28 if probe else 20):
                if not frontier or not remaining:
                    break
                _, _, depth, paths, pairs = heapq.heappop(frontier)
                adjacent = [set() for i in agents]
                for i, j in pairs:
                    adjacent[i].add(j)
                    adjacent[j].add(i)

                def degree(pair):
                    return len(adjacent[pair[0]]) + len(adjacent[pair[1]])

                earliest = min(pairs, key=lambda pair: (pairs[pair], -degree(pair), pair))
                busiest = min(pairs, key=lambda pair: (-degree(pair), pairs[pair], pair))
                for pair in dict.fromkeys((earliest, busiest)):
                    t = pairs[pair]
                    ends = sorted(pair, key=lambda i: (
                        t < len(poses[paths[i]]) - 1, -len(adjacent[i]), tie[i]
                    ))
                    for i, anchor in (ends, ends[::-1]):
                        protected = [anchor]
                        priority = sorted(
                            (j for j in agents if j != i and j != anchor),
                            key=lambda j: (
                                j not in adjacent[i], len(adjacent[j]), -areas[j], tie[j]
                            ),
                        )
                        for j in priority:
                            if adjacent[j].isdisjoint(protected):
                                protected.append(j)

                        full = tuple(protected)
                        core = tuple(j for j in full if j in adjacent[i])
                        for kept in dict.fromkeys((full, core, (anchor,))):
                            if not remaining:
                                break
                            token = request(i, (paths[j] for j in kept))
                            if token is None or token == paths[i]:
                                continue

                            pending = {
                                pair: t for pair, t in pairs.items() if i not in pair
                            }
                            for j in agents:
                                if j == i:
                                    continue
                                collision = first_conflict(token, paths[j])
                                if collision >= 0:
                                    pending[min(i, j), max(i, j)] = collision

                            updated = list(paths)
                            updated[i] = token
                            if not pending:
                                return dict(enumerate(updated)), None
                            offer(tuple(updated), pending, depth + 1)
                            if len(pending) < len(pairs):
                                break
            return None, best_prefix

        full_prefix = None
        near_complete = len(agents) - len(best_paths) <= max(3, len(agents) // 4)
        if best_paths and (probe or (
            near_complete and (carried or round_number in (0, 4, 12))
        )):
            solved, full_prefix = reroute_conflicts()
            if solved is not None:
                remember(solved)
                return

        def crossing_order():
            cells = memory["goal_cells"]
            if cells is None:
                cells = {}
                for i in agents:
                    gx, gy, gh = view.agents[i]["goal"]
                    headings = range(4) if gh is None else (gh,)
                    counts = {}
                    fits = 0
                    for h in headings:
                        pose = (gx, gy, h)
                        if view.fits(i, pose) and view.dist(i, pose) == 0:
                            fits += 1
                            for cell in view.cells(i, pose):
                                counts[cell] = counts.get(cell, 0) + 1
                    for cell, count in counts.items():
                        cells.setdefault(cell, []).append((i, 1 + 3 * count // fits))
                memory["goal_cells"] = cells

            pressure = [0] * len(agents)
            for i in agents:
                pose = joint[i]
                hits = {}
                for t in range(1, min(distances[i], 72) + 1):
                    remaining = distances[i] - t
                    next_pose = next(
                        (p for p in view.neighbours(i, pose) if view.dist(i, p) == remaining),
                        None,
                    )
                    if next_pose is None:
                        break
                    pose = next_pose
                    for cell in view.cells(i, pose):
                        for j, weight in cells.get(cell, ()):
                            if i != j and distances[j] <= t + 3:
                                hits[j] = max(hits.get(j, 0), weight)
                for j, weight in hits.items():
                    weight *= 2 if areas[i] > 1 else 1
                    pressure[i] += weight
                    pressure[j] -= weight
            return sorted(agents, key=lambda i: (
                distances[i] == 0, -(4 * areas[i] + distances[i] // 8 + pressure[i]), tie[i]
            ))

        def recover_prefix(try_crossing):
            selected = None
            selected_score = None

            def consider(paths, horizon, tails, verified=False):
                nonlocal selected, selected_score
                if not paths or (selected_score is not None and selected_score[0]):
                    return
                last = {i: len(poses[token]) - 1 for i, token in paths.items()}
                horizon = min(horizon, max(last.values()))

                if not verified:
                    table = toolbox.new_table()
                    for j in agents:
                        if j not in paths:
                            table.hold(j, joint[j], horizon + 1)
                    for i, token in paths.items():
                        path = poses[token]
                        end = last[i]
                        for t in range(horizon):
                            if not table.step_ok(i, path[min(t, end)], path[min(t + 1, end)], t):
                                horizon = t
                                break
                        if not horizon:
                            return

                frames = [joint]
                visited = {joint}
                for t in range(1, horizon + 1):
                    frame = list(joint)
                    for i, token in paths.items():
                        frame[i] = poses[token][min(t, last[i])]
                    frame = tuple(frame)
                    if frame == frames[-1]:
                        continue
                    if frame in visited:
                        break
                    if frame in routes:
                        selected = (frames + [frame], t, tails)
                        selected_score = (True, 0, 0, 0, 0)
                        return
                    if frame in prefixes:
                        break
                    frames.append(frame)
                    visited.add(frame)
                    if frame in endpoints:
                        continue

                    gain = 0
                    large_gain = 0
                    settled = 0
                    for i in paths:
                        if frame[i] == joint[i]:
                            continue
                        distance = view.dist(i, frame[i])
                        change = distances[i] - distance
                        gain += change
                        if areas[i] > 1:
                            large_gain += change
                        settled += int(distance == 0) - int(distances[i] == 0)
                    if gain <= 0:
                        continue
                    score = (False, 2 * gain + large_gain + 2 * settled, gain, len(tails), -t)
                    if selected_score is None or score > selected_score:
                        selected = (frames.copy(), t, tails)
                        selected_score = score

            consider(best_paths, 10, best_paths)
            for _, paths, _ in candidates[:2]:
                if paths != best_paths:
                    consider(paths, 10, paths)

            if full_prefix is not None:
                paths, pairs, horizon = full_prefix
                chosen = {}
                for i in large_first:
                    if all((min(i, j), max(i, j)) not in pairs for j in chosen):
                        chosen[i] = paths[i]
                consider(dict(enumerate(paths)), horizon, chosen, True)

            if try_crossing and (selected_score is None or not selected_score[0]):
                priority = crossing_order()
                for horizon in (8, 10):
                    paths = {}
                    missing = []
                    for i in priority:
                        waiting = (j for j in agents if j != i and j not in paths)
                        token = find(i, paths.values(), 4200, waiting, horizon + 1)
                        if token is None:
                            missing.append(i)
                        else:
                            paths[i] = token
                    if not missing:
                        remember(paths)
                        return True
                    consider(paths, horizon, paths, True)
                    if selected_score is not None and selected_score[0]:
                        break
                    missed = set(missing)
                    priority = missing + [i for i in priority if i not in missed]

            if selected is not None:
                frames, t, tails = selected
                if len(prefixes) + len(frames) > 4096:
                    prefixes.clear()
                    endpoints.clear()
                end = frames[-1]
                if end not in routes:
                    endpoints[end] = {
                        i: poses[token][min(t, len(poses[token]) - 1):]
                        for i, token in tails.items()
                    }
                for a, b in zip(frames, frames[1:]):
                    prefixes[a] = b
            return False

        try_crossing = crowded and (carried or probe or round_number in (0, 1, 4, 12))
        if (
            joint not in prefixes
            and (try_crossing or full_prefix is not None)
            and memory["recoveries"] < min(24, 5 + len(agents) // 2)
        ):
            memory["recoveries"] += 1
            if recover_prefix(try_crossing):
                return

        if best_paths:
            memory["partial"] = (step.time, {i: poses[token] for i, token in best_paths.items()})

    memory["calls"] += 1
    probe = memory["calls"] == memory["next_probe"]
    if probe:
        memory["probes"] += 1
        count = memory["probes"]
        if count < 7:
            memory["next_probe"] = memory["calls"] + (2048 << count)
        elif crowded and count < 18:
            memory["next_probe"] = memory["calls"] + 262144
        else:
            memory["next_probe"] = 0

    guide = None
    if routes or prefixes or endpoints or not fixed or probe:
        joint = tuple(step.pose(i) for i in agents)
        entry = routes.get(joint)
        prefix = prefixes.get(joint)
        if entry is None and (probe or (prefix is None and (not fixed or joint in endpoints))):
            seen = memory["seen"]
            fresh = not fixed and joint not in seen
            if fresh:
                seen.add(joint)
            round_number = memory["round"]
            interval = 1 if round_number == 0 else min(24, 5 + round_number)
            carried = endpoints.pop(joint, None)
            if carried or probe or (fresh and len(seen) >= interval):
                seen.clear()
                seen.add(joint)
                memory["round"] = round_number + 1
                plan_from(joint, round_number, probe, carried)
                entry = routes.get(joint)
                prefix = prefixes.get(joint)
        guide = entry[1] if entry is not None else prefix

    if guide is not None and all(step.assigned(i) == guide[i] for i in fixed):
        def follow(i):
            if step.assigned(i) is not None:
                return True
            if step.exhausted():
                return False
            ok, blockers = step.check(i, guide[i])
            if not ok:
                return False
            step.assign(i, guide[i])
            return all(follow(j) for j in blockers)

        mark = step.mark()
        if (
            all(follow(j) for i in fixed for j in step.blockers_of(i))
            and all(follow(i) for i in order)
        ):
            return
        step.undo(mark)

    partial = memory["partial"]
    partial_t = step.time - partial[0] if partial is not None else -1
    ranked_options = {}
    preferred = {}

    def ranked(i):
        if i in ranked_options:
            return ranked_options[i]

        hint = None
        if guide is not None:
            hint = guide[i]
        elif partial_t >= 0:
            path = partial[1].get(i)
            if path is not None and partial_t + 1 < len(path) and path[partial_t] == step.pose(i):
                hint = path[partial_t + 1]

        options = step.options(i)
        choices = [options[k] for k in step.rank(i, options)]
        ranked_options[i] = choices
        preferred[i] = hint
        if hint is not None:
            for k, option in enumerate(choices):
                if option["pose"] == hint:
                    choices.insert(0, choices.pop(k))
                    break
        return choices

    def blocker_order(blockers):
        blockers = tuple(blockers)
        if len(blockers) <= 1:
            return blockers
        return tuple(sorted(blockers, key=lambda i: (len(ranked(i)), -areas[i], i)))

    def push(pending):
        for k, i in enumerate(pending):
            if step.assigned(i) is None:
                if step.exhausted():
                    return False
                return choose(i, pending[k + 1:], False)
        return True

    def choose(i, pending, root, allow_wait=True):
        for option in ranked(i):
            if not root and step.exhausted():
                return False
            if option["wait"] and (not root or not allow_wait):
                continue

            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if blockers and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if push(blocker_order(blockers) + pending):
                    return True
                step.undo(mark)
            elif root and option["turn"] and not step.exhausted():
                if allow_wait and pose != preferred[i] and option["dist"] >= step.state(i)["dist"]:
                    continue
                if step.sweepers(i, pose):
                    mark = step.mark()
                    cleared = step.clear(i, pose)
                    if cleared is not None and push(blocker_order(cleared)):
                        return True
                    step.undo(mark)
        return False

    def complete():
        for i in order:
            if step.assigned(i) is None and not choose(i, (), True):
                return False
        return True

    mark = step.mark()
    if fixed:
        forced = {j for i in fixed for j in step.blockers_of(i)}
        if not push(blocker_order(forced)) or not complete():
            step.undo(mark)
        return

    completed = complete()
    if completed and (step.exhausted() or any(step.assigned(i) != step.pose(i) for i in order)):
        return
    step.undo(mark)

    attempts = 0
    for i in order:
        if step.exhausted() or attempts == 3:
            break
        if step.state(i)["at_goal"]:
            continue
        attempts += 1
        if choose(i, (), True, False) and complete():
            return
        step.undo(mark)
