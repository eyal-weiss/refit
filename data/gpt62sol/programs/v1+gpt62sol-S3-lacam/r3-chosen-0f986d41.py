import heapq
import random


routes = {}
prefixes = {}
prefix_ends = {}
planning = {
    "areas": None,
    "crowded": False,
    "goal_cells": None,
    "seen": set(),
    "round": 0,
    "partial": None,
    "calls": 0,
    "next_probe": 4096,
    "probes": 0,
    "recoveries": 0,
}


def generate(order, step, view):
    agents = range(step.n_agents)
    fixed = tuple(step.constrained())
    if planning["areas"] is None:
        areas = tuple(view.agents[i]["area"] for i in agents)
        planning["areas"] = areas
        large = sum(area > 1 for area in areas)
        planning["crowded"] = len(agents) >= 18 and 4 <= large <= len(agents) - 4
    areas = planning["areas"]
    crowded = planning["crowded"]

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

        def remember(paths):
            if len(routes) >= 4096:
                routes.clear()

            ordered = [paths[i] for i in agents]
            frames = []
            for t in range(max(map(len, ordered))):
                frame = tuple(path[min(t, len(path) - 1)] for path in ordered)
                if not frames or frame != frames[-1]:
                    frames.append(frame)

            goals = [view.agents[i]["goal"] for i in agents]
            unsettled = [False] * len(agents)
            active = 0
            cost = 0
            end = len(frames) - 1
            for t in range(end - 1, -1, -1):
                for i, (x, y, h) in enumerate(frames[t]):
                    if unsettled[i]:
                        continue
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
        single_tables = {}

        def record(paths):
            nonlocal best_paths, best_score
            score = (sum(distances[i] > 0 for i in paths), len(paths))
            if score > best_score:
                best_score = score
                best_paths = paths.copy()
            return score

        def save_seed(paths, pending):
            score = record(paths)
            previous = seeds.get(pending[0])
            if paths and (previous is None or score > previous[0]):
                seeds[pending[0]] = (score, paths, pending)

        def conflicts(i, path, j, other):
            entry = single_tables.get(j)
            if entry is None or entry[0] is not other:
                table = toolbox.new_table()
                table.add_path(j, other)
                single_tables[j] = (other, table)
            else:
                table = entry[1]

            last = len(path) - 1
            end = max(last, len(other) - 1)
            if not table.step_ok(i, path[-1], path[-1], end):
                return True
            for t in range(end):
                if not table.step_ok(i, path[min(t, last)], path[min(t + 1, last)], t):
                    return True
            return False

        if carried:
            paths = carried.copy()
            pending = [i for i in large_first if i not in paths]
            table = toolbox.new_table()
            for j, path in paths.items():
                table.add_path(j, path)
            for k, i in enumerate(pending):
                path = table.path(i, joint[i], 6500)
                if path is None:
                    save_seed(paths, pending[k:])
                    break
                table.add_path(i, path)
                paths[i] = path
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
                if not hold:
                    table = toolbox.new_table()
                for k, i in enumerate(priority):
                    if hold:
                        table = toolbox.new_table()
                        for j, path in paths.items():
                            table.add_path(j, path)
                        for j in priority[k + 1:]:
                            table.hold(j, joint[j], hold + int(areas[j] > 1))
                    path = table.path(i, joint[i], cap)
                    if path is None:
                        break
                    paths[i] = path
                    if not hold:
                        table.add_path(i, path)
                else:
                    remember(paths)
                    return

                save_seed(paths, priority[k:])
                priority = [i] + [j for j in priority if j != i]

        def repair(initial, pending, hold, cap, limit):
            paths = initial.copy()
            recent = {}
            repairs = {}

            def find(i, kept, waiting):
                table = toolbox.new_table()
                for j in kept:
                    table.add_path(j, paths[j])
                if hold:
                    for j in waiting:
                        table.hold(j, joint[j], hold)
                return table.path(i, joint[i], cap)

            for iteration in range(limit):
                i = pending[0]
                waiting = pending[1:]
                path = find(i, paths, waiting)
                if path is None:
                    if not paths or repairs.get(i, 0) >= 3:
                        break
                    repairs[i] = repairs.get(i, 0) + 1
                    protected = sorted(paths, key=lambda j: -recent.get(j, 0))
                    path = find(i, (), waiting)
                    if path is None:
                        break
                    low, high = 0, len(protected)
                    while high - low > 1:
                        mid = (low + high) // 2
                        trial = find(i, protected[:mid], waiting)
                        if trial is None:
                            high = mid
                        else:
                            low, path = mid, trial

                    removed = [
                        j for j in protected[low:] if conflicts(i, path, j, paths[j])
                    ]
                    for j in removed:
                        del paths[j]
                    waiting = removed + waiting
                    recent[i] = iteration + 1

                paths[i] = path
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
            repaired = repair(paths, pending, hold, cap, min(24, 8 + 2 * len(pending)))
            if repaired is not None:
                remember(repaired)
                return

        def search_repairs(budget, limit, cap):
            frontier = []
            seen = set()
            solo = {}
            pressure = {}
            failures = {}
            sequence = 0

            def find(i, paths, kept):
                nonlocal budget
                if budget == 0:
                    return None
                budget -= 1
                table = toolbox.new_table()
                for j in kept:
                    table.add_path(j, paths[j])
                return table.path(i, joint[i], cap)

            def enqueue(paths, pending, depth):
                nonlocal sequence
                if not pending:
                    remember(paths)
                    return True

                key = (pending[0], tuple((j, tuple(paths[j])) for j in sorted(paths)))
                if key in seen:
                    return False
                seen.add(key)
                record(paths)
                cost = sum(len(path) - 1 for path in paths.values())
                sequence += 1
                heapq.heappush(
                    frontier,
                    (6 * len(pending) + depth, len(pending), cost, sequence,
                     depth, paths, pending),
                )
                return False

            for _, paths, pending in candidates[:6]:
                enqueue(paths, tuple(pending), 0)
            pending = tuple(i for i in large_first if i not in best_paths)
            enqueue(best_paths, pending, 0)

            for _ in range(limit):
                if not frontier or budget == 0:
                    break
                _, _, _, _, depth, paths, pending = heapq.heappop(frontier)
                i, waiting = pending[0], pending[1:]
                path = find(i, paths, paths)
                if path is not None:
                    updated = paths.copy()
                    updated[i] = path
                    if enqueue(updated, waiting, depth + 1):
                        return True
                    continue

                failures[i] = failures.get(i, 0) + 1
                if waiting and depth < 6:
                    enqueue(paths, waiting + (i,), depth + 2)

                if i not in solo:
                    solo[i] = find(i, paths, ())
                reference = solo[i]
                if reference is None:
                    continue

                hits = tuple(j for j in paths if conflicts(i, reference, j, paths[j]))
                for j in hits:
                    pressure[j] = pressure.get(j, 0) + 1

                def insert(route, removed):
                    updated = paths.copy()
                    for j in removed:
                        del updated[j]
                    updated[i] = route
                    displaced = tuple(sorted(
                        removed,
                        key=lambda j: (-failures.get(j, 0), -areas[j], tie[j]),
                    ))
                    return enqueue(updated, displaced + waiting, depth + 1)

                if insert(reference, hits):
                    return True
                if not hits:
                    continue

                anchors = sorted(
                    hits, key=lambda j: (-pressure[j], -areas[j], tie[j])
                )
                if len(hits) > 1:
                    for j in anchors[:2]:
                        kept = [k for k in paths if k != j]
                        trial = find(i, paths, kept)
                        if trial is not None and insert(trial, (j,)):
                            return True

                for j in anchors[:2]:
                    trial = find(i, paths, (j,))
                    if trial is None:
                        continue
                    removed = tuple(
                        k for k in paths
                        if k != j and conflicts(i, trial, k, paths[k])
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

        def crossing_order():
            cells = planning["goal_cells"]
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
                planning["goal_cells"] = cells

            pressure = [0] * len(agents)
            for i in agents:
                pose = joint[i]
                hits = {}
                for t in range(1, min(distances[i], 72) + 1):
                    remaining = distances[i] - t
                    next_pose = next(
                        (p for p in view.neighbours(i, pose)
                         if view.dist(i, p) == remaining),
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

            return sorted(
                agents,
                key=lambda i: (
                    distances[i] == 0,
                    -(4 * areas[i] + distances[i] // 8 + pressure[i]),
                    tie[i],
                ),
            )

        def recover_prefix():
            selected = None
            selected_score = None

            def consider(paths, horizon, holds_checked=False):
                nonlocal selected, selected_score
                if not paths:
                    return
                last = {i: len(path) - 1 for i, path in paths.items()}
                horizon = min(horizon, max(last.values()))
                if not holds_checked:
                    table = toolbox.new_table()
                    for j in agents:
                        if j not in paths:
                            table.hold(j, joint[j], horizon + 1)
                    for i, path in paths.items():
                        end = last[i]
                        for t in range(horizon):
                            if not table.step_ok(i, path[min(t, end)], path[min(t + 1, end)], t):
                                horizon = t
                                break
                        if horizon == 0:
                            return

                frames = [joint]
                visited = {joint}
                for t in range(1, horizon + 1):
                    frame = list(joint)
                    for i, path in paths.items():
                        frame[i] = path[min(t, last[i])]
                    frame = tuple(frame)
                    if frame == frames[-1]:
                        continue
                    if frame in visited or frame in prefixes:
                        break
                    frames.append(frame)
                    visited.add(frame)
                    if frame in routes:
                        selected = (frames, t, paths)
                        selected_score = (True, 0, 0, 0, 0)
                        return
                    if frame in prefix_ends:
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
                    score = (
                        False, 2 * gain + large_gain + 2 * settled, gain, len(paths), -t
                    )
                    if selected_score is None or score > selected_score:
                        selected = (frames.copy(), t, paths)
                        selected_score = score

            consider(best_paths, 10)
            for _, paths, _ in candidates[:2]:
                if selected_score is not None and selected_score[0]:
                    break
                if paths != best_paths:
                    consider(paths, 10)

            if selected_score is None or not selected_score[0]:
                priority = crossing_order()
                for horizon in (8, 10):
                    paths = {}
                    missing = []
                    for i in priority:
                        table = toolbox.new_table()
                        for j in agents:
                            if j in paths:
                                table.add_path(j, paths[j])
                            elif j != i:
                                table.hold(j, joint[j], horizon + 1)
                        path = table.path(i, joint[i], 4200)
                        if path is None:
                            missing.append(i)
                        else:
                            paths[i] = path
                    if not missing:
                        remember(paths)
                        return True
                    consider(paths, horizon, True)
                    if selected_score is not None and selected_score[0]:
                        break
                    missed = set(missing)
                    priority = missing + [i for i in priority if i not in missed]

            if selected is None:
                return False

            frames, t, paths = selected
            if len(prefixes) + len(frames) > 4096:
                prefixes.clear()
                prefix_ends.clear()
            end = frames[-1]
            if end not in routes:
                prefix_ends[end] = {
                    i: path[min(t, len(path) - 1):] for i, path in paths.items()
                }
            for a, b in zip(frames, frames[1:]):
                prefixes[a] = b
            return False

        if (
            crowded
            and joint not in prefixes
            and planning["recoveries"] < min(24, 5 + len(agents) // 2)
            and (carried or probe or round_number in (0, 1, 4, 12))
        ):
            planning["recoveries"] += 1
            if recover_prefix():
                return

        if best_paths:
            planning["partial"] = (step.time, best_paths)

    planning["calls"] += 1
    probe = planning["calls"] == planning["next_probe"]
    if probe:
        planning["probes"] += 1
        count = planning["probes"]
        if count < 6:
            planning["next_probe"] = planning["calls"] + (4096 << count)
        elif crowded and count < 18:
            planning["next_probe"] = planning["calls"] + 262144
        else:
            planning["next_probe"] = 0

    guide = None
    if routes or prefixes or prefix_ends or not fixed or probe:
        joint = tuple(step.pose(i) for i in agents)
        entry = routes.get(joint)
        prefix = prefixes.get(joint)
        if entry is None and (probe or (prefix is None and (not fixed or joint in prefix_ends))):
            seen = planning["seen"]
            fresh = not fixed and joint not in seen
            if fresh:
                seen.add(joint)
            round_number = planning["round"]
            interval = 1 if round_number == 0 else min(24, 5 + round_number)
            carried = prefix_ends.pop(joint, None)
            if carried or probe or (fresh and len(seen) >= interval):
                seen.clear()
                seen.add(joint)
                planning["round"] = round_number + 1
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
        if (all(follow(j) for i in fixed for j in step.blockers_of(i))
                and all(follow(i) for i in order)):
            return
        step.undo(mark)

    partial = planning["partial"]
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
            if (path is not None and partial_t + 1 < len(path)
                    and path[partial_t] == step.pose(i)):
                hint = path[partial_t + 1]

        options = step.options(i)
        ranked_options[i] = choices = [options[k] for k in step.rank(i, options)]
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
                if (allow_wait and pose != preferred[i]
                        and option["dist"] >= step.state(i)["dist"]):
                    continue
                if step.sweepers(i, pose):
                    mark = step.mark()
                    cleared = step.clear(i, pose)
                    if cleared is not None and push(blocker_order(cleared)):
                        return True
                    step.undo(mark)
        return False

    if fixed:
        forced = {j for i in fixed for j in step.blockers_of(i)}
        if not push(blocker_order(forced)):
            return
        for i in order:
            if step.assigned(i) is None and not choose(i, (), True):
                return
        return

    mark = step.mark()
    moved = False
    for i in order:
        if step.assigned(i) is None and not choose(i, (), True):
            return
        if not moved and step.assigned(i) != step.pose(i):
            moved = True

    if moved or step.exhausted():
        return

    step.undo(mark)
    attempts = 0
    for i in order:
        if step.exhausted() or attempts == 3:
            break
        if step.state(i)["at_goal"]:
            continue
        attempts += 1
        if choose(i, (), True, False):
            if all(step.assigned(j) is not None or choose(j, (), True) for j in order):
                return
        step.undo(mark)
