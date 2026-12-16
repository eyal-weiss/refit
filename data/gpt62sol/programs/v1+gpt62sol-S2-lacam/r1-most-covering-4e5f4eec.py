import heapq
import random


schedules = {}
prefixes = {}
projections = {}
hints = {}
resume = set()
memory = {
    "calls": 0,
    "episodes": 0,
    "retry": 0,
    "budget": 10000000,
    "tried": {},
    "warm": {},
}


def generate(order, step, view):
    n = step.n_agents
    if not order:
        return

    if "areas" not in memory:
        memory["areas"] = tuple(view.agents[i]["area"] for i in range(n))
        memory["difficulty"] = [0] * n

    areas = memory["areas"]
    difficulty = memory["difficulty"]
    fixed = tuple(step.constrained())
    memory["calls"] += 1
    calls = memory["calls"]

    def follow(target):
        if any(step.assigned(i) != target[i] for i in fixed):
            return False

        mark = step.mark()

        def assign_route(i, depth):
            if step.assigned(i) is not None:
                return True
            if depth and (depth > 80 or step.exhausted()):
                return False
            pose = target[i]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                return False
            step.assign(i, pose)
            for j in blockers:
                if not assign_route(j, depth + 1):
                    return False
            return True

        for i in fixed:
            for j in step.blockers_of(i):
                if not assign_route(j, 1):
                    step.undo(mark)
                    return False
        for i in order:
            if not assign_route(i, 0):
                step.undo(mark)
                return False
        return True

    def store(start, paths, horizon, cache, name):
        routes = [paths.get(i, (start[i],)) for i in range(n)]
        timeline = [start]
        index = {start: 0}
        for t in range(1, horizon + 1):
            config = tuple(path[min(t, len(path) - 1)] for path in routes)
            if config in index:
                cut = index[config] + 1
                for removed in timeline[cut:]:
                    del index[removed]
                del timeline[cut:]
            else:
                index[config] = len(timeline)
                timeline.append(config)

        if len(cache) + len(timeline) > 4096:
            cache.clear()
        cache.update(zip(timeline, timeline[1:]))

        if n >= 12 and cache:
            ids = tuple(sorted(
                range(n),
                key=lambda i: -len({config[i] for config in cache}),
            )[:3])
            projections[name] = ids, {
                tuple(config[i] for i in ids) for config in cache
            }
        return timeline[-1]

    def prepare_goals():
        footprints = []
        owners = {}
        for i in range(n):
            x, y, heading = view.agents[i]["goal"]
            poses = (heading,) if heading is not None else range(4)
            cells = {}
            for h in poses:
                pose = (x, y, h)
                if view.fits(i, pose) and view.dist(i, pose) == 0:
                    cells[pose] = frozenset(view.cells(i, pose))
                    for cell in cells[pose]:
                        owners.setdefault(cell, set()).add(i)
            footprints.append(cells)

        bits = [
            {pose: 1 << k for k, pose in enumerate(cells)}
            for cells in footprints
        ]
        domains = [(1 << len(cells)) - 1 for cells in footprints]
        support = []
        turns = []
        for i, cells in enumerate(footprints):
            rules = {}
            links = {}
            for pose, body in cells.items():
                neighbors = {j for cell in body for j in owners[cell] if i != j}
                rules[pose] = tuple(
                    (j, sum(
                        bits[j][other]
                        for other, other_body in footprints[j].items()
                        if not body.intersection(other_body)
                    ))
                    for j in sorted(neighbors)
                )
                links[pose] = tuple(sorted(
                    other for other in view.neighbours(i, pose)
                    if other != pose and other in cells
                ))
            support.append(rules)
            turns.append(links)

        changed = True
        while changed:
            changed = False
            for i, poses in enumerate(bits):
                for pose, bit in poses.items():
                    if domains[i] & bit and any(
                        not (domains[j] & mask) for j, mask in support[i][pose]
                    ):
                        domains[i] ^= bit
                        changed = True

        memory["goals"] = footprints, bits, domains, support, turns, owners

    def make_schedule(start):
        distance = tuple(view.dist(i, start[i]) for i in range(n))
        if max(distance) >= view.INF or not any(distance):
            return None
        if "goals" not in memory:
            prepare_goals()
        goals, bits, base_domains, support, turns, goal_owners = memory["goals"]
        if not all(base_domains):
            return None

        tb = view.toolbox
        position = {i: k for k, i in enumerate(order)}
        total = min(memory["budget"], max(280000, min(1600000, n * 30000)))
        remaining = total
        floor = total - total // 4
        solo = {}
        recent = {}
        partials = []
        frontier = []
        seen = set()
        focus_count = [0] * n
        release_count = [0] * n

        def reserve(paths):
            table = tb.new_table()
            end = 0
            for i, path in paths.items():
                table.add_path(i, list(path))
                end = max(end, len(path) - 1)
            return table, end

        def domains_for(paths):
            domains = base_domains[:]
            for i, path in paths.items():
                for j, mask in support[i][path[-1]]:
                    domains[j] &= mask
            return domains

        def possible(i, paths, domains, protect):
            if not protect:
                return tuple(goals[i])
            return tuple(
                pose for pose, bit in bits[i].items()
                if domains[i] & bit and all(
                    j in paths or domains[j] & mask
                    for j, mask in support[i][pose]
                )
            )

        def probe(i, table, end, allowed, mode=0):
            nonlocal remaining
            available = remaining - floor
            if available < 700 or step.exhausted() or not allowed:
                return None
            if not any(table.step_ok(i, g, g, end) for g in allowed):
                return None

            d = min(distance[i], 110)
            cap = 1000 + 22 * min(n, 60) + 48 * d
            if mode == 1:
                cap = 750 + 19 * d
            elif mode == 2:
                cap *= 2
            cap = min(available, cap, 12500 if mode == 2 else 6500)
            remaining -= cap
            memory["budget"] -= cap
            path = table.path(i, start[i], cap=cap)
            return tuple(path) if path else None

        def finish(i, path, allowed, table, end):
            last = path[-1]
            if last in allowed:
                return path
            if not allowed:
                return None

            endings = []
            for first in turns[i][last]:
                if first in allowed:
                    endings.append((first,))
                for second in turns[i][first]:
                    if second in allowed and second != last:
                        endings.append((first, second))
            if not endings:
                return None
            endings.sort(key=len)

            arrival = len(path) - 1
            delay = max(0, end - arrival)
            for wait in (0, delay) if delay else (0,):
                for suffix in endings:
                    a = last
                    t = arrival + wait
                    for b in suffix:
                        if not table.step_ok(i, a, b, t):
                            break
                        a = b
                        t += 1
                    else:
                        if all(
                            table.step_ok(i, a, a, k)
                            for k in range(t, max(t, end) + 1)
                        ):
                            return path + (last,) * wait + suffix
            return None

        def guarded_table(i, paths, table, end, candidates):
            x, y, _ = start[i]
            near = [
                j for j in candidates
                if j != i and j not in paths
                and abs(x - start[j][0]) + abs(y - start[j][1]) <= 7
                and table.step_ok(j, start[j], start[j], 0)
            ]
            if not near:
                return table, end
            guarded, _ = reserve(paths)
            for j in near:
                guarded.hold(j, start[j], 2)
            return guarded, max(end, 2)

        def fill(paths, priority, guard=False, protect=True):
            table, end = reserve(paths)
            domains = domains_for(paths)
            for i in priority:
                if remaining - floor < 700 or step.exhausted():
                    break
                if i in paths:
                    continue
                allowed = possible(i, paths, domains, protect)
                if not allowed:
                    continue
                active, active_end = table, end
                if guard and len(paths) < 14:
                    active, active_end = guarded_table(
                        i, paths, table, end, priority
                    )
                path = probe(
                    i, active, active_end, allowed,
                    2 if n - len(paths) <= 2 else 0,
                )
                if path is None:
                    continue
                recent[i] = path
                path = finish(i, path, allowed, active, active_end)
                if path is None:
                    continue
                paths[i] = path
                table.add_path(i, list(path))
                end = max(end, len(path) - 1)
                for j, mask in support[i][path[-1]]:
                    domains[j] &= mask

        def enqueue(paths):
            signature = tuple(paths.get(i) for i in range(n))
            if signature in seen:
                return
            seen.add(signature)
            serial = len(seen)
            domains = domains_for(paths)
            stranded = sum(not domains[i] for i in range(n) if i not in paths)
            detour = sum(len(path) - 1 - distance[i] for i, path in paths.items())
            key = (
                -len(paths), stranded, -sum(areas[i] for i in paths), detour,
            )
            entry = key, serial, paths
            heapq.heappush(frontier, entry)
            partials.append(entry)
            partials.sort(key=lambda item: (item[0], item[1]))
            del partials[5:]

        def save_solution(paths):
            memory["warm"] = paths
            hints.clear()
            prefixes.clear()
            resume.clear()
            store(
                start, paths, max(map(len, paths.values())) - 1,
                schedules, "schedules",
            )
            return schedules.get(start)

        wide = sorted(order, key=lambda i: (
            distance[i] == 0, -areas[i], -difficulty[i], -distance[i], position[i],
        ))
        paths = {}
        fill(paths, wide)
        if len(paths) == n:
            return save_solution(paths)
        enqueue(paths)

        # Reuse a compatible suffix when the search advanced only some agents.
        warm = memory["warm"]
        seed = {}
        if warm:
            for t in range(min(36, max(map(len, warm.values())))):
                matching = {}
                for i, path in warm.items():
                    k = min(t, len(path) - 1)
                    if path[k] == start[i]:
                        matching[i] = path[k:]
                if len(matching) > len(seed):
                    seed = matching

        if n >= 12:
            floor = remaining - min(remaining // 6, n * 2100)
            empty = tb.new_table()
            starting = {
                cell: i for i in range(n) for cell in view.cells(i, start[i])
            }
            traffic = [0] * n
            for i in wide:
                if remaining - floor < 700 or step.exhausted():
                    break
                path = probe(i, empty, 0, tuple(goals[i]), 1)
                if path is None:
                    continue
                solo[i] = path
                crossings = set()
                departures = set()
                for t, pose in enumerate(path):
                    for cell in view.cells(i, pose):
                        if t <= 3:
                            j = starting.get(cell)
                            if j is not None and j != i:
                                departures.add(j)
                        for j in goal_owners.get(cell, ()):
                            if j != i and t > distance[j]:
                                crossings.add(j)
                for j in crossings:
                    traffic[i] += 1
                    traffic[j] -= 1
                for j in departures:
                    traffic[j] += 2
                    traffic[i] -= 2
        else:
            traffic = [0] * n

        flow = sorted(order, key=lambda i: (
            distance[i] == 0,
            -(3 * areas[i] + 2 * max(-5, min(5, traffic[i])) + difficulty[i]),
            -distance[i], position[i],
        ))
        flow_rank = {i: k for k, i in enumerate(flow)}
        tight = sorted(order, key=lambda i: (
            distance[i] == 0, len(goals[i]), -difficulty[i],
            -areas[i], -distance[i], position[i],
        ))
        far = sorted(order, key=lambda i: (
            distance[i] == 0, -distance[i], -areas[i], position[i],
        ))
        rng = random.Random(hash((start, tuple(order), step.time)))
        mixed = sorted(order, key=lambda i: (
            distance[i] == 0,
            -(areas[i] + 0.05 * distance[i] + difficulty[i] + 5 * rng.random()),
            position[i],
        ))

        jobs = [
            ({}, flow, False, True),
            ({}, tight, True, True),
            ({}, far, False, False),
            ({}, mixed, False, True),
        ]
        if len(seed) >= max(2, n // 4):
            jobs.insert(0, (seed, flow, False, True))

        floor = min(total * 44 // 100, remaining // 2)
        tried_orders = {(tuple(wide), False, True)}
        for initial, priority, guard, protect in jobs:
            if remaining - floor < 700 or step.exhausted():
                break
            key = tuple(priority), guard, protect
            if not initial and key in tried_orders:
                continue
            tried_orders.add(key)
            paths = initial.copy()
            fill(paths, priority, guard, protect)
            if len(paths) == n:
                return save_solution(paths)
            enqueue(paths)

        def clashes(i, route, paths):
            witness = tb.new_table()
            witness.add_path(i, list(route))
            hit = {}
            for j, path in paths.items():
                last = len(path) - 1
                a = path[0]
                for t in range(max(len(route), len(path))):
                    b = path[min(t + 1, last)]
                    if not witness.step_ok(j, a, b, t):
                        hit[j] = t
                        break
                    a = b
            return hit

        floor = 0
        for wave in range(28 if n >= 12 else 18):
            if not frontier or remaining < 700 or step.exhausted():
                break
            _, _, paths = heapq.heappop(frontier)
            missing = sorted(
                (i for i in flow if i not in paths),
                key=lambda i: (focus_count[i], -release_count[i], flow_rank[i]),
            )
            if not missing:
                continue

            for i in missing[:2]:
                if remaining < 700 or step.exhausted():
                    break
                focus_count[i] += 1
                difficulty[i] = min(12, difficulty[i] + 1)
                if i not in solo:
                    path = probe(i, tb.new_table(), 0, tuple(goals[i]), 1)
                    if path is not None:
                        solo[i] = path

                witnesses = {}
                early = set()
                groups = {}
                offers = {}

                def release(ids):
                    group = tuple(sorted(ids))
                    if group:
                        groups.setdefault(group, None)

                def offer(route, evicted):
                    key = tuple(sorted(evicted)), route[-1], route[1:4]
                    old = offers.get(key)
                    if old is None or len(route) < len(old):
                        offers[key] = route

                for witness in dict.fromkeys((solo.get(i), recent.get(i))):
                    if witness is None:
                        continue
                    hit = clashes(i, witness, paths)
                    witnesses[witness] = hit
                    early.update(j for j, t in hit.items() if t <= 3)

                # A parked body can rule out an orientation even when the
                # witness route finishes at a different orientation.
                parking_groups = set()
                for pose, bit in bits[i].items():
                    if base_domains[i] & bit:
                        group = tuple(sorted(
                            j for j, mask in support[i][pose]
                            if j in paths and not (bits[j][paths[j][-1]] & mask)
                        ))
                        if group:
                            parking_groups.add(group)
                for group in sorted(parking_groups, key=lambda ids: (len(ids), ids)):
                    release(group)

                for hit in witnesses.values():
                    if not hit:
                        continue
                    ranked = sorted(hit, key=lambda j: (
                        hit[j], release_count[j], -areas[j], flow_rank[j],
                    ))
                    release(j for j in ranked if hit[j] <= 3)
                    release(ranked)
                    release((ranked[0],))
                    release((ranked[-1],))
                    if len(ranked) > 2:
                        release(ranked[1:])

                if not groups and paths:
                    x, y, _ = start[i]
                    near = sorted(paths, key=lambda j: (
                        abs(x - start[j][0]) + abs(y - start[j][1]),
                        release_count[j], flow_rank[j],
                    ))
                    release(near[:1])
                    release(near[:2])

                trial_groups = list(groups)[:5]
                if wave < 3 or len(missing) <= 2 or not trial_groups:
                    trial_groups.insert(0, ())

                used_guard = False
                for group in trial_groups:
                    if remaining < 700 or step.exhausted():
                        break
                    removed = {j: paths[j] for j in group}
                    kept = {j: path for j, path in paths.items() if j not in removed}
                    table, end = reserve(kept)
                    allowed = possible(i, kept, domains_for(kept), True)
                    if not allowed:
                        continue

                    for witness, hit in witnesses.items():
                        if all(j in removed for j in hit):
                            path = finish(i, witness, allowed, table, end)
                            if path is not None:
                                changed = hit if path == witness else clashes(i, path, removed)
                                offer(path, changed)

                    path = probe(
                        i, table, end, allowed,
                        2 if len(missing) <= 2 or len(group) == 1 else 0,
                    )
                    if path is not None:
                        recent[i] = path
                        path = finish(i, path, allowed, table, end)
                        if path is not None:
                            offer(path, clashes(i, path, removed))

                    affected = [j for j in group if j in early]
                    if affected and not used_guard:
                        active, active_end = guarded_table(
                            i, kept, table, end, affected
                        )
                        if active is not table:
                            used_guard = True
                            path = probe(i, active, active_end, allowed)
                            if path is not None:
                                path = finish(i, path, allowed, active, active_end)
                                if path is not None:
                                    offer(path, clashes(i, path, removed))

                candidates = sorted(offers.items(), key=lambda item: (
                    len(item[0][0]),
                    sum(areas[j] + release_count[j] for j in item[0][0]),
                    len(item[1]),
                ))
                for (evicted, _, _), route in candidates[:3]:
                    if step.exhausted():
                        break
                    child = paths.copy()
                    for j in evicted:
                        del child[j]
                        release_count[j] += 1
                    child[i] = route
                    first = sorted(evicted, key=lambda j: (
                        -difficulty[j], -areas[j], flow_rank[j],
                    ))
                    fill(child, first + flow)
                    if len(child) == n:
                        return save_solution(child)
                    enqueue(child)

        if not partials or not partials[0][2]:
            return None

        best = partials[0][2]
        memory["warm"] = best
        hints.clear()
        for i, path in best.items():
            for a, b in zip(path[:24], path[1:25]):
                if a != b:
                    hints.setdefault((i, a), b)

        # Keep a prefix only if agents outside it can legally remain parked.
        chosen = {}
        horizon = 0
        best_gain = (0, 0, 0)
        for _, _, paths in partials[:4]:
            if step.exhausted():
                break
            for limit in (8, 4, 2, 1):
                active = {
                    i: path for i, path in paths.items()
                    if any(pose != start[i] for pose in path[1:limit + 1])
                }
                for _ in range(6):
                    if not active:
                        break
                    parked = tb.new_table()
                    for j in range(n):
                        if j not in active:
                            parked.add_path(j, [start[j]])
                    blocked = []
                    for i, path in active.items():
                        last = len(path) - 1
                        if any(
                            not parked.step_ok(
                                i, path[min(t, last)], path[min(t + 1, last)], t,
                            )
                            for t in range(limit)
                        ):
                            blocked.append(i)
                    if blocked:
                        for i in blocked:
                            del active[i]
                        continue

                    gain = sum(
                        distance[i] - view.dist(i, path[min(limit, len(path) - 1)])
                        for i, path in active.items()
                    )
                    score = gain, len(active), -limit
                    if gain > 0 and score > best_gain:
                        chosen, horizon, best_gain = active, limit, score
                    break

        if not chosen:
            return None
        prefixes.clear()
        end = store(start, chosen, horizon, prefixes, "prefixes")
        resume.clear()
        if end != start:
            resume.add(end)
        return prefixes.get(start)

    def might_match(cache, name):
        if not cache:
            return False
        projection = projections.get(name)
        if projection is None:
            return True
        ids, keys = projection
        return tuple(step.pose(i) for i in ids) in keys

    target = None
    can_plan = (
        not fixed and len(order) == n
        and memory["budget"] >= 700
        and memory["episodes"] < 26
        and not step.exhausted()
    )
    retry_due = can_plan and (calls >= memory["retry"] or bool(resume))
    if retry_due or might_match(schedules, "schedules") or might_match(prefixes, "prefixes"):
        current = tuple(step.pose(i) for i in range(n))
        target = schedules.get(current)
        if target is None:
            target = prefixes.get(current)
        if target is not None and follow(target):
            return

        if target is None and retry_due and (calls >= memory["retry"] or current in resume):
            attempts = memory["tried"].get(current, 0)
            resume.discard(current)
            if attempts < 2:
                memory["tried"][current] = attempts + 1
                memory["episodes"] += 1
                memory["retry"] = calls + min(1000, 12 << min(memory["episodes"], 7))
                target = make_schedule(current)
                if target is not None and follow(target):
                    return

    def blocker_order(i):
        return -areas[i], i

    def resolve(pending, depth):
        for k, j in enumerate(pending):
            if step.assigned(j) is None:
                if depth > 48 or step.exhausted():
                    return False
                return push(j, pending[k + 1:], depth)
        return True

    def push(i, tail, depth):
        here = step.pose(i)
        preferred = target[i] if target is not None else hints.get((i, here))
        if preferred == here and fixed:
            preferred = None
        options = step.options(i)
        indices = list(step.rank(i, options))
        if preferred is not None:
            for k, index in enumerate(indices):
                if options[index]["pose"] == preferred:
                    indices.insert(0, indices.pop(k))
                    break

        for index in indices:
            option = options[index]
            if depth and option["wait"]:
                continue
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if not blockers and not tail:
                    step.assign(i, pose)
                    return True
                if blockers and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
                pending = tuple(sorted(blockers, key=blocker_order)) + tail
                if resolve(pending, depth + 1):
                    return True
                step.undo(mark)
            elif (
                depth == 0 and option["turn"] and not step.exhausted()
                and (pose == preferred or option["dist"] < step.state(i)["dist"])
            ):
                if not step.sweepers(i, pose):
                    continue
                wait_ok, wait_blockers = step.check(i, here)
                if not wait_ok or wait_blockers:
                    continue
                mark = step.mark()
                displaced = step.clear(i, pose)
                if displaced is not None and resolve(
                    tuple(sorted(displaced, key=blocker_order)), 1,
                ):
                    return True
                step.undo(mark)
        return False

    if fixed:
        pending = {j for i in fixed for j in step.blockers_of(i)}
        if not resolve(tuple(sorted(pending, key=blocker_order)), 1):
            return

    for i in order:
        if step.assigned(i) is None and not push(i, (), 0):
            return
