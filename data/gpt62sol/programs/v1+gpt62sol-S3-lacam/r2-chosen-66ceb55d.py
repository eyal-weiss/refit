from bisect import bisect_left
from collections import deque
from heapq import heappop, heappush


memory = {}


def generate(order, step, view) -> None:
    if not order:
        return

    n = step.n_agents
    fixed = tuple(step.constrained())
    time = step.time

    if not memory:
        goals = []
        owners = {}
        for i, agent in enumerate(view.agents):
            x, y, heading = agent["goal"]
            choices = {}
            for h in range(4) if heading is None else (heading,):
                pose = (x, y, h)
                if view.fits(i, pose):
                    cells = frozenset(view.cells(i, pose))
                    choices[pose] = cells
                    for cell in cells:
                        owners.setdefault(cell, set()).add(i)
            goals.append(choices)

        peers = [set() for _ in range(n)]
        for group in owners.values():
            for i in group:
                peers[i].update(group)
                peers[i].discard(i)

        changed = True
        while changed:
            changed = False
            for i, choices in enumerate(goals):
                if len(choices) < 2:
                    continue
                supported = {
                    pose: cells for pose, cells in choices.items()
                    if all(
                        any(cells.isdisjoint(other) for other in goals[j].values())
                        for j in peers[i] if goals[j]
                    )
                }
                if supported and len(supported) < len(choices):
                    goals[i] = supported
                    changed = True

        memory.update(
            ids=tuple(range(n)),
            areas=tuple(agent["area"] for agent in view.agents),
            goals=goals,
            flexibility=tuple(len(set(choices.values())) for choices in goals),
            tails={}, complete={}, partial={}, probes=set(), visits={},
            tried=set(), calls=0, retry=0, depth=0, resume=None, guide=None,
        )

    ids = memory["ids"]
    areas = memory["areas"]
    complete = memory["complete"]
    partial = memory["partial"]
    tried = memory["tried"]
    probes = memory["probes"]
    memory["calls"] += 1
    calls = memory["calls"]

    def blocker_order(i):
        return -areas[i], i

    forced = tuple(sorted(
        {j for i in fixed for j in step.blockers_of(i) if step.assigned(j) is None},
        key=blocker_order,
    ))

    def cached_next(state):
        edge = complete.get(state)
        return partial.get(state) if edge is None else edge[1]

    def replay(target):
        if target is None or any(step.assigned(i) != target[i] for i in fixed):
            return False

        mark = step.mark()
        pending = list(reversed((*forced, *order)))
        while pending:
            i = pending.pop()
            if step.assigned(i) is not None:
                continue
            if step.exhausted():
                break
            pose = target[i]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                break
            step.assign(i, pose)
            pending.extend(reversed(tuple(blockers)))
        else:
            return True

        step.undo(mark)
        return False

    starts = None
    next_poses = None
    visits = 0
    if not fixed or not tried or (probes and (step.pose(0), step.pose(n - 1)) in probes):
        starts = tuple(step.pose(i) for i in ids)
        next_poses = cached_next(starts)
        if replay(next_poses):
            return
        if not fixed and next_poses is None:
            seen = memory["visits"]
            if len(seen) >= 4096 and starts not in seen:
                seen.clear()
            visits = seen[starts] = seen.get(starts, 0) + 1

    def make_plan(starts, initial):
        toolbox = view.toolbox
        goals = memory["goals"]
        flexibility = memory["flexibility"]
        distances = tuple(view.dist(i, starts[i]) for i in ids)
        priority = tuple(sorted(ids, key=lambda i: (-areas[i], flexibility[i], -distances[i], i)))
        rank = {i: k for k, i in enumerate(priority)}
        budget = min(590, 120 + 17 * n) if initial else min(275, 75 + 7 * n)
        searches = 0

        records = []
        record_ids = {}
        costs = []
        pool = [{} for _ in ids]
        solo = [-1] * n
        route_cache = {}
        pair_hits = {}
        pair_tables = {}

        def record(i, path, finished=False):
            key = i, path
            route = record_ids.get(key)
            if route is None:
                route = len(records)
                record_ids[key] = route
                records.append(key)
                arrival = len(path) - 1
                if view.dist(i, path[-1]) == 0:
                    while arrival > 0 and view.dist(i, path[arrival - 1]) == 0:
                        arrival -= 1
                costs.append(arrival)
            if finished:
                pool[i][route] = None
            return route

        def first_hit(a, b):
            if a < 0 or b < 0:
                return -1
            if a > b:
                a, b = b, a
            key = a, b
            hit = pair_hits.get(key)
            if hit is not None:
                return hit

            j, reserved = records[a]
            table = pair_tables.get(a)
            if table is None:
                if len(pair_tables) >= 56:
                    pair_tables.pop(next(iter(pair_tables)))
                table = toolbox.new_table()
                table.add_path(j, list(reserved))
                pair_tables[a] = table

            i, path = records[b]
            hit = -1
            for t, (here, there) in enumerate(zip(path, path[1:])):
                if not table.step_ok(i, here, there, t):
                    hit = t
                    break
            if hit < 0:
                end = path[-1]
                for t in range(len(path) - 1, max(len(path), len(reserved))):
                    if not table.step_ok(i, end, end, t):
                        hit = t
                        break
            pair_hits[key] = hit
            return hit

        def goal_tails(i, start):
            cache = memory["tails"]
            key = i, start
            if key in cache:
                return cache[key]

            distance = view.dist(i, start)
            bound = min(distance + 15, view.INF - 1)
            queue = [(distance, 0, start)]
            parents = {start: (0, None)}
            found = {}
            for _ in range(112):
                if not queue:
                    break
                _, depth, pose = heappop(queue)
                if parents[pose][0] != depth:
                    continue
                if pose in goals[i] and pose not in found:
                    path = [pose]
                    while parents[path[-1]][1] is not None:
                        path.append(parents[path[-1]][1])
                    found[pose] = tuple(reversed(path))
                    if len(found) == len(goals[i]):
                        break
                for following in view.neighbours(i, pose):
                    old = parents.get(following)
                    estimate = depth + 1 + view.dist(i, following)
                    if estimate <= bound and (old is None or depth + 1 < old[0]):
                        parents[following] = depth + 1, pose
                        heappush(queue, (estimate, depth + 1, following))

            if len(cache) >= 1024:
                cache.clear()
            cache[key] = tuple(found.values())
            return cache[key]

        def adjust_goal(i, path, table, quiet):
            if not goals[i] or path[-1] in goals[i]:
                return path
            end = len(path) - 1
            best = None
            for back in (0, 1, 3, 6, 10, 16):
                at = end - back
                if at < 0:
                    break
                anchor = path[at]
                tails = goal_tails(i, anchor)
                if not tails:
                    continue
                for delay in range(6):
                    depart = at + delay
                    if delay and not table.step_ok(i, anchor, anchor, depart - 1):
                        break
                    for tail in tails:
                        arrival = depart + len(tail) - 1
                        if arrival > end + 15 or (best is not None and arrival >= len(best) - 1):
                            continue
                        if not all(
                            table.step_ok(i, a, b, t)
                            for t, (a, b) in enumerate(zip(tail, tail[1:]), depart)
                        ):
                            continue
                        goal = tail[-1]
                        if all(
                            table.step_ok(i, goal, goal, t)
                            for t in range(arrival, max(arrival, quiet) + 1)
                        ):
                            best = path[:at] + (anchor,) * delay + tail
                if best is not None and len(best) <= len(path) + 2:
                    break
            return path if best is None else best

        def make_table(i, reserved, hold, cut=0):
            table = toolbox.new_table()
            paths = dict(records[r] for r in reserved)
            quiet = max(0, hold - cut)
            for j in ids:
                if j == i:
                    continue
                path = paths.get(j)
                if path is not None:
                    suffix = path[min(cut, len(path) - 1):]
                    table.add_path(j, list(suffix))
                    quiet = max(quiet, len(suffix) - 1)
                elif cut < hold:
                    table.hold(j, starts[j], hold - cut)
            return table, quiet

        def route_for(i, reserved, hold=1, prefix=None):
            nonlocal searches
            if distances[i] >= view.INF:
                return -1
            if len(reserved) == n - 1:
                hold = 1
            if prefix is None and hold == 1 and solo[i] >= 0 and all(
                first_hit(solo[i], other) < 0 for other in reserved
            ):
                return solo[i]

            key = i, reserved, hold, prefix
            if key in route_cache:
                return route_cache[key]
            if searches >= budget or step.exhausted():
                return -1

            if prefix is not None and len(prefix) > 1:
                table, _ = make_table(i, reserved, hold)
                if any(
                    not table.step_ok(i, a, b, t)
                    for t, (a, b) in enumerate(zip(prefix, prefix[1:]))
                ):
                    route_cache[key] = -1
                    return -1

            cut = 0 if prefix is None else len(prefix) - 1
            anchor = starts[i] if prefix is None else prefix[-1]
            table, quiet = make_table(i, reserved, hold, cut)
            searches += 1
            cap = 6800 if initial else 5200
            path = table.path(i, anchor, cap=cap)
            result = -1
            if path:
                path = adjust_goal(i, tuple(path), table, quiet)
                if prefix is not None:
                    path = prefix[:-1] + path
                result = record(i, path, finished=True)
            route_cache[key] = result
            return result

        def reservations(routes, skip=-1):
            return tuple(r for i, r in enumerate(routes) if i != skip and r >= 0)

        def fill(seed, sequence, hold=1):
            routes = list(seed)
            for i in sequence:
                if routes[i] < 0:
                    reserved = reservations(routes)
                    routes[i] = route_for(i, reserved, hold)
                    if routes[i] < 0 and hold > 1:
                        routes[i] = route_for(i, reserved)
            return routes

        def score(routes):
            active = reservations(routes)
            return len(active), -sum(costs[r] for r in active)

        def states_for(routes, length):
            paths = [records[r][1] for r in routes]
            return [
                tuple(path[min(t, len(path) - 1)] for path in paths)
                for t in range(length + 1)
            ]

        def finish(routes):
            routes = list(routes)
            delayed = sorted(ids, key=lambda i: distances[i] - costs[routes[i]])
            for i in delayed[:9]:
                current = routes[i]
                if costs[current] <= distances[i] + 1 or step.exhausted():
                    break
                alternative = route_for(i, reservations(routes, i))
                if alternative >= 0 and (costs[alternative], len(records[alternative][1])) < (
                    costs[current], len(records[current][1])
                ):
                    routes[i] = alternative
            length = max(len(records[r][1]) - 1 for r in routes)
            return states_for(routes, length), True

        for i in priority:
            solo[i] = route_for(i, ())

        empty = (-1,) * n
        best = fill(empty, priority)
        best_value = score(best)
        if best_value[0] == n:
            return finish(best)

        seeds = [tuple(best)]
        seen_seeds = {tuple(best)}

        def keep(routes):
            nonlocal best, best_value
            packed = tuple(routes)
            value = score(packed)
            if value > best_value:
                best, best_value = list(packed), value
            if value[0] == n:
                return True
            if packed in seen_seeds or value[0] < best_value[0] - 2:
                return False
            seen_seeds.add(packed)
            missing = tuple(i for i in ids if packed[i] < 0)
            similar = [s for s in seeds if tuple(i for i in ids if s[i] < 0) == missing]
            if len(similar) >= 2:
                if score(similar[-1]) >= value:
                    return False
                seeds.remove(similar[-1])
            seeds.append(packed)
            seeds.sort(key=score, reverse=True)
            del seeds[7:]
            return False

        conflicts = []
        parking_pressure = [0] * n
        early_pressure = [0] * n
        for i in ids:
            for j in range(i):
                hit = first_hit(solo[j], solo[i])
                if hit >= 0:
                    conflicts.append((hit, j, i))
                    for k in (i, j):
                        length = len(records[solo[k]][1]) - 1
                        parking_pressure[k] += hit >= length
                        early_pressure[k] += hit < min(5, length)
        conflicts.sort()

        traffic = tuple(sorted(
            ids, key=lambda i: (parking_pressure[i], -areas[i], -early_pressure[i], -distances[i], i)
        ))
        long_first = tuple(sorted(ids, key=lambda i: (-distances[i], -areas[i], i)))
        for sequence in dict.fromkeys((traffic, long_first)):
            if sequence != priority and keep(fill(empty, sequence)):
                return finish(best)

        bits = tuple(1 << i for i in ids)

        def impose(above, routes, high, low):
            if above[high] & bits[low] or above[low] & bits[high]:
                return None
            upstream = above[high] | bits[high]
            affected = [i for i in ids if i == low or above[i] & bits[low]]
            updated = list(above)
            revised = list(routes)
            moved = []
            for i in affected:
                updated[i] |= upstream
            for i in sorted(affected, key=lambda j: (updated[j].bit_count(), j)):
                reserved = tuple(
                    r for j, r in enumerate(revised) if r >= 0 and updated[i] & bits[j]
                )
                current = revised[i]
                if current >= 0 and all(first_hit(current, r) < 0 for r in reserved):
                    continue
                revised[i] = route_for(i, reserved)
                if revised[i] < 0:
                    return None
                moved.append(i)
            return tuple(updated), tuple(revised), moved

        frontier = []
        seen_priorities = set()
        solo_cost = -score(solo)[1]
        lead = None
        lead_value = None

        def enqueue(above, routes, hits, depth):
            nonlocal lead, lead_value
            key = above, routes
            if key in seen_priorities:
                return
            seen_priorities.add(key)
            first = hits[0][0]
            if first and -1 not in routes:
                t = min(first, 24)
                poses = tuple(records[r][1][min(t, len(records[r][1]) - 1)] for r in routes)
                progress = sum(distances[i] - view.dist(i, poses[i]) for i in ids)
                value = progress, t
                if poses != starts and (lead_value is None or value > lead_value):
                    lead, lead_value = routes, value

            extra = max(0, -score(routes)[1] - solo_cost)
            heappush(frontier, (
                7 * len(hits) + extra // 3, len(hits), -first, -depth,
                len(seen_priorities), above, routes, hits,
            ))

        if conflicts:
            enqueue((0,) * n, tuple(solo), conflicts, 0)
        pbs_stop = min(budget - 22, searches + budget // 2)
        for _ in range(170 if initial else 75):
            if not frontier or searches >= pbs_stop or step.exhausted():
                break
            _, _, _, neg_depth, _, above, routes, hits = heappop(frontier)

            if len(hits) <= n - best_value[0] + 4:
                subset = list(routes)
                remaining_hits = hits
                while remaining_hits:
                    degree = {}
                    for _, a, b in remaining_hits:
                        degree[a] = degree.get(a, 0) + 1
                        degree[b] = degree.get(b, 0) + 1
                    drop = max(degree, key=lambda i: (degree[i], -areas[i], i))
                    subset[drop] = -1
                    remaining_hits = [edge for edge in remaining_hits if drop not in edge[1:]]
                keep(subset)

            hit, i, j = hits[0]
            if (hit >= len(records[routes[i]][1]) - 1, rank[i]) > (
                hit >= len(records[routes[j]][1]) - 1, rank[j]
            ):
                i, j = j, i
            for high, low in ((i, j), (j, i)):
                child = impose(above, routes, high, low)
                if child is None:
                    continue
                next_above, next_routes, moved = child
                if not moved:
                    continue
                moved_set = set(moved)
                next_hits = [
                    edge for edge in hits if edge[1] not in moved_set and edge[2] not in moved_set
                ]
                for a in moved:
                    for b in ids:
                        if a == b or (b in moved_set and b < a):
                            continue
                        clash = first_hit(next_routes[a], next_routes[b])
                        if clash >= 0:
                            next_hits.append((clash, min(a, b), max(a, b)))
                if next_hits:
                    enqueue(next_above, next_routes, sorted(next_hits), 1 - neg_depth)
                elif keep(next_routes):
                    return finish(best)

        def witnesses(i, seed):
            known = list(pool[i])
            choices = []
            for r in dict.fromkeys(known[:3] + known[-9:]):
                victims = []
                for j, other in enumerate(seed):
                    hit = first_hit(r, other)
                    if hit >= 0:
                        travelling = hit < len(records[other][1]) - 1
                        victims.append((travelling, hit, j))
                victims.sort()
                choices.append((len(victims), costs[r], len(records[r][1]), r, victims))
            return sorted(choices)

        attempts = [0] * n
        evicted = [0] * n
        for trial in range(44 if initial else 23):
            if searches >= budget or step.exhausted():
                break
            seed = seeds[trial % len(seeds)]
            root = min((i for i in priority if seed[i] < 0), key=lambda i: (attempts[i], rank[i]))
            attempt = attempts[root]
            attempts[root] += 1
            hold = (1, 2, 1, 3, 1)[trial % 5]
            sequence = (root,) + tuple(i for i in traffic if i != root)

            if trial % 7 == 4:
                alternate = (root,) + tuple(i for i in long_first if i != root)
                if keep(fill(empty, alternate, hold)):
                    return finish(best)
                continue

            candidate = list(seed)
            direct = route_for(root, reservations(seed), hold)
            if direct < 0 and hold > 1:
                direct = route_for(root, reservations(seed))
            if direct >= 0:
                candidate[root] = direct
                if keep(fill(candidate, sequence, hold)):
                    return finish(best)
                continue

            choices = witnesses(root, seed)
            if not choices:
                if keep(fill(empty, sequence, hold)):
                    return finish(best)
                continue

            _, _, _, probe, victims = choices[attempt % min(len(choices), 4)]
            dropped = {j for _, _, j in victims}
            if len(dropped) > 1 and trial % 3 == 1:
                protected = max(dropped, key=lambda j: (evicted[j], -rank[j]))
                reduced = tuple(
                    r for j, r in enumerate(seed) if r >= 0 and (j not in dropped or j == protected)
                )
                direct = route_for(root, reduced, hold)
                if direct >= 0:
                    candidate[root] = direct
                    dropped.remove(protected)
            for j in sorted(dropped):
                evicted[j] += 1
                candidate[j] = -1
            if candidate[root] < 0 and trial % 4 != 2:
                candidate[root] = probe
            repair_order = (root,) + tuple(
                sorted(dropped, key=lambda j: (-evicted[j], rank[j]))
            ) + traffic
            if keep(fill(candidate, repair_order, hold)):
                return finish(best)

        stationary = tuple(record(i, (starts[i],)) for i in ids)
        parking_cache = {}

        def parking_options(j, original, probe, kept, hit, wide=False):
            key = j, original, probe, kept, hit, wide
            if key in parking_cache:
                return parking_cache[key]
            path = records[original][1]
            end = len(path) - 1
            cuts = tuple(dict.fromkeys(
                [max(0, min(end, hit - back)) for back in (0, 1, 3, 6)]
                + [max(0, end - back) for back in (1, 3, 7, 13, 23)]
                + [0]
            ))
            candidates = []
            considered = {path}
            before = view.dist(j, path[-1])

            def consider(walk, detour):
                if walk in considered:
                    return
                considered.add(walk)
                distance = view.dist(j, walk[-1])
                if distance >= view.INF:
                    return
                route = record(j, walk)
                clash = first_hit(route, probe)
                candidates.append((
                    clash >= 0,
                    detour + max(0, end - len(walk) + 1) + max(0, distance - before),
                    -len(walk), route,
                ))

            for cut in cuts:
                consider(path[:cut + 1], 0)

            anchors = (cuts[1] if len(cuts) > 1 else cuts[0], cuts[0], 0)
            if wide:
                anchors += tuple(max(0, min(end, hit - back)) for back in (5, 10))
            for cut in dict.fromkeys(anchors):
                anchor = path[cut]
                queue = deque([(anchor,)])
                seen = {anchor}
                for _ in range(26 if n > 8 else 40):
                    if not queue or step.exhausted():
                        break
                    walk = queue.popleft()
                    if len(walk) > 1:
                        consider(path[:cut] + walk, 2 * (len(walk) - 1))
                    if len(walk) < 7:
                        for pose in view.neighbours(j, walk[-1]):
                            if pose not in seen:
                                seen.add(pose)
                                queue.append(walk + (pose,))

            result = []
            footprints = set()
            for _, _, _, route in sorted(candidates)[:36]:
                pose = records[route][1][-1]
                footprint = frozenset(view.cells(j, pose))
                if footprint in footprints or any(first_hit(route, other) >= 0 for other in kept):
                    continue
                footprints.add(footprint)
                result.append(route)
                if len(result) == 3:
                    break
            parking_cache[key] = tuple(result)
            return parking_cache[key]

        budget = searches + (min(245, 85 + 6 * n) if initial else min(135, 48 + 3 * n))
        staged_seeds = []
        challenges = [0] * n
        for trial in range(20 if initial else 10):
            if searches >= budget or step.exhausted():
                break
            seed = seeds[trial % len(seeds)]
            root = min((i for i in priority if seed[i] < 0), key=lambda i: (challenges[i], rank[i]))
            choices = witnesses(root, seed)
            attempt = challenges[root]
            challenges[root] += 1
            if not choices:
                continue
            _, _, _, probe, victims = choices[attempt % min(4, len(choices))]
            if len(victims) > 5:
                continue

            base = list(seed)
            for _, _, j in victims:
                base[j] = -1
            kept = reservations(base)

            blockers = list(victims)
            victim_ids = {j for _, _, j in victims}
            for j in ids:
                if j != root and base[j] < 0 and j not in victim_ids:
                    hit = first_hit(probe, stationary[j])
                    if hit >= 0:
                        blockers.append((False, hit, j))
            blockers.sort()
            if not blockers:
                continue

            chosen = blockers[:2]
            if len(blockers) > 2 and attempt % 3 == 2:
                chosen = blockers[1:3]
            variants = []
            for _, hit, j in chosen:
                original = seed[j] if seed[j] >= 0 else stationary[j]
                variants.append((j, parking_options(j, original, probe, kept, hit)))

            arrangements = [((j, r),) for j, paths in variants for r in paths[:2]]
            if len(variants) == 2:
                (j, left), (k, right) = variants
                for a in left[:2]:
                    for b in right[:2]:
                        if first_hit(a, b) < 0:
                            arrangements.append(((j, a), (k, b)))
            arrangements.sort(key=lambda staged: (
                sum(first_hit(probe, r) >= 0 for _, r in staged), -len(staged)
            ))

            for staged in arrangements[:4]:
                if searches >= budget or step.exhausted():
                    break
                candidate = base[:]
                for j, parked in staged:
                    candidate[j] = parked
                reserved = reservations(candidate)
                candidate[root] = (
                    probe if all(first_hit(probe, r) < 0 for r in reserved)
                    else route_for(root, reserved)
                )
                if candidate[root] < 0:
                    continue
                if len(staged_seeds) < 8:
                    staged_seeds.append(tuple(candidate))

                orders = (staged, staged[::-1]) if len(staged) == 2 else (staged,)
                for sequence in orders:
                    resumed = candidate[:]
                    unfinished = []
                    for j, parked in sequence:
                        reserved = reservations(resumed, j)
                        restored = route_for(j, reserved, prefix=records[parked][1])
                        if restored < 0:
                            restored = route_for(j, reserved)
                        if restored >= 0:
                            resumed[j] = restored
                        else:
                            unfinished.append(j)
                    for j in unfinished:
                        resumed[j] = -1
                    repair_order = tuple(j for _, _, j in blockers) + traffic
                    if keep(fill(resumed, repair_order)):
                        return finish(best)

        repaired_prefixes = []

        def repair_routes():
            nonlocal budget

            defaults = tuple(
                solo[i] if solo[i] >= 0 else next(iter(pool[i]), -1)
                for i in ids
            )
            if -1 in defaults:
                return None

            budget = searches + (min(230, 90 + 5 * n) if initial else min(105, 39 + 2 * n))
            queue = []
            seen = set()
            footprints = {}
            prefix_ends = set()
            staged_pairs = set()

            def end_cells(route):
                cells = footprints.get(route)
                if cells is None:
                    i, path = records[route]
                    cells = frozenset(view.cells(i, path[-1]))
                    footprints[route] = cells
                return cells

            def offer(routes, old_hits=(), changed=(), depth=0):
                if routes in seen:
                    return None
                seen.add(routes)
                moved = set(changed) if changed else set(ids)
                hits = [edge for edge in old_hits if edge[1] not in moved and edge[2] not in moved]
                for i in sorted(moved):
                    for j in ids:
                        if i == j or (j in moved and j < i):
                            continue
                        t = first_hit(routes[i], routes[j])
                        if t >= 0:
                            hits.append((t, min(i, j), max(i, j)))

                if not hits:
                    return routes

                hits.sort()
                parked = tuple(
                    edge for edge in hits
                    if not end_cells(routes[edge[1]]).isdisjoint(end_cells(routes[edge[2]]))
                )
                first = hits[0][0]
                extra = max(0, sum(costs[r] for r in routes) - solo_cost)
                penalty = 12 * len(hits) + 9 * len(parked) + min(extra, 90) // 6
                heappush(queue, (
                    penalty - min(first, 24) // 4, len(hits), -first, depth,
                    len(seen), routes, hits, parked,
                ))

                t = min(first, 24)
                if t:
                    end = tuple(records[r][1][min(t, len(records[r][1]) - 1)] for r in routes)
                    if end != starts and end not in prefix_ends:
                        prefix_ends.add(end)
                        progress = sum(
                            (2 if areas[i] > 1 else 1) * (distances[i] - view.dist(i, end[i]))
                            for i in ids
                        )
                        value = end not in tried, progress, -len(hits), t
                        repaired_prefixes.append((value, routes))
                        repaired_prefixes.sort(reverse=True)
                        del repaired_prefixes[4:]
                return None

            def protect(routes, mover, partner, partner_route, limit):
                retained = [(partner, partner_route)]
                others = [i for i in priority if i != mover and i != partner]
                others.sort(key=lambda i: (first_hit(routes[mover], routes[i]) < 0, rank[i]))
                for i in others:
                    if len(retained) >= limit:
                        break
                    if all(first_hit(routes[i], r) < 0 for _, r in retained):
                        retained.append((i, routes[i]))
                return tuple(r for _, r in sorted(retained))

            def delay_before_hit(i, route, other, hit):
                path = records[route][1]
                if len(path) < 2 or hit >= len(records[other][1]) - 1:
                    return -1
                cuts = tuple(dict.fromkeys(
                    max(0, min(len(path) - 2, hit - back)) for back in (0, 2, 5)
                ))
                for delay in (1, 3, 6):
                    for cut in cuts:
                        delayed = path[:cut] + (path[cut],) * delay + path[cut:]
                        candidate = record(i, delayed)
                        if first_hit(candidate, other) < 0:
                            pool[i][candidate] = None
                            return candidate
                return -1

            sources = [tuple(best), *seeds, *staged_seeds[:4]]
            sources.extend(node[-2] for node in sorted(frontier)[:6])
            if lead is not None:
                sources.append(lead)
            sources.append(defaults)
            for source in sources:
                if step.exhausted():
                    return None
                routes = tuple(r if r in pool[i] else defaults[i] for i, r in enumerate(source))
                solution = offer(routes)
                if solution is not None:
                    return solution

            for trial in range(100 if initial else 45):
                if not queue or searches >= budget or step.exhausted():
                    break
                _, _, _, depth, _, routes, hits, parked = heappop(queue)
                pairs = [hits[0]]
                if parked and parked[0] != hits[0]:
                    pairs.append(parked[0])
                elif len(hits) > 1 and trial % 3 == 1:
                    pairs.append(hits[1])

                for hit, a, b in pairs:
                    for i, j in ((a, b), (b, a)):
                        if searches >= budget or step.exhausted():
                            break
                        other = routes[j]
                        reserved = protect(routes, i, j, other, n - 1)
                        alternate = route_for(i, reserved)
                        choices = [alternate]
                        if len(reserved) > 1 and (alternate < 0 or trial % 3 == 0):
                            choices.append(route_for(i, (other,)))
                        if hit == hits[0][0] and (alternate < 0 or trial % 4 == 0):
                            choices.append(delay_before_hit(i, routes[i], other, hit))

                        for r in dict.fromkeys(choices):
                            if r < 0 or r == routes[i]:
                                continue
                            candidate = routes[:i] + (r,) + routes[i + 1:]
                            solution = offer(candidate, hits, (i,), depth + 1)
                            if solution is not None:
                                return solution

                if trial % 4 or searches >= budget or step.exhausted():
                    continue

                # Keep the yielding agent's escape prefix when planning its return.
                hit, a, b = pairs[-1] if trial % 8 else pairs[0]
                for yielding, passing in ((a, b), (b, a)):
                    key = routes[yielding], routes[passing]
                    if key in staged_pairs or searches >= budget or step.exhausted():
                        continue
                    staged_pairs.add(key)
                    options = parking_options(yielding, key[0], key[1], (), hit, wide=True)
                    for parked_route in options[:2]:
                        if searches >= budget or step.exhausted():
                            break
                        reserved = protect(routes, passing, yielding, parked_route, 5)
                        passed = route_for(passing, reserved)
                        if passed < 0 and len(reserved) > 1:
                            passed = route_for(passing, (parked_route,))
                        if passed < 0:
                            continue
                        reserved = protect(routes, yielding, passing, passed, 5)
                        prefix = records[parked_route][1]
                        resumed = route_for(yielding, reserved, prefix=prefix)
                        if resumed < 0 and len(reserved) > 1:
                            resumed = route_for(yielding, (passed,), prefix=prefix)
                        if resumed >= 0:
                            candidate = list(routes)
                            candidate[passing] = passed
                            candidate[yielding] = resumed
                            solution = offer(tuple(candidate), hits, (passing, yielding), depth + 1)
                            if solution is not None:
                                return solution
            return None

        if n >= 14 and not step.exhausted():
            repaired = repair_routes()
            if repaired is not None:
                return finish(repaired)

        prefix_routes = None
        prefix_length = 0
        prefix_value = None
        inspected = {}

        def inspect(routes):
            nonlocal prefix_routes, prefix_length, prefix_value
            if routes in inspected:
                return inspected[routes]
            length = min(24 if n > 8 else 20, max(len(records[r][1]) - 1 for r in routes))
            clash = None
            for i in ids:
                for j in range(i):
                    hit = first_hit(routes[i], routes[j])
                    if 0 <= hit < length:
                        length, clash = hit, (i, j)
            inspected[routes] = length, clash
            if length:
                end = tuple(records[r][1][min(length, len(records[r][1]) - 1)] for r in routes)
                if end != starts:
                    remaining = tuple(view.dist(i, end[i]) for i in ids)
                    progress = sum(
                        (2 if areas[i] > 1 else 1) * (distances[i] - remaining[i])
                        for i in ids
                    )
                    value = end not in tried, 3 * progress + remaining.count(0), -length
                    if prefix_value is None or value > prefix_value:
                        prefix_routes, prefix_length, prefix_value = routes, length, value
            return length, clash

        # These prefixes already have cached pair checks, even if repair spent its budget.
        for _, routes in repaired_prefixes:
            inspect(routes)

        bases = [tuple(best)] + seeds[:2] + staged_seeds[:4]
        if lead is not None:
            bases.append(lead)
        for base in dict.fromkeys(bases):
            if step.exhausted():
                break
            routes = tuple(stationary[i] if r < 0 else r for i, r in enumerate(base))
            length, clash = inspect(routes)
            if clash is None:
                continue

            for j in clash:
                if routes[j] != stationary[j]:
                    continue
                other = clash[0] if j == clash[1] else clash[1]
                kept = tuple(r for i, r in enumerate(routes) if i != j and i != other)
                for parked_route in parking_options(j, routes[j], routes[other], kept, length)[:2]:
                    trial = routes[:j] + (parked_route,) + routes[j + 1:]
                    inspect(trial)

            trims = []
            for i in clash:
                path = records[routes[i]][1]
                if len(path) > length + 1:
                    trimmed = record(i, path[:length + 1])
                    trial = routes[:i] + (trimmed,) + routes[i + 1:]
                    following, next_clash = inspect(trial)
                    trims.append((following, i, trial, next_clash))
            if trims:
                following, _, trial, next_clash = max(trims, key=lambda item: (item[0], -item[1]))
                if next_clash is not None:
                    for j in next_clash:
                        path = records[trial[j]][1]
                        if len(path) > following + 1:
                            trimmed = record(j, path[:following + 1])
                            inspect(trial[:j] + (trimmed,) + trial[j + 1:])

        if prefix_routes is None:
            return [starts], False
        return states_for(prefix_routes, prefix_length), False

    if starts is not None and next_poses is None and starts not in tried and len(tried) < 10:
        initial = not tried
        due = initial or (
            not fixed and (
                starts == memory["resume"] or (
                    calls >= memory["retry"] and (
                        time >= memory["depth"] + 4 or visits > 1 or calls >= memory["retry"] + 192
                    )
                )
            )
        )
        if due and not step.exhausted():
            tried.add(starts)
            memory.update(depth=time, retry=calls + (22 if n > 12 else 36))
            schedule, finished = make_plan(starts, initial)
            states = [schedule[0]]
            for state in schedule[1:]:
                if state != states[-1]:
                    states.append(state)

            if len(states) > 1 and (finished or states[-1] != starts):
                partial.clear()
                terminal = states[-1]
                seen = {terminal}
                arrival = [0] * n
                if finished:
                    for i in ids:
                        t = len(states) - 1
                        while t > 0 and view.dist(i, states[t - 1][i]) == 0:
                            t -= 1
                        arrival[i] = t

                for t in range(len(states) - 2, -1, -1):
                    here, there = states[t], states[t + 1]
                    if here in seen:
                        continue
                    seen.add(here)
                    if finished:
                        value = sum(max(0, a - t) for a in arrival), len(states) - t - 1
                        old = complete.get(here)
                        if old is None or value < old[0]:
                            complete[here] = value, there
                    else:
                        partial[here] = there

                paths = tuple(tuple(state[i] for state in states) for i in ids)
                departures = []
                for path in paths:
                    moves = {}
                    for t, (here, there) in enumerate(zip(path, path[1:])):
                        if here != there:
                            moves.setdefault(here, []).append(t)
                    departures.append(moves)
                memory.update(
                    guide=(time, paths, departures),
                    resume=None if finished else terminal,
                    probes={(state[0], state[-1]) for edges in (complete, partial) for state in edges},
                )
                next_poses = cached_next(starts)
                if replay(next_poses):
                    return

    guide = memory["guide"]
    offset = -1 if guide is None else time - guide[0]
    remaining = 0
    depth_limit = min(160, n + 1)

    def preferred_pose(i, here):
        if next_poses is not None:
            return next_poses[i]
        if offset < 0:
            return None
        path = guide[1][i]
        end = len(path) - 1
        if offset > end + 8:
            return None
        at = min(offset, end)
        if path[at] == here:
            return path[min(at + 1, end)]
        departures = guide[2][i].get(here)
        if departures:
            k = bisect_left(departures, offset)
            nearby = departures[max(0, k - 1):k + 1]
            index = min(nearby, key=lambda t: (abs(offset - t), -t))
            if abs(offset - index) <= 8:
                return path[index + 1]
        return None

    def attempt(i, pose, rest, depth, may_clear, defer_wait):
        nonlocal remaining
        remaining -= 1
        ok, blockers = step.check(i, pose)
        if ok:
            if (blockers or rest) and step.exhausted():
                return False
            if defer_wait and not blockers and not rest:
                return True
            mark = step.mark()
            step.assign(i, pose)
        else:
            if not may_clear or remaining <= 0 or step.exhausted() or not step.sweepers(i, pose):
                return False
            wait_ok, wait_blockers = step.check(i, step.pose(i))
            if not wait_ok or wait_blockers or step.exhausted():
                return False
            mark = step.mark()
            blockers = step.clear(i, pose)

        if blockers is not None:
            if len(blockers) > 1:
                blockers = sorted(blockers, key=blocker_order)
            if resolve(tuple(blockers) + rest, depth + 1, True):
                return True
        step.undo(mark)
        return False

    def resolve(pending, depth, required):
        at = 0
        while at < len(pending) and step.assigned(pending[at]) is not None:
            at += 1
        if at == len(pending):
            return True
        if depth >= depth_limit or remaining <= 0 or step.exhausted():
            return False

        i, rest = pending[at], pending[at + 1:]
        here = step.pose(i)
        preferred = preferred_pose(i, here)
        if preferred is not None and (not required or preferred != here):
            if attempt(
                i, preferred, rest, depth,
                not required and preferred[2] != here[2],
                not required and preferred == here,
            ):
                return True
        if remaining <= 0 or step.exhausted():
            return False

        options = step.options(i)
        ranked = list(step.rank(i, options))
        if not required and preferred is None and visits > 1:
            moving = [k for k in ranked if not options[k]["wait"]]
            if len(moving) > 1:
                alternative = moving[1 + (visits + i) % (len(moving) - 1)]
                ranked.remove(alternative)
                ranked.insert(0, alternative)

        distance = 0 if required else step.state(i)["dist"]
        for k in ranked:
            if remaining <= 0 or step.exhausted():
                break
            option = options[k]
            pose = option["pose"]
            if pose == preferred or (required and option["wait"]):
                continue
            may_clear = (
                not required and option["turn"] and distance > 0
                and (option["dist"] < distance or (visits > 1 and option["dist"] == distance))
            )
            if attempt(i, pose, rest, depth, may_clear, not required and option["wait"]):
                return True
        return False

    if forced:
        remaining = min(256, max(128, 3 * n))
        if not resolve(forced, 0, True):
            return

    for i in order:
        if step.exhausted():
            return
        if step.assigned(i) is None:
            remaining = min(224, max(72, 2 * n + 16))
            resolve((i,), 0, False)
