from bisect import bisect_left
from collections import Counter, deque
from heapq import heappop, heappush


memory = {}


def generate(order, step, view) -> None:
    if not order:
        return

    n = step.n_agents
    fixed = tuple(step.constrained())
    toolbox = view.toolbox

    if not memory:
        goals = []
        for i, agent in enumerate(view.agents):
            x, y, heading = agent["goal"]
            headings = range(4) if heading is None else (heading,)
            poses = ((x, y, h) for h in headings)
            goals.append({
                pose: frozenset(view.cells(i, pose))
                for pose in poses if view.fits(i, pose)
            })

        changed = True
        while changed:
            changed = False
            for i, choices in enumerate(goals):
                if len(choices) < 2:
                    continue
                supported = {
                    pose: cells for pose, cells in choices.items()
                    if all(
                        any(cells.isdisjoint(other) for other in peers.values())
                        for j, peers in enumerate(goals) if j != i and peers
                    )
                }
                if 0 < len(supported) < len(choices):
                    goals[i] = supported
                    changed = True

        memory.update(
            ids=tuple(range(n)),
            areas=tuple(agent["area"] for agent in view.agents),
            flexibility=tuple(len(set(choices.values())) for choices in goals),
            goals=goals,
            tails={},
            complete={},
            partial={},
            probes=set(),
            guide=None,
            resume=None,
            visits={},
            tried=set(),
            calls=0,
            retry_at=0,
            depth=0,
            repairs=0,
            parking_repairs=0,
            traffic_repairs=0,
            staging=0,
        )

    ids = memory["ids"]
    areas = memory["areas"]
    goals = memory["goals"]
    flexibility = memory["flexibility"]

    def goal_tails(i, start):
        cache = memory["tails"]
        key = (i, start)
        if key in cache:
            return cache[key]

        distance = view.dist(i, start)
        queue = [(distance, 0, start)]
        previous = {start: (0, None)}
        found = {}
        for _ in range(112):
            if not queue:
                break
            _, depth, pose = heappop(queue)
            if previous[pose][0] != depth:
                continue
            if pose in goals[i] and pose not in found:
                tail = []
                cursor = pose
                while cursor is not None:
                    tail.append(cursor)
                    cursor = previous[cursor][1]
                found[pose] = tuple(reversed(tail))
                if len(found) == len(goals[i]):
                    break
            for following in view.neighbours(i, pose):
                old = previous.get(following)
                if old is not None and old[0] <= depth + 1:
                    continue
                estimate = depth + 1 + view.dist(i, following)
                if estimate <= distance + 14:
                    previous[following] = (depth + 1, pose)
                    heappush(queue, (estimate, depth + 1, following))

        if len(cache) >= 768:
            cache.clear()
        cache[key] = tuple(found.values())
        return cache[key]

    def adjust_goal(i, path, horizon, table):
        if not goals[i] or path[-1] in goals[i]:
            return path

        best = None
        end = len(path) - 1
        for back in (0, 1, 3, 6, 10, 16):
            anchor = end - back
            if anchor < 0:
                break
            pose = path[anchor]
            tails = goal_tails(i, pose)
            if not tails:
                continue
            for delay in range(6):
                departure = anchor + delay
                if delay and not table.step_ok(i, pose, pose, departure - 1):
                    break
                for tail in tails:
                    arrival = departure + len(tail) - 1
                    if arrival > end + 14 or (best is not None and arrival >= len(best) - 1):
                        continue
                    if not all(
                        table.step_ok(i, a, b, t)
                        for t, (a, b) in enumerate(zip(tail, tail[1:]), departure)
                    ):
                        continue
                    goal = tail[-1]
                    if all(
                        table.step_ok(i, goal, goal, t)
                        for t in range(arrival, max(arrival, horizon) + 1)
                    ):
                        best = path[:anchor] + (pose,) * delay + tail
            if best is not None and len(best) <= len(path) + 2:
                break
        return path if best is None else best

    def plan(starts, initial=False, requester=None):
        light = requester is not None
        distances = tuple(view.dist(i, starts[i]) for i in ids)
        priority = tuple(sorted(
            ids, key=lambda i: (-areas[i], flexibility[i], -distances[i], i)
        ))
        priority_index = {i: k for k, i in enumerate(priority)}
        bits = tuple(1 << i for i in ids)
        if light:
            budget = min(56, 12 + 4 * n)
        elif initial:
            budget = min(600, 110 + 22 * n)
        else:
            budget = min(260, 65 + 10 * n)

        searches = 0
        records, record_ids = [], {}
        pair_hits, single_tables, route_cache = {}, {}, {}
        pool = [[] for _ in ids]
        solo = [-1] * n

        def record(i, path, finished=True):
            key = (i, path)
            number = record_ids.get(key)
            if number is None:
                number = len(records)
                records.append(key)
                record_ids[key] = number
            if finished and number not in pool[i]:
                pool[i].append(number)
            return number

        def first_hit(a, b):
            if a < 0 or b < 0:
                return -1
            if a > b:
                a, b = b, a
            key = (a, b)
            if key in pair_hits:
                return pair_hits[key]

            other, reserved = records[a]
            table = single_tables.get(a)
            if table is None:
                if len(single_tables) >= 48:
                    single_tables.pop(next(iter(single_tables)))
                table = toolbox.new_table()
                table.add_path(other, list(reserved))
                single_tables[a] = table

            i, path = records[b]
            for t, (here, there) in enumerate(zip(path, path[1:])):
                if not table.step_ok(i, here, there, t):
                    pair_hits[key] = t
                    return t

            goal = path[-1]
            for t in range(len(path) - 1, max(len(path), len(reserved))):
                if not table.step_ok(i, goal, goal, t):
                    pair_hits[key] = t
                    return t
            pair_hits[key] = -1
            return -1

        def route_for(i, reserved, hold=1):
            nonlocal searches
            if distances[i] >= view.INF:
                return -1
            if len(reserved) == n - 1:
                hold = 1
            if hold == 1 and solo[i] >= 0 and all(
                first_hit(solo[i], route) < 0 for route in reserved
            ):
                return solo[i]

            key = (i, reserved, hold)
            if key in route_cache:
                return route_cache[key]
            if searches >= budget or step.exhausted():
                return -1
            searches += 1

            table = toolbox.new_table()
            parked = dict(records[route] for route in reserved)
            horizon = hold
            for j in ids:
                if j == i:
                    continue
                if j in parked:
                    other = parked[j]
                    table.add_path(j, list(other))
                    horizon = max(horizon, len(other) - 1)
                else:
                    table.hold(j, starts[j], hold)

            cap = 3000 if light else (6000 if reserved else 5000)
            path = table.path(i, starts[i], cap=cap)
            result = -1
            if path:
                result = record(i, adjust_goal(i, tuple(path), horizon, table))
            route_cache[key] = result
            return result

        def fill(seed, sequence, hold=1):
            routes = list(seed)
            for i in sequence:
                if routes[i] >= 0:
                    continue
                reserved = tuple(route for route in routes if route >= 0)
                route = route_for(i, reserved, hold)
                if route < 0 and hold > 1:
                    route = route_for(i, reserved)
                routes[i] = route
            return routes

        def score(routes):
            lengths = [len(records[route][1]) - 1 for route in routes if route >= 0]
            return len(lengths), -sum(lengths)

        for i in priority:
            solo[i] = route_for(i, ())
        nominal = tuple(None if route < 0 else records[route][1] for route in solo)

        def finish(routes, polish=False):
            routes = list(routes)
            if polish:
                delayed = sorted(ids, key=lambda i: distances[i] - len(records[routes[i]][1]))
                for i in delayed[:8]:
                    length = len(records[routes[i]][1])
                    if length - 1 <= distances[i] + 1:
                        break
                    reserved = tuple(route for j, route in enumerate(routes) if j != i)
                    alternative = route_for(i, reserved)
                    if alternative >= 0 and len(records[alternative][1]) < length:
                        routes[i] = alternative
            paths = tuple(None if route < 0 else records[route][1] for route in routes)
            return paths, nominal, sum(route >= 0 for route in routes)

        empty = [-1] * n
        if light:
            first = (requester,) + tuple(i for i in priority if i != requester)
            best = fill(empty, first)
            if -1 in best:
                other = fill(empty, priority, hold=2)
                if score(other) > score(best):
                    best = other
            return finish(best)

        conflicts = []
        parking_pressure = [0] * n
        adjacent = [[] for _ in ids]
        for i in ids:
            for j in range(i):
                hit = first_hit(solo[j], solo[i])
                if hit >= 0:
                    conflicts.append((hit, j, i))
                    parking_pressure[i] += hit >= len(nominal[i]) - 1
                    parking_pressure[j] += hit >= len(nominal[j]) - 1
        conflicts.sort()
        for _, i, j in conflicts:
            adjacent[i].append(j)
            adjacent[j].append(i)

        traffic_first = tuple(sorted(
            ids, key=lambda i: (parking_pressure[i], -areas[i], -distances[i], i)
        ))
        long_first = tuple(sorted(
            ids, key=lambda i: (-distances[i], -areas[i], flexibility[i], i)
        ))
        best = fill(empty, priority)
        best_score = score(best)

        def remember(routes):
            nonlocal best, best_score
            candidate = score(routes)
            if candidate > best_score:
                best, best_score = list(routes), candidate
            return best_score[0] == n

        if best_score[0] < n and traffic_first != priority:
            remember(fill(empty, traffic_first))
        if best_score[0] == n:
            return finish(best, polish=True)

        def impose(above, routes, high, low):
            if above[high] & bits[low] or above[low] & bits[high]:
                return None
            upstream = above[high] | bits[high]
            affected = [i for i in ids if i == low or above[i] & bits[low]]
            updated, revised, moved = list(above), list(routes), set()
            for i in affected:
                updated[i] |= upstream
            for i in sorted(affected, key=lambda j: (updated[j].bit_count(), j)):
                reserved = tuple(
                    route for j, route in enumerate(revised)
                    if route >= 0 and updated[i] & bits[j]
                )
                current = revised[i]
                if current >= 0 and all(first_hit(current, route) < 0 for route in reserved):
                    continue
                candidate = route_for(i, reserved)
                if candidate < 0:
                    return None
                revised[i] = candidate
                moved.add(i)
            return tuple(updated), tuple(revised), moved

        frontier, visited = [], set()
        solo_cost = -score(solo)[1]

        def enqueue(above, routes, hits, depth):
            key = (above, routes)
            if key in visited:
                return
            visited.add(key)
            extra = max(0, -score(routes)[1] - solo_cost)
            first = hits[0][0] if hits else 0
            heappush(frontier, (
                8 * len(hits) + extra // 3, len(hits), -first, -depth,
                len(visited), above, routes, hits,
            ))

        enqueue((0,) * n, tuple(solo), conflicts, 0)
        reserve = min(90, 3 * n + 10)
        for _ in range(230 if initial else 100):
            if not frontier or searches >= budget - reserve or step.exhausted():
                break
            _, _, _, neg_depth, _, above, routes, hits = heappop(frontier)
            if not hits:
                if remember(routes):
                    return finish(best, polish=True)
                continue

            if len(hits) <= n - best_score[0] + 2:
                subset = list(routes)
                remaining_hits = hits
                while remaining_hits:
                    degree = Counter(i for _, a, b in remaining_hits for i in (a, b))
                    victim = max(degree, key=lambda i: (degree[i], -areas[i], i))
                    subset[victim] = -1
                    remaining_hits = [
                        (t, a, b) for t, a, b in remaining_hits if victim not in (a, b)
                    ]
                remember(subset)

            t, i, j = hits[0]
            i_parked = t >= len(records[routes[i]][1]) - 1
            j_parked = t >= len(records[routes[j]][1]) - 1
            if (i_parked, priority_index[i]) > (j_parked, priority_index[j]):
                i, j = j, i

            for high, low in ((i, j), (j, i)):
                child = impose(above, routes, high, low)
                if child is None:
                    continue
                next_above, next_routes, moved = child
                next_hits = [
                    (time, a, b) for time, a, b in hits if a not in moved and b not in moved
                ]
                for a in sorted(moved):
                    for b in ids:
                        if a == b or (b in moved and b < a):
                            continue
                        hit = first_hit(next_routes[a], next_routes[b])
                        if hit >= 0:
                            next_hits.append((hit, min(a, b), max(a, b)))
                if next_hits:
                    enqueue(next_above, next_routes, sorted(next_hits), 1 - neg_depth)
                elif remember(next_routes):
                    return finish(best, polish=True)

        working, selected, evictions = best[:], [0] * n, [0] * n
        for trial in range(24 if initial else 12):
            if searches >= budget or step.exhausted():
                break
            i = min(
                (j for j in priority if working[j] < 0),
                key=lambda j: (selected[j], priority_index[j]),
            )
            selected[i] += 1
            if trial % 5 == 4 or solo[i] < 0:
                sequence = long_first if trial % 2 else traffic_first
                candidate = fill(empty, (i,) + tuple(j for j in sequence if j != i))
            else:
                route = solo[i]
                dropped = [j for j, other in enumerate(working) if first_hit(route, other) >= 0]
                if dropped and trial % 3:
                    protected = sorted(dropped, key=lambda j: (-evictions[j], priority_index[j]))
                    remove = set(dropped).difference(protected[:trial % 3])
                    reserved = tuple(
                        other for j, other in enumerate(working) if other >= 0 and j not in remove
                    )
                    alternative = route_for(i, reserved)
                    if alternative >= 0:
                        route = alternative
                        dropped = [
                            j for j, other in enumerate(working)
                            if first_hit(route, other) >= 0
                        ]
                seed = working[:]
                seed[i] = route
                for j in dropped:
                    seed[j] = -1
                    evictions[j] += 1
                sequence = sorted(priority, key=lambda j: (-evictions[j], priority_index[j]))
                candidate = fill(seed, sequence)
            if remember(candidate):
                return finish(best, polish=True)
            working = (
                best[:] if trial % 5 == 4 or score(candidate)[0] < best_score[0] - 2
                else candidate
            )

        if memory["repairs"] < 3 and not step.exhausted():
            memory["repairs"] += 1
            budget = searches + (
                min(340, 80 + 10 * n) if initial else min(170, 45 + 4 * n)
            )
            working, selected = best[:], [0] * n
            seen_repairs = set()
            for trial in range(42 if initial else 22):
                if searches >= budget or step.exhausted():
                    break
                seed = best if trial % 4 == 0 else working
                root = min(
                    (i for i in priority if seed[i] < 0),
                    key=lambda i: (selected[i], priority_index[i]),
                )
                attempt_number = selected[root]
                selected[root] += 1
                mode = trial % 7
                hold = (1, 2, 1, 3, 2, 1, 2)[mode]
                reserved = tuple(route for route in seed if route >= 0)
                direct = route_for(root, reserved, hold)
                if direct < 0 and hold > 1:
                    direct = route_for(root, reserved)

                candidate = list(seed)
                if direct >= 0:
                    candidate[root] = direct
                    sequence = traffic_first
                else:
                    alternatives = []
                    for route in dict.fromkeys(pool[root][:2] + pool[root][-6:]):
                        dropped = []
                        parking_hits = 0
                        for j, other in enumerate(seed):
                            hit = first_hit(route, other)
                            if hit >= 0:
                                dropped.append(j)
                                parking_hits += hit >= len(records[other][1]) - 1
                        alternatives.append((
                            len(dropped), parking_hits, len(records[route][1]), route, dropped,
                        ))
                    alternatives.sort()
                    route, dropped = -1, set()
                    if alternatives:
                        index = attempt_number % min(3, len(alternatives)) if mode in (2, 5) else 0
                        _, _, _, route, victims = alternatives[index]
                        dropped.update(victims)

                    if mode in (3, 4, 5) or route < 0:
                        neighbours = dict.fromkeys(
                            j for i in (root, *sorted(dropped)) for j in adjacent[i]
                            if j != root and seed[j] >= 0 and j not in dropped
                        )
                        dropped.update(list(neighbours)[:1 + mode % 3])
                    if mode == 6 or (route < 0 and not dropped):
                        dropped = {j for j, other in enumerate(seed) if other >= 0}

                    for j in dropped:
                        candidate[j] = -1
                    if mode == 2 and route >= 0:
                        candidate[root] = route
                    if mode in (4, 6):
                        sequence = sorted(
                            ids, key=lambda j: (j not in dropped, parking_pressure[j], priority_index[j])
                        )
                    else:
                        sequence = (root,) + tuple(j for j in traffic_first if j != root)

                pending = tuple(j for j in sequence if candidate[j] < 0)
                key = (tuple(candidate), pending, hold)
                if key in seen_repairs:
                    continue
                seen_repairs.add(key)
                candidate = fill(candidate, pending, hold)
                if remember(candidate):
                    return finish(best, polish=True)
                working = candidate if score(candidate)[0] >= best_score[0] - 2 else best[:]

        if n < 12 or step.exhausted():
            return finish(best)

        do_parking = memory["parking_repairs"] < 2
        if do_parking:
            memory["parking_repairs"] += 1
            budget = searches + (min(210, 75 + 5 * n) if initial else min(125, 48 + 3 * n))
        continuations = {}

        def resume_route(i, parked_route, reserved):
            nonlocal searches
            key = (parked_route, reserved)
            if key in continuations:
                return continuations[key]
            if searches >= budget or step.exhausted():
                return -1
            searches += 1

            lead = records[parked_route][1]
            cut = len(lead) - 1
            table = toolbox.new_table()
            horizon = 0
            for route in reserved:
                j, path = records[route]
                suffix = path[min(cut, len(path) - 1):]
                table.add_path(j, list(suffix))
                horizon = max(horizon, len(suffix) - 1)

            result = -1
            path = table.path(i, lead[-1], cap=4800)
            if path:
                suffix = adjust_goal(i, tuple(path), horizon, table)
                candidate = record(i, lead[:-1] + suffix)
                if all(first_hit(candidate, other) < 0 for other in reserved):
                    result = candidate
            continuations[key] = result
            return result

        def parking_choices(j, previous, probe, reserved, hit):
            path = records[previous][1]
            end = len(path) - 1
            cuts = dict.fromkeys(
                [max(0, end - back) for back in (1, 2, 4, 7, 11, 17, 25)]
                + [max(0, min(end, hit - back)) for back in (1, 4, 8)]
                + [0]
            )
            ranked = []
            considered = set()

            def consider(lead, extra):
                if lead == path or lead in considered or view.dist(j, lead[-1]) >= view.INF:
                    return
                considered.add(lead)
                route = record(j, lead, finished=False)
                clash = first_hit(route, probe)
                ranked.append((
                    clash >= len(lead) - 1, clash >= 0,
                    extra + max(0, end - len(lead) + 1), -len(lead), route,
                ))

            for cut in cuts:
                consider(path[:cut + 1], 0)

            def compatible_choices():
                result = []
                footprints = set()
                for _, _, _, _, route in sorted(ranked):
                    final = records[route][1][-1]
                    cells = frozenset(view.cells(j, final))
                    if cells in footprints:
                        continue
                    if all(first_hit(route, other) < 0 for other in reserved):
                        footprints.add(cells)
                        result.append(route)
                        if len(result) == 3:
                            break
                return result

            choices = compatible_choices()
            if choices and first_hit(choices[0], probe) < 0:
                return choices

            anchor = min(max(0, end - 2), max(0, hit - 1))
            prefix = path[:anchor + 1]
            queue = deque([(prefix[-1],)])
            seen = {prefix[-1]}
            for _ in range(32):
                if not queue:
                    break
                walk = queue.popleft()
                if len(walk) > 1:
                    consider(prefix[:-1] + walk, 2 * (len(walk) - 1))
                if len(walk) == 4:
                    continue
                for pose in view.neighbours(j, walk[-1]):
                    if pose not in seen:
                        seen.add(pose)
                        queue.append(walk + (pose,))
            return compatible_choices()

        seeds = [tuple(best)]
        seen_seeds = set(seeds)
        challenged = [0] * n

        def keep_seed(routes):
            if -1 not in routes:
                return remember(routes)
            key = tuple(routes)
            if key not in seen_seeds and score(routes)[0] >= best_score[0] - 2:
                seen_seeds.add(key)
                seeds.append(key)
                seeds.sort(key=score, reverse=True)
                del seeds[5:]
            return False

        parking_trials = (24 if initial else 14) if do_parking else 0
        for trial in range(parking_trials):
            if searches >= budget or step.exhausted():
                break
            seed = seeds[trial % len(seeds)]
            root = min(
                (i for i in priority if seed[i] < 0),
                key=lambda i: (challenged[i], priority_index[i]),
            )
            attempt_number = challenged[root]
            challenged[root] += 1
            reserved = tuple(route for route in seed if route >= 0)
            direct = route_for(root, reserved)
            if direct >= 0:
                candidate = list(seed)
                candidate[root] = direct
                if keep_seed(fill(candidate, traffic_first)):
                    return finish(best, polish=True)
                continue

            probes = []
            for route in dict.fromkeys(pool[root][:3] + pool[root][-9:]):
                victims = []
                for j, other in enumerate(seed):
                    hit = first_hit(route, other)
                    if hit >= 0:
                        parked = hit >= len(records[other][1]) - 1
                        victims.append((not parked, hit, j))
                victims.sort()
                probes.append((
                    len(victims), len(records[route][1]),
                    sum(clash[0] for clash in victims), route, victims,
                ))
            probes.sort()
            if not probes:
                sequence = (root,) + tuple(i for i in traffic_first if i != root)
                if keep_seed(fill(empty, sequence, hold=1 + attempt_number % 2)):
                    return finish(best, polish=True)
                continue

            _, _, _, probe, victims = probes[attempt_number % min(4, len(probes))]
            if len(victims) > 5:
                continue
            base = list(seed)
            for _, _, j in victims:
                base[j] = -1
            kept = tuple(route for route in base if route >= 0)

            selected_victims = victims[:2]
            if len(victims) > 1 and attempt_number % 3 == 2:
                selected_victims = [victims[1]]
            choices = [
                (j, parking_choices(j, seed[j], probe, kept, hit))
                for _, hit, j in selected_victims
            ]
            parking_orders = []
            for j, variants in choices:
                parking_orders.extend(((j, route),) for route in variants[:2])
            if len(choices) == 2:
                (j, a), (k, b) = choices
                for first in a[:2]:
                    for second in b[:2]:
                        if first_hit(first, second) < 0:
                            parking_orders.append(((j, first), (k, second)))

            parking_orders.sort(key=lambda parked: (
                sum(first_hit(probe, route) >= 0 for _, route in parked),
                -len(parked),
            ))
            plain = base[:]
            plain[root] = probe
            sequence = tuple(j for _, _, j in victims) + traffic_first
            if keep_seed(fill(plain, sequence)):
                return finish(best, polish=True)

            for parked in parking_orders[:4]:
                if searches >= budget or step.exhausted():
                    break
                candidate = base[:]
                for j, route in parked:
                    candidate[j] = route
                reserved = tuple(route for route in candidate if route >= 0)
                if all(first_hit(probe, route) < 0 for route in reserved):
                    candidate[root] = probe
                else:
                    candidate[root] = route_for(root, reserved)
                    if candidate[root] < 0:
                        continue

                orders = (parked, parked[::-1]) if len(parked) == 2 else (parked,)
                for resume_order in orders:
                    resumed = candidate[:]
                    for j, route in resume_order:
                        reserved = tuple(
                            other for k, other in enumerate(resumed) if k != j and other >= 0
                        )
                        restored = resume_route(j, route, reserved)
                        if restored < 0:
                            restored = route_for(j, reserved)
                        resumed[j] = restored
                    if keep_seed(fill(resumed, sequence)):
                        return finish(best, polish=True)

        if n < 16 or memory["traffic_repairs"] >= 2 or step.exhausted():
            return finish(best)

        memory["traffic_repairs"] += 1
        budget = searches + (min(450, 130 + 11 * n) if initial else min(245, 75 + 6 * n))
        stationary = tuple(record(i, (starts[i],), finished=False) for i in ids)
        goal_cells = {}
        for i, choices in enumerate(goals):
            for cells in choices.values():
                for cell in cells:
                    goal_cells[cell] = goal_cells.get(cell, 0) | bits[i]

        def settled(route):
            if route < 0:
                return False
            i, path = records[route]
            return path[-1] in goals[i] or view.dist(i, path[-1]) == 0

        def others(schedule, i):
            return tuple(route for j, route in enumerate(schedule) if j != i and route >= 0)

        def traffic_value(schedule):
            remaining = 0
            arrived = 0
            cost = 0
            for route in schedule:
                i, path = records[route]
                distance = view.dist(i, path[-1])
                remaining += min(view.INF, distance)
                arrived += distance == 0
                cost += len(path) - 1
            return arrived, -remaining, -cost

        def goal_route(i, reserved, previous=-1):
            candidates = dict.fromkeys((solo[i], best[i], *pool[i][:2], *pool[i][-4:]))
            for route in sorted(
                (r for r in candidates if settled(r)),
                key=lambda r: (len(records[r][1]), r),
            ):
                if all(first_hit(route, other) < 0 for other in reserved):
                    return route
            direct = route_for(i, reserved)
            if settled(direct):
                return direct
            if previous >= 0 and len(records[previous][1]) > 1:
                restored = resume_route(i, previous, reserved)
                if settled(restored):
                    return restored
            return -1

        def pocket(i, previous, reserved, variant):
            if step.exhausted():
                return -1

            path = records[previous][1]
            hits = [first_hit(previous, other) for other in reserved]
            hit = min((t for t in hits if t >= 0), default=-1)
            if hit < 0:
                return previous

            table = toolbox.new_table()
            horizon = 0
            for other in reserved:
                j, route = records[other]
                table.add_path(j, list(route))
                horizon = max(horizon, len(route) - 1)

            end = len(path) - 1
            cuts = dict.fromkeys((hit, max(0, hit - 2), min(hit, end), max(0, min(hit, end) - 5), 0))
            ranked = []
            tested = set()

            # Enumerate short walks on the static map and test their timing
            # against the retained traffic, including the wait at the endpoint.
            for cut in cuts:
                if step.exhausted():
                    break
                index = min(cut, end)
                anchor = path[index]
                prefix = path[:index] + (anchor,) * (cut - index + 1)
                queue = deque([(anchor,)])
                seen = {anchor}

                for _ in range(36):
                    if not queue:
                        break
                    walk = queue.popleft()
                    pose = walk[-1]
                    depth = len(walk) - 1
                    if depth < 5:
                        for following in view.neighbours(i, pose):
                            if following not in seen:
                                seen.add(following)
                                queue.append(walk + (following,))
                    arrival = cut + depth
                    key = (pose, arrival)
                    if key in tested:
                        continue
                    distance = view.dist(i, pose)
                    if distance >= view.INF:
                        continue
                    if not table.step_ok(i, pose, pose, max(arrival, horizon)):
                        tested.add(key)
                        continue
                    if not all(
                        table.step_ok(i, a, b, t)
                        for t, (a, b) in enumerate(zip(walk, walk[1:]), cut)
                    ):
                        continue
                    tested.add(key)
                    if not all(
                        table.step_ok(i, pose, pose, t)
                        for t in range(arrival, horizon)
                    ):
                        continue

                    occupied_goals = 0
                    for cell in view.cells(i, pose):
                        occupied_goals |= goal_cells.get(cell, 0)
                    pressure = (occupied_goals & ~bits[i]).bit_count()
                    detour = max(0, distance - view.dist(i, anchor))
                    ranked.append((
                        distance != 0, 3 * pressure + depth + detour,
                        distance, depth, -cut, prefix[:-1] + walk,
                    ))
                if len(ranked) >= 5:
                    break

            if all(first_hit(stationary[i], other) < 0 for other in reserved):
                pose = starts[i]
                occupied_goals = 0
                for cell in view.cells(i, pose):
                    occupied_goals |= goal_cells.get(cell, 0)
                pressure = (occupied_goals & ~bits[i]).bit_count()
                distance = distances[i]
                ranked.append((distance != 0, 3 * pressure, distance, 0, 0, (pose,)))

            options = []
            endpoints = set()
            for entry in sorted(ranked):
                lead = entry[-1]
                if lead[-1] in endpoints:
                    continue
                route = record(i, lead, finished=False)
                if all(first_hit(route, other) < 0 for other in reserved):
                    endpoints.add(lead[-1])
                    options.append(route)
                    if len(options) == 2:
                        break
            return options[variant % len(options)] if options else -1

        def park_omitted(routes):
            result = list(routes)
            for i in priority:
                if result[i] >= 0 or step.exhausted():
                    continue
                reserved = others(result, i)
                route = goal_route(i, reserved)
                if route < 0:
                    route = pocket(i, stationary[i], reserved, 0)
                result[i] = route

            parked = deque()
            for i in ids:
                if result[i] < 0:
                    result[i] = stationary[i]
                if result[i] == stationary[i]:
                    parked.append(i)
            while parked:
                i = parked.popleft()
                for j in ids:
                    if result[j] != stationary[j] and first_hit(result[i], result[j]) >= 0:
                        result[j] = stationary[j]
                        parked.append(j)
            return result

        def finish_pending(schedule, sequence):
            for i in sequence:
                if searches >= budget or step.exhausted():
                    break
                current = schedule[i]
                if not settled(current):
                    route = goal_route(i, others(schedule, i), current)
                    if route >= 0:
                        schedule[i] = route
            return schedule

        beam = []
        seen_schedules = set()

        def keep_schedule(schedule):
            key = tuple(schedule)
            if key in seen_schedules:
                return
            seen_schedules.add(key)
            beam.append((traffic_value(key), key))
            beam.sort(reverse=True)
            del beam[7:]

        warm = park_omitted(best)
        keep_schedule(warm)
        keep_schedule(finish_pending(warm[:], priority))
        if beam[0][0][0] == n:
            return finish(beam[0][1], polish=True)
        if len(seeds) > 1 and searches < budget:
            keep_schedule(park_omitted(seeds[1]))
        if beam[0][0][0] == n:
            return finish(beam[0][1], polish=True)

        attempts = Counter()
        requested = Counter()
        for trial in range(48 if initial else 29):
            if searches >= budget or step.exhausted():
                break
            _, seed = beam[trial % len(beam)]
            missing = [i for i in priority if not settled(seed[i])]
            root = min(missing, key=lambda i: (
                attempts[seed, i], requested[i], priority_index[i],
            ))
            attempt_number = attempts[seed, root]
            attempts[seed, root] += 1
            requested[root] += 1
            reserved = others(seed, root)

            direct = goal_route(root, reserved, seed[root])
            if direct >= 0:
                revised = list(seed)
                revised[root] = direct
                keep_schedule(finish_pending(revised, traffic_first))
                if beam[0][0][0] == n:
                    return finish(beam[0][1], polish=True)
                continue

            routes = dict.fromkeys((solo[root], best[root], *pool[root][:4], *pool[root][-7:]))
            proposals = []
            wait = (0, 3, 6, 10)[(trial + attempt_number) % 4]
            for route in routes:
                if not settled(route):
                    continue
                path = records[route][1]
                options = (route,)
                if wait:
                    delayed = record(root, (starts[root],) * wait + path, finished=False)
                    options = (route, delayed)
                for option in options:
                    hits = []
                    for j in ids:
                        if j != root:
                            hit = first_hit(option, seed[j])
                            if hit >= 0:
                                hits.append((hit, j))
                    if len(hits) <= 6:
                        proposals.append((
                            len(hits), sum(t < 2 for t, _ in hits),
                            len(records[option][1]), option, hits,
                        ))
            proposals.sort()
            if not proposals:
                continue

            first = (trial // max(1, len(beam)) + attempt_number) % min(4, len(proposals))
            for index in dict.fromkeys((first, 0)):
                if step.exhausted() or searches >= budget:
                    break
                _, _, _, route, hits = proposals[index]
                displaced = sorted(hits, key=lambda pair: (pair[0], -areas[pair[1]], pair[1]))
                revised = list(seed)
                revised[root] = route
                for _, j in displaced:
                    revised[j] = -1

                displaced_order = displaced[::-1] if (trial + index) % 4 == 3 else displaced
                for _, j in displaced_order:
                    reserved = others(revised, j)
                    replacement = goal_route(j, reserved)
                    if replacement < 0:
                        replacement = pocket(j, seed[j], reserved, (trial + index) % 2)
                    if replacement < 0:
                        break
                    revised[j] = replacement
                else:
                    keep_schedule(revised)
                    sequence = tuple(j for _, j in displaced) + traffic_first
                    keep_schedule(finish_pending(revised[:], sequence))
                    if beam[0][0][0] == n:
                        return finish(beam[0][1], polish=True)
                    break

        original, _, original_count = finish(best)
        end = safe_prefix(starts, original)[-1]

        def endpoint_value(poses):
            remaining = tuple(view.dist(i, poses[i]) for i in ids)
            return sum(distance == 0 for distance in remaining), -sum(remaining)

        original_value = endpoint_value(end)
        for (arrived, _, _), schedule in beam:
            paths = tuple(records[route][1] for route in schedule)
            terminal = tuple(path[-1] for path in paths)
            if endpoint_value(terminal) > original_value:
                return paths, nominal, arrived

        return original, nominal, original_count

    def safe_prefix(starts, routes):
        active = tuple(i for i in ids if routes[i] is not None)
        states = [starts]
        if not active:
            return states

        stationary = None
        if len(active) < n:
            stationary = toolbox.new_table()
            for i in ids:
                if routes[i] is None:
                    stationary.add_path(i, [starts[i]])

        ends = tuple(0 if route is None else len(route) - 1 for route in routes)
        for t in range(max(ends)):
            current = states[-1]
            following = tuple(
                starts[i] if route is None else route[min(t + 1, ends[i])]
                for i, route in enumerate(routes)
            )
            if stationary is not None and any(
                not stationary.step_ok(i, current[i], following[i], t) for i in active
            ):
                break
            states.append(following)
        return states

    def staging_options(starts, nominal, routes):
        small = n <= 8
        requesters = sorted(
            (i for i in ids if nominal[i] is not None and len(nominal[i]) > 1),
            key=lambda i: (routes[i] is not None, -areas[i], i),
        )
        parked = []
        for j in ids:
            table = toolbox.new_table()
            table.add_path(j, [starts[j]])
            parked.append(table)

        pairs = []
        for rank, i in enumerate(requesters[:8]):
            path = nominal[i]
            horizon = min(len(path) - 1, 36 if small else 16)
            for j in ids:
                if i == j:
                    continue
                for t in range(horizon):
                    if not parked[j].step_ok(i, path[t], path[t + 1], t):
                        pairs.append((routes[i] is not None, t, rank, i, j))
                        break
        pairs.sort()

        pockets, traffic = {}, {}
        candidates = []
        for planned, hit, rank, i, j in pairs[:(10 if small else 6)]:
            if j not in pockets:
                table = toolbox.new_table()
                for k in ids:
                    if k != j:
                        table.add_path(k, [starts[k]])
                start = starts[j]
                parents = {start: None}
                queue = deque([(start, 0)])
                reachable = []
                for _ in range(152 if small else 68):
                    if not queue:
                        break
                    pose, depth = queue.popleft()
                    if depth:
                        reachable.append((pose, depth))
                    if depth >= (12 if small else 7):
                        continue
                    for following in view.neighbours(j, pose):
                        if following not in parents and table.step_ok(j, pose, following, 0):
                            parents[following] = pose
                            queue.append((following, depth + 1))
                pockets[j] = parents, reachable

            path = nominal[i]
            if i not in traffic:
                table = toolbox.new_table()
                table.add_path(i, list(path))
                traffic[i] = table
            table = traffic[i]
            parents, reachable = pockets[j]
            last = min(len(path) - 1, hit + (24 if small else 12))
            before = view.dist(j, starts[j])
            ranked = []
            for pose, depth in reachable:
                distance = view.dist(j, pose)
                if distance >= view.INF:
                    continue
                interference = sum(
                    not table.step_ok(j, pose, pose, t) for t in range(last + 1)
                )
                detour = max(0, distance - before)
                ranked.append((interference, depth + detour, depth, pose))

            seen = set()
            for interference, cost, depth, pose in sorted(ranked):
                cells = frozenset(view.cells(j, pose))
                if cells in seen:
                    continue
                seen.add(cells)
                walk = [pose]
                while parents[walk[-1]] is not None:
                    walk.append(parents[walk[-1]])
                candidates.append((
                    planned, interference, hit, rank, cost, depth, i, j,
                    tuple(reversed(walk)),
                ))
                if len(seen) >= (3 if small else 2):
                    break

        tried_pockets = set()
        for _, _, _, _, _, _, i, j, walk in sorted(candidates):
            key = (j, walk[-1])
            if key not in tried_pockets:
                tried_pockets.add(key)
                yield i, j, walk

    def recover(starts, routes, nominal, count, states):
        origin_distances = tuple(view.dist(i, starts[i]) for i in ids)

        def value(prefix, coverage):
            distances = tuple(view.dist(i, prefix[-1][i]) for i in ids)
            progress = sum(
                before - after for before, after in zip(origin_distances, distances)
                if before < view.INF and after < view.INF
            )
            return (
                coverage == n, sum(distance == 0 for distance in distances),
                progress, coverage, len(prefix),
            )

        best = routes, count, states
        best_value = value(states, count)
        limit = 6 if n <= 8 else 3
        for trial, (i, j, walk) in enumerate(staging_options(starts, nominal, routes)):
            if trial >= limit or step.exhausted():
                break
            prefix = [starts[:j] + (pose,) + starts[j + 1:] for pose in walk]
            staged = prefix[-1]
            suffix, _, coverage = plan(staged, requester=i)
            following = prefix[:-1] + safe_prefix(staged, suffix)
            candidate_value = value(following, coverage)
            if candidate_value > best_value:
                combined = []
                for k, path in enumerate(suffix):
                    lead = tuple(state[k] for state in prefix)
                    if path is not None:
                        combined.append(lead + path[1:])
                    else:
                        combined.append(lead if k == j else None)
                best = tuple(combined), coverage, following
                best_value = candidate_value
            if coverage == n:
                break
        return best

    memory["calls"] += 1
    calls = memory["calls"]
    time = step.time
    tried = memory["tried"]
    complete = memory["complete"]
    partial = memory["partial"]
    visits = 0
    starts = None
    next_poses = None

    if (
        not fixed or not tried
        or (step.pose(0), step.pose(n - 1)) in memory["probes"]
    ):
        starts = tuple(step.pose(i) for i in ids)
        next_poses = complete.get(starts, partial.get(starts))
        if not fixed and next_poses is None:
            seen = memory["visits"]
            if len(seen) >= 4096 and starts not in seen:
                seen.clear()
            visits = seen[starts] = seen.get(starts, 0) + 1

    if starts is not None and next_poses is None and starts not in tried and len(tried) < 7:
        initial = not tried
        at_resume = starts == memory["resume"]
        due = initial or (
            not fixed and (
                (at_resume and calls + 28 >= memory["retry_at"])
                or (
                    calls >= memory["retry_at"]
                    and (time >= memory["depth"] + 5 or visits > 1 or calls >= memory["retry_at"] + 192)
                )
            )
        )
        if due and not step.exhausted():
            tried.add(starts)
            memory.update(depth=time, retry_at=calls + 40)
            routes, nominal, count = plan(starts, initial=initial)
            states = safe_prefix(starts, routes)
            if (
                count < n and n > 1 and memory["staging"] < 3
                and (initial or at_resume or len(tried) in (3, 5))
                and not step.exhausted()
                and any(path is None for path in routes)
            ):
                memory["staging"] += 1
                routes, count, states = recover(starts, routes, nominal, count, states)

            if count or any(path is not None for path in routes):
                departures = []
                for path in routes:
                    moves = {}
                    if path is not None:
                        for t, (here, there) in enumerate(zip(path, path[1:])):
                            if here != there:
                                moves.setdefault(here, []).append(t)
                    departures.append(moves)
                memory["guide"] = (time, routes, departures)

            partial.clear()
            edges = complete if count == n else partial
            terminal = states[-1]
            for here, there in reversed(tuple(zip(states, states[1:]))):
                if here != there and here != terminal:
                    edges.setdefault(here, there)
            memory["resume"] = terminal if count < n and terminal != starts else None
            memory["probes"] = {
                (state[0], state[-1]) for edges in (complete, partial) for state in edges
            }
            next_poses = complete.get(starts, partial.get(starts))

    if next_poses is not None and all(step.assigned(i) == next_poses[i] for i in fixed):
        def follow(i, depth):
            assigned = step.assigned(i)
            if assigned is not None:
                return assigned == next_poses[i]
            if depth >= 64 or step.exhausted():
                return False
            pose = next_poses[i]
            ok, blockers = step.check(i, pose)
            if not ok:
                return False
            step.assign(i, pose)
            return all(follow(j, depth + 1) for j in blockers)

        mark = step.mark()
        if all(follow(i, 0) for i in order):
            return
        step.undo(mark)

    guide = memory["guide"]
    offset = -1 if guide is None else time - guide[0]
    remaining = 0

    def preferred_pose(i, here):
        if next_poses is not None:
            return next_poses[i]
        if offset < 0 or guide[1][i] is None:
            return None
        path = guide[1][i]
        end = len(path) - 1
        at = min(offset, end)
        if path[at] == here:
            return path[min(at + 1, end)]
        if offset <= end + 2:
            for shift in (1, -1, 2, -2):
                index = at + shift
                if 0 <= index < end and path[index] == here and path[index + 1] != here:
                    return path[index + 1]
        if offset <= end + 8:
            departures = guide[2][i].get(here)
            if departures:
                k = bisect_left(departures, offset)
                nearby = departures[max(0, k - 1):k + 1]
                index = min(nearby, key=lambda t: (abs(offset - t), -t))
                if abs(offset - index) <= 8:
                    return path[index + 1]
        return None

    def attempt(i, pose, rest, depth, may_clear):
        nonlocal remaining
        remaining -= 1
        ok, blockers = step.check(i, pose)
        if ok:
            if (blockers or rest) and step.exhausted():
                return False
            mark = step.mark()
            step.assign(i, pose)
        else:
            if (
                not may_clear or remaining <= 0 or step.exhausted()
                or not step.sweepers(i, pose)
            ):
                return False
            wait_ok, wait_blockers = step.check(i, step.pose(i))
            if not wait_ok or wait_blockers or step.exhausted():
                return False
            mark = step.mark()
            blockers = step.clear(i, pose)

        if blockers is not None:
            if len(blockers) > 1:
                blockers = sorted(blockers, key=lambda j: (-areas[j], j))
            if resolve(tuple(blockers) + rest, depth + 1, True):
                return True
        step.undo(mark)
        return False

    def resolve(pending, depth, required):
        while pending and step.assigned(pending[0]) is not None:
            pending = pending[1:]
        if not pending:
            return True
        if depth >= 64 or remaining <= 0 or step.exhausted():
            return False

        i, rest = pending[0], pending[1:]
        here = step.pose(i)
        preferred = preferred_pose(i, here)
        if preferred is not None and (not required or preferred != here):
            may_clear = not required and preferred[2] != here[2]
            if attempt(i, preferred, rest, depth, may_clear):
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
            may_clear = not required and option["turn"] and option["dist"] < distance
            if attempt(i, pose, rest, depth, may_clear):
                return True
        return False

    if fixed:
        blockers = {
            j for i in fixed for j in step.blockers_of(i) if step.assigned(j) is None
        }
        remaining = 128
        if not resolve(tuple(sorted(blockers, key=lambda j: (-areas[j], j))), 0, True):
            return

    for i in order:
        if step.exhausted():
            return
        if step.assigned(i) is None:
            remaining = 72
            resolve((i,), 0, False)
