import heapq
import random


memory = {}


def generate(order, step, view):
    order = tuple(order)
    if not order:
        return

    n = step.n_agents
    now = step.time
    here = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())
    agents = view.agents
    tb = view.toolbox
    inf = view.INF

    previous = memory.get("frame")
    if previous is not None:
        old_time, old_poses = previous
        if now < old_time or now > old_time + 1 or (
            now == old_time and here != old_poses
        ):
            for key in (
                "commit", "partial", "schedule_at", "recover_at", "history",
                "progress", "promote", "cleared", "leaders", "leader", "focus",
                "repair_at", "repair_misses", "repair_seed",
            ):
                memory.pop(key, None)
    memory["frame"] = (now, here)

    def replay(routes):
        targets = [route[min(1, len(route) - 1)] for route in routes]
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        def place_target(i):
            assigned = step.assigned(i)
            if assigned is not None:
                return assigned == targets[i]
            ok, blockers = step.check(i, targets[i])
            if not ok or (blockers and step.exhausted()):
                return False
            step.assign(i, targets[i])
            for j in blockers:
                if step.assigned(j) is None:
                    if step.exhausted() or not place_target(j):
                        return False
            return True

        mark = step.mark()
        for i in fixed:
            for j in step.blockers_of(i):
                if step.assigned(j) is None:
                    if step.exhausted() or not place_target(j):
                        step.undo(mark)
                        return False
        for i in order:
            if not place_target(i):
                step.undo(mark)
                return False
        return True

    base = None
    commit = memory.get("commit")
    if commit is not None:
        start, routes, extend_at = commit
        offset = now - start
        if offset >= 0:
            positions = [min(offset, len(route) - 1) for route in routes]
            if all(routes[i][positions[i]] == here[i] for i in order):
                base = [route[positions[i]:] for i, route in enumerate(routes)]
                if fixed or extend_at is None or (
                    now < extend_at and any(len(route) > 1 for route in base)
                ):
                    if replay(base):
                        return
                    base = None
        if base is None and not fixed:
            memory.pop("commit", None)

    distances = tuple(view.dist(i, pose) for i, pose in enumerate(here))
    active = [i for i in order if 0 < distances[i] < inf]
    if not fixed and all(d == 0 for d in distances):
        return

    history = memory.setdefault("history", [])
    total = sum(distances)
    if not history or history[-1][0] != now:
        history.append((now, here, total))
        history[:] = [entry for entry in history[-12:] if entry[0] >= now - 14]

    settled = distances.count(0)
    best_total, best_settled, improved_at = memory.get(
        "progress", (total, settled, now)
    )
    if total < best_total or settled > best_settled:
        improved_at = now
    memory["progress"] = (
        min(total, best_total), max(settled, best_settled), improved_at
    )
    repeats = sum(poses == here for _, poses, _ in history[:-1])
    recent = history[-5:-1]
    recovering = repeats > 0 or (
        len(recent) == 4 and total >= min(entry[2] for entry in recent)
    )
    stalled = (
        len(history) >= 9
        and (repeats >= 2 or total >= min(entry[2] for entry in history[:-5]))
    ) or now - improved_at >= 12

    def first_conflict(table, i, pose, limit):
        for tick in range(limit):
            if not table.step_ok(i, pose, pose, tick):
                return tick
        return limit

    def route_ok(table, i, route, through=0):
        end = len(route) - 1
        return all(
            table.step_ok(i, route[min(tick, end)], route[min(tick + 1, end)], tick)
            for tick in range(max(end, through) + 1)
        )

    def reservations(kept, pending=(), hold_ticks=1):
        table = tb.new_table()
        for j, route in kept.items():
            table.add_path(j, route)
        for j in pending:
            table.hold(j, here[j], hold_ticks)
        return table

    def goal_data():
        if "goals" not in memory:
            goals = []
            for i in range(n):
                x, y, h = agents[i]["goal"]
                poses = ((x, y, k) for k in (range(4) if h is None else (h,)))
                goals.append({
                    p: frozenset(view.cells(i, p))
                    for p in poses if view.fits(i, p)
                })
            memory["goals"] = goals
            memory["footprints"] = [
                tuple(dict.fromkeys(cells.values())) for cells in goals
            ]
        return memory["goals"], memory["footprints"]

    def goal_end(i, route, table, pending, domains, through, detour):
        goals, _ = goal_data()

        def allowed(pose):
            footprint = goals[i][pose]
            changes = []
            for j in pending:
                choices = domains[j]
                if choices:
                    clear = tuple(cells for cells in choices if footprint.isdisjoint(cells))
                    if not clear:
                        return None, j
                    if len(clear) < len(choices):
                        changes.append((j, clear))
            return changes, None

        def can_park(pose, arrival):
            return all(
                table.step_ok(i, pose, pose, tick)
                for tick in range(arrival, max(arrival, through) + 1)
            )

        changes, competitor = allowed(route[-1])
        if changes is not None or agents[i]["goal"][2] is not None:
            return route, changes, competitor

        for direction in (1, -1):
            trial = list(route)
            for _ in range(3):
                x, y, h = trial[-1]
                pose = (x, y, (h + direction) % 4)
                tick = len(trial) - 1
                if pose not in view.neighbours(i, trial[-1]):
                    break
                if not table.step_ok(i, trial[-1], pose, tick):
                    break
                trial.append(pose)
                changes, _ = allowed(pose)
                if changes is not None and can_park(pose, tick + 1):
                    return trial, changes, None

        if not detour or agents[i]["motion"] != "forward_rotate":
            return route, None, competitor

        endings = {}
        for pose in goals[i]:
            changes, _ = allowed(pose)
            if changes is not None:
                endings[pose] = changes
        if not endings:
            return route, None, competitor

        cache = memory.setdefault("approaches", {})
        key = (i, tuple(endings))
        toward = cache.get(key)
        if toward is None:
            toward = dict.fromkeys(endings)
            frontier = list(endings)
            directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
            for _ in range(15):
                following = []
                for pose in frontier:
                    x, y, h = pose
                    dx, dy = directions[h]
                    predecessors = (
                        (x - dx, y - dy, h),
                        (x, y, (h + 1) % 4),
                        (x, y, (h - 1) % 4),
                    )
                    for p in predecessors:
                        if p not in toward and view.fits(i, p):
                            if pose in view.neighbours(i, p):
                                toward[p] = pose
                                following.append(p)
                if not following or len(toward) >= 640:
                    break
                frontier = following
            cache[key] = toward

        best = None
        for offset in range(len(route) - 1, max(-1, len(route) - 17), -1):
            pose = route[offset]
            if pose not in toward:
                continue
            tail = [pose]
            while toward[tail[-1]] is not None:
                tail.append(toward[tail[-1]])
            arrival = offset + len(tail) - 1
            if best is not None and arrival >= best[0]:
                continue
            if can_park(tail[-1], arrival) and all(
                table.step_ok(i, a, b, offset + tick)
                for tick, (a, b) in enumerate(zip(tail, tail[1:]))
            ):
                best = (arrival, list(route[:offset]) + tail, endings[tail[-1]])
        if best is not None:
            return best[1], best[2], None
        return route, None, competitor

    def plan_schedule():
        goals, footprints = goal_data()
        seed = now * 1000003 + view.width * 101 + view.height
        for x, y, h in here:
            seed = (seed * 65599 + x * 101 + y * 5 + h) & 0xFFFFFFFFFFFFFFFF
        rng = random.Random(seed)
        longest = max((distances[i] for i in active), default=0)
        cap = max(1600, min(6500, 64 * (longest + 8)))

        def score(routes):
            return (
                sum(r is not None and distances[i] != 0 for i, r in enumerate(routes)),
                sum(r is not None for r in routes),
                -sum(len(r) for r in routes if r is not None),
            )

        def prioritized(sequence, holds, budget, clearance):
            kept = {}
            domains = footprints[:]
            failure = None
            through = holds - 1
            for position, i in enumerate(sequence):
                pending = [j for j in sequence if j != i and j not in kept]
                table = reservations(kept, pending, holds)
                route = table.path(i, here[i], budget)
                if not route:
                    failure = failure or (i, None)
                    continue
                route, changes, competitor = goal_end(
                    i, route, table, pending, domains, through, False
                )
                if changes is None:
                    failure = failure or (i, competitor)
                    continue
                kept[i] = route
                through = max(through, len(route) - 1)
                for j, allowed in changes:
                    domains[j] = allowed

                if clearance and len(route) > 1:
                    lead = reservations({i: route[:7]})
                    sequence[position + 1:] = sorted(
                        sequence[position + 1:],
                        key=lambda j: first_conflict(lead, j, here[j], 6),
                    )
                    clearance = False
            return [kept.get(i) for i in range(n)], failure

        sequence = sorted(
            order, key=lambda i: (-agents[i]["area"], len(footprints[i]), -distances[i])
        )
        promote = memory.get("promote")
        if promote in sequence:
            sequence.remove(promote)
            sequence.insert(0, promote)
        tried = set()
        best = best_score = next_promote = first_missing = None
        attempts = 4 if now == 0 else 2
        for trial in range(attempts + int(recovering)):
            clearance = trial == attempts
            if clearance:
                phase = now // 4
                holds = 3 + phase % 2
                budget = min(6000, 2 * cap)
                if active and phase % 2:
                    leader = active[(phase + repeats) % min(3, len(active))]
                    sequence.remove(leader)
                    sequence.insert(0, leader)
            else:
                holds = 2 if trial == 0 else 1
                budget = cap if trial == 0 else min(9000, 2 * cap)
                if (tuple(sequence), holds) in tried:
                    sequence = list(order)
                    rng.shuffle(sequence)
                    if trial % 2 == 0:
                        sequence.sort(key=lambda i: -agents[i]["area"])
            tried.add((tuple(sequence), holds))
            routes, failure = prioritized(sequence[:], holds, budget, clearance)
            if failure is None:
                return routes, True
            failed, competitor = failure
            promote = failed if competitor is None else competitor
            quality = score(routes)
            if best_score is None or quality > best_score:
                best, best_score = routes, quality
                next_promote, first_missing = promote, failed
            sequence.remove(promote)
            sequence.insert(0 if competitor is None else sequence.index(failed), promote)

        memory["promote"] = next_promote
        if now != 0 and not stalled and repeats < 2:
            return best, False

        routes = best[:]
        attempts_by_agent = [0] * n
        single = [None] * n
        inserted = []
        budget = min(4600, max(1800, cap))

        def find(i, kept, holds):
            pending = [j for j in order if j != i and j not in kept]
            table = reservations({j: routes[j] for j in order if j in kept})
            domains = footprints[:]
            through = holds - 1
            for j in kept:
                route = routes[j]
                through = max(through, len(route) - 1)
                cells = goals[j][route[-1]]
                for k in pending:
                    domains[k] = tuple(foot for foot in domains[k] if cells.isdisjoint(foot))
            for j in pending:
                table.hold(j, here[j], 1 + first_conflict(table, j, here[j], holds - 1))
            route = table.path(i, here[i], budget)
            if route:
                route, changes, _ = goal_end(i, route, table, pending, domains, through, True)
                if changes is not None:
                    return route, table, through
            return None, table, through

        for trial in range(min(18, 6 + n)):
            missing = [i for i in order if routes[i] is None]
            i = min(
                missing,
                key=lambda j: (
                    attempts_by_agent[j], j != first_missing, -agents[j]["area"], -distances[j]
                ),
            )
            attempts_by_agent[i] += 1
            parked = {j for j in order if routes[j] is not None}
            route = None
            evict = ()
            if trial > 0 and (len(missing) <= 5 or trial % 2 == 0):
                route, _, _ = find(i, parked, 1)

            if route is None:
                kept = set(inserted[-3:]).intersection(parked)
                if trial % 4 == 2:
                    others = [j for j in order if j in parked and j not in kept]
                    rng.shuffle(others)
                    kept.update(others[:3])
                if trial % 4 == 3:
                    kept.clear()
                holds = (1, 3, 2, 5)[trial % 4]
                witness, table, through = find(i, kept, holds)
                if witness is None and (kept or holds > 1):
                    kept.clear()
                    witness, table, through = find(i, kept, 1)
                if witness is None:
                    continue

                candidates = [witness]
                for delay in (2 + trial % 3, 6 + trial % 4):
                    shifted = [here[i]] * delay + list(witness)
                    if route_ok(table, i, shifted, through):
                        candidates.append(shifted)

                best_insert = None
                for candidate in candidates:
                    conflicts = []
                    for j in order:
                        if j not in parked or j in kept:
                            continue
                        other = routes[j]
                        entry = single[j]
                        if entry is None or entry[0] is not other:
                            entry = single[j] = (other, reservations({j: other}))
                        if not route_ok(entry[1], i, candidate, len(other) - 1):
                            conflicts.append(j)
                    quality = (
                        len(conflicts), sum(agents[j]["area"] for j in conflicts), len(candidate)
                    )
                    if best_insert is None or quality < best_insert:
                        best_insert, route, evict = quality, candidate, conflicts
                    if not conflicts:
                        break

            for j in evict:
                routes[j] = None
            routes[i] = route
            inserted.append(i)
            if not evict and len(missing) == 1:
                return routes, True
            quality = score(routes)
            if quality > best_score:
                best, best_score = routes[:], quality

        return best, False

    def repair(seed_routes, carried, allow_prefix):
        # Route ids let all branches reuse the same pairwise conflict tests.
        records = []
        route_ids = {}
        tables = {}
        collisions = {}
        ranking = {i: index for index, i in enumerate(order)}

        def intern(i, route):
            route = tuple(route)
            key = (i, route)
            index = route_ids.get(key)
            if index is None:
                index = len(records)
                xs, ys, _ = zip(*route)
                # Include the entire body sweep around the pivot in the bounds.
                margin = 2 if agents[i]["area"] == 1 else (
                    agents[i]["length"] + agents[i]["width"]
                )
                box = (
                    min(xs) - margin, max(xs) + margin,
                    min(ys) - margin, max(ys) + margin,
                )
                records.append((i, route, box))
                route_ids[key] = index
            return index

        def conflict(a, b):
            if a > b:
                a, b = b, a
            key = (a, b)
            if key in collisions:
                return collisions[key]
            i, route, box = records[a]
            j, other, other_box = records[b]
            result = None
            if (
                box[0] <= other_box[1] and other_box[0] <= box[1]
                and box[2] <= other_box[3] and other_box[2] <= box[3]
            ):
                table = tables.get(a)
                if table is None:
                    table = tables[a] = reservations({i: route})
                end = len(other) - 1
                last = max(len(route) - 1, end)
                parked = not table.step_ok(j, other[-1], other[-1], last)
                for tick in range(last):
                    if not table.step_ok(j, other[min(tick, end)], other[min(tick + 1, end)], tick):
                        result = (tick, parked)
                        break
                if result is None and parked:
                    result = (last, True)
            collisions[key] = result
            return result

        def members(mask):
            while mask:
                bit = mask & -mask
                yield bit.bit_length() - 1
                mask ^= bit

        def solo(i):
            route = [here[i]]
            for remaining in range(distances[i] - 1, -1, -1):
                pose = next(
                    (p for p in view.neighbours(i, route[-1])
                     if view.dist(i, p) == remaining),
                    None,
                )
                if pose is None:
                    return None
                route.append(pose)
            return route

        agenda = []
        seen = set()
        serial = 0
        searches = min(72, max(18, 3 * n))
        best_prefix = None
        prefix_score = None

        def offer(paths, below, above, depth):
            nonlocal serial, best_prefix, prefix_score
            paths = tuple(paths)
            key = (paths, below)
            if key in seen:
                return None
            seen.add(key)
            hits = []
            for i in range(n):
                for j in range(i):
                    hit = conflict(paths[i], paths[j])
                    if hit is not None:
                        hits.append((j, i, hit[0], hit[1]))
            if not hits:
                return tuple(records[p][1] for p in paths)

            end = min(12, min(hit[2] for hit in hits))
            if allow_prefix and end >= 4:
                routes = tuple(records[p][1] for p in paths)
                prefixes = tuple(route[:end + 1] for route in routes)
                after = [view.dist(i, r[-1]) for i, r in enumerate(prefixes)]
                gain = total - sum(after)
                arrivals = after.count(0) - settled
                if gain >= 4 and arrivals >= 0:
                    large_progress = sum(
                        agents[i]["area"] > 1 and after[i] < distances[i]
                        for i in order
                    )
                    score = (arrivals, large_progress, gain, end)
                    if prefix_score is None or score > prefix_score:
                        prefix_score = score
                        best_prefix = (prefixes, routes, end)

            parked = sum(hit[3] for hit in hits)
            cost = sum(len(records[p][1]) - 1 for p in paths)
            score = (len(hits) + 2 * parked, parked, cost + 2 * depth)
            serial += 1
            heapq.heappush(agenda, (score, serial, paths, below, above, hits, depth))
            return None

        def replan(i, paths, required, above):
            nonlocal searches
            if searches <= 0:
                return None
            searches -= 1
            required = sorted(
                members(required),
                key=lambda j: (
                    conflict(paths[i], paths[j]) is None,
                    -above[j].bit_count(),
                    ranking[j],
                ),
            )
            # Reserve a compatible set, then check every required route.
            kept = {}
            for j in required:
                if all(conflict(paths[j], paths[k]) is None for k in kept):
                    kept[j] = records[paths[j]][1]
            table = reservations(kept)
            cap = min(5200, max(1350, 74 * (distances[i] + 12)))
            route = table.path(i, here[i], cap)
            if route:
                candidate = intern(i, route)
                if all(conflict(candidate, paths[j]) is None for j in required):
                    return candidate
            return None

        def prioritize(paths, below, above, high, low):
            higher = above[high] | (1 << high)
            lower = below[low] | (1 << low)
            next_below, next_above = list(below), list(above)
            for i in members(higher):
                next_below[i] |= lower
            for i in members(lower):
                next_above[i] |= higher

            changed = list(paths)
            affected = sorted(
                members(lower), key=lambda i: (next_above[i].bit_count(), ranking[i])
            )
            for i in affected:
                required = next_above[i]
                if any(conflict(changed[i], changed[j]) is not None for j in members(required)):
                    candidate = replan(i, changed, required, next_above)
                    if candidate is None:
                        return None
                    changed[i] = candidate
            return changed, tuple(next_below), tuple(next_above)

        def delay_route(paths, below, above, i, j, tick):
            route = records[paths[i]][1]
            other = records[paths[j]][1]
            last = len(route) - 2
            if last < 0:
                return None
            parking = min(tick, last)
            wait_at = tuple(dict.fromkeys((
                parking, max(0, parking - 3), min(4, last), 0, last // 2,
            )))
            delays = tuple(dict.fromkeys((
                2, 5, 9, min(34, max(12, len(other) - tick + 2)),
            )))
            required = (above[i] | below[i]) & ~(1 << j)
            for delay in delays:
                for offset in wait_at:
                    trial = route[:offset + 1] + (route[offset],) * delay + route[offset + 1:]
                    candidate = intern(i, trial)
                    if conflict(candidate, paths[j]) is not None:
                        continue
                    if all(conflict(candidate, paths[k]) is None for k in members(required)):
                        changed = list(paths)
                        changed[i] = candidate
                        return changed
            return None

        initial = []
        for i in range(n):
            route = seed_routes[i]
            if route is None and carried is not None:
                route = carried[i]
            if route is None:
                route = solo(i)
            if route is None:
                return None, None
            initial.append(intern(i, route))
        empty = (0,) * n
        done = offer(initial, empty, empty, 0)
        if done is not None:
            return done, None
        if carried is not None:
            done = offer([intern(i, r) for i, r in enumerate(carried)], empty, empty, 0)
            if done is not None:
                return done, None

        for attempt in range(min(48, max(14, 2 * n))):
            if not agenda or searches <= 0 or step.exhausted():
                break
            _, _, paths, below, above, hits, depth = heapq.heappop(agenda)
            i, j, tick, parked = min(
                hits,
                key=lambda hit: (
                    not hit[3],
                    (above[hit[0]] | above[hit[1]]).bit_count(),
                    hit[2],
                    -max(agents[hit[0]]["area"], agents[hit[1]]["area"]),
                    ranking[hit[0]],
                    ranking[hit[1]],
                ),
            )
            orientations = sorted(
                ((i, j), (j, i)),
                key=lambda pair: (
                    -agents[pair[0]]["area"], -distances[pair[0]], ranking[pair[0]]
                ),
            )
            failed = False
            for high, low in orientations:
                if (above[high] | below[high]) & (1 << low):
                    continue
                revised = prioritize(paths, below, above, high, low)
                if revised is None:
                    failed = True
                    continue
                done = offer(*revised, depth + 1)
                if done is not None:
                    return done, None

            if not parked and (attempt < 3 or failed and attempt < 14):
                for mover, other in orientations:
                    revised = delay_route(paths, below, above, mover, other, tick)
                    if revised is not None:
                        done = offer(revised, below, above, depth + 1)
                        if done is not None:
                            return done, None
        return None, best_prefix

    def grow(routes):
        goals, footprints = goal_data()
        searches = 11
        relocations = 18
        local_paths = {}
        attempted = memory.setdefault("leaders", {})

        def goal_route(i, table, kept, cap):
            nonlocal searches
            if searches <= 0:
                return None
            searches -= 1
            route = table.path(i, here[i], cap)
            if not route:
                return None
            pending = [j for j in order if j != i and j not in kept]
            domains = footprints[:]
            for j, other in kept.items():
                cells = goals[j].get(other[-1])
                if cells is not None:
                    for k in pending:
                        old = domains[k]
                        domains[k] = tuple(foot for foot in old if cells.isdisjoint(foot))
                        if old and not domains[k]:
                            return None
            through = max((len(r) - 1 for r in kept.values()), default=0)
            route, changes, _ = goal_end(i, route, table, pending, domains, through, True)
            return tuple(route) if changes is not None else None

        def deadlines_after(i, route, pending, deadlines):
            table = reservations({i: route})
            updated = deadlines.copy()
            for j in pending:
                limit = min(len(route), deadlines.get(j, len(route)))
                at = first_conflict(table, j, here[j], limit)
                if at < limit:
                    updated[j] = at
            return updated

        def parking_paths(i):
            if i in local_paths:
                return local_paths[i]
            start = here[i]
            large = agents[i]["area"] > 1
            limit = 124 if large else 90
            depth = 12 if large else 9
            paths = [(start,)]
            seen = set()
            for path in paths:
                if len(paths) >= limit:
                    break
                if len(path) > depth:
                    continue
                for pose in view.neighbours(i, path[-1]):
                    if pose == path[-1] or pose == start:
                        continue
                    first = pose if len(path) == 1 else path[1]
                    key = (first, pose)
                    if key in seen or view.dist(i, pose) >= inf:
                        continue
                    seen.add(key)
                    paths.append(path + (pose,))
                    if len(paths) == limit:
                        break
            local_paths[i] = paths[1:]
            return local_paths[i]

        def escape(i, kept, pending, deadlines, alternatives):
            nonlocal relocations
            relocations -= 1
            others = [j for j in pending if j != i]
            table = reservations(kept, others)
            quiet = reservations({j: (here[j],) for j in others if j not in deadlines})
            through = max(1, max(len(route) - 1 for route in kept.values()))
            deadline = deadlines[i]
            candidates = {}
            last_conflict = {}

            def consider(route):
                pose = route[-1]
                arrival = len(route) - 1
                if pose not in last_conflict:
                    tick = through
                    while tick >= 0 and table.step_ok(i, pose, pose, tick):
                        tick -= 1
                    last_conflict[pose] = tick
                conflict = last_conflict[pose]
                if conflict == through or arrival <= conflict:
                    return

                distance = view.dist(i, pose)
                if distance >= inf:
                    return
                impact = not route_ok(quiet, i, route)
                penalty = 8 if distances[i] == 0 and distance != 0 else 0
                score = (
                    impact, arrival + 2 * (distance - distances[i]) + penalty,
                    distance, arrival,
                )
                entry = candidates.get(pose)
                if entry is None or score < entry[0]:
                    candidates[pose] = (score, tuple(route))

            route = goal_route(i, table, kept, min(1600, 750 + 25 * distances[i]))
            if route:
                for end in range(1, min(len(route) - 1, 9) + 1):
                    consider(route[:end + 1])
                consider(route)

            start = here[i]
            delay = min(3, deadline)
            if first_conflict(table, i, start, delay) < delay:
                delay = 0
            limit = min(16, max(8, through + 2))
            for path in parking_paths(i):
                for wait in ((0, delay) if delay else (0,)):
                    timed = [start] * (wait + 1)
                    for pose in path[1:]:
                        while len(timed) <= limit:
                            previous = timed[-1]
                            tick = len(timed) - 1
                            if table.step_ok(i, previous, pose, tick):
                                timed.append(pose)
                                break
                            if not table.step_ok(i, previous, previous, tick):
                                break
                            timed.append(previous)
                        if timed[-1] != pose:
                            break
                    else:
                        consider(timed)
                        entry = candidates.get(path[-1])
                        if entry is not None and not entry[0][0]:
                            break

            return [
                route for _, route in sorted(candidates.values(), key=lambda entry: entry[0])
            ][:alternatives]

        def clear(leader, witness, kept, pending, table, avoid=None):
            initial = deadlines_after(leader, witness, pending, {})
            early = min(initial.values(), default=12) < 2
            advances = [len(witness) - 1, 10, 6] if len(witness) <= 27 else [12, 8, 5]
            delays = (3, 0, 5) if early else (0, 3, 2)
            failed = None
            through = max((len(route) - 1 for route in kept.values()), default=0)

            for advance, delay in zip(advances, delays):
                if relocations <= 0:
                    break
                prefix = witness[:advance + 1]
                if view.dist(leader, prefix[-1]) >= distances[leader]:
                    continue
                lead = (here[leader],) * delay + prefix
                if not route_ok(table, leader, lead, through):
                    continue
                remaining = [j for j in pending if j != avoid]
                required = deadlines_after(leader, lead, remaining, {})
                reserved = kept.copy()
                reserved[leader] = lead
                branch_floor = max(0, relocations - 7)

                def settle(remaining, required, depth, forks):
                    nonlocal failed
                    if not required:
                        return reserved.copy()
                    j = min(required, key=lambda k: (required[k], -agents[k]["area"], k))
                    if depth >= 9 or relocations <= branch_floor:
                        failed = j
                        return None
                    choices = escape(j, reserved, remaining, required, 2 if forks else 1)
                    if not choices:
                        failed = j
                        return None
                    still = [k for k in remaining if k != j]
                    deadlines = {k: at for k, at in required.items() if k != j}
                    for index, route in enumerate(choices):
                        reserved[j] = route
                        updated = deadlines_after(j, route, still, deadlines)
                        result = settle(still, updated, depth + 1, forks - index)
                        del reserved[j]
                        if result is not None:
                            return result
                    return None

                result = settle(remaining, required, 0, 1)
                if result is not None:
                    return result, None
            return None, failed

        def fill_parallel(kept, idle, skip):
            for i in [j for j in idle if j in active and j != skip][:3]:
                if searches <= 0:
                    break
                others = {j: kept.get(j, (here[j],)) for j in order if j != i}
                route = goal_route(i, reservations(others), kept, 1000)
                if route and len(route) > 1:
                    kept[i] = route

        continuing = memory.get("leader")
        if continuing is not None:
            leader, until, distance = continuing
            continuing = leader if now < until and distances[leader] < distance else None
        leaders = sorted(
            (i for i in active if len(routes[i]) == 1),
            key=lambda i: (
                i != continuing, now - attempted.get(i, -100) < 18,
                -agents[i]["area"], attempted.get(i, -100), distances[i],
            ),
        )
        for index, i in enumerate(leaders[:4]):
            attempted[i] = now
            kept = {j: routes[j] for j in order if j != i and len(routes[j]) > 1}
            idle = [j for j in order if j != i and j not in kept]
            parked = {j: routes[j] for j in order if j != i}
            cap = min(4200, max(1400, 58 * (distances[i] + 10)))
            route = goal_route(i, reservations(parked), parked, cap)
            if route is not None:
                kept[i] = route
                fill_parallel(kept, idle, i)
                return [kept.get(j, routes[j]) for j in range(n)], i

            if index >= 2 or searches <= 0 or relocations <= 0:
                continue
            table = reservations(kept, idle)
            witness = goal_route(i, table, kept, cap)
            if witness is None:
                continue
            result, blocker = clear(i, witness, kept, idle, table)
            if result is None and blocker is not None and searches > 0 and relocations > 2:
                protected = kept.copy()
                protected[blocker] = (here[blocker],)
                pending = [j for j in idle if j != blocker]
                table = reservations(protected, pending)
                alternative = goal_route(i, table, protected, cap)
                if alternative is not None:
                    result, _ = clear(i, alternative, protected, idle, table, blocker)
            if result is not None:
                fill_parallel(result, [j for j in idle if j not in result], i)
                return [result.get(j, routes[j]) for j in range(n)], i
        return None, None

    moving_base = base is not None and any(len(route) > 1 for route in base)
    recover_due = not fixed and bool(active) and (
        base is not None or (stalled and now >= memory.get("recover_at", 0))
    )
    partial = memory.get("partial")
    schedule_at = memory.get("schedule_at", 0)
    early_retry = recovering and partial is not None and now >= partial[0] + 4
    if (
        not fixed and not moving_base and active and not step.exhausted()
        and (now >= schedule_at or (early_retry and not recover_due))
    ):
        routes, complete = plan_schedule()
        partial = memory["partial"] = (now, routes)
        memory["schedule_at"] = now + (12 if recover_due else 4 if recovering else 6)
        if complete and replay(routes):
            memory["commit"] = (now, routes, None)
            return

    def try_repair():
        if (
            fixed or moving_base or not active or step.exhausted()
            or now < memory.get("repair_at", 0) or any(d >= inf for d in distances)
        ):
            return False

        seed_routes = [None] * n
        if partial is not None:
            offset = now - partial[0]
            if offset >= 0:
                for i, route in enumerate(partial[1]):
                    if route:
                        at = min(offset, len(route) - 1)
                        if route[at] == here[i]:
                            seed_routes[i] = route[at:]

        carried = None
        saved = memory.pop("repair_seed", None)
        if saved is not None:
            start, routes = saved
            offset = now - start
            if offset >= 0:
                suffixes = [r[min(offset, len(r) - 1):] for r in routes]
                if all(suffixes[i][0] == here[i] for i in order):
                    carried = suffixes

        misses = memory.get("repair_misses", 0)
        memory["repair_at"] = now + min(48, 12 + 6 * misses)
        memory["repair_misses"] = misses + 1
        full, prefix = repair(seed_routes, carried, now > 0 and (stalled or carried is not None))
        if full is not None and replay(full):
            memory["commit"] = (now, full, None)
            memory["repair_misses"] = 0
            return True
        if prefix is not None:
            routes, witness, length = prefix
            if replay(routes):
                memory["commit"] = (now, routes, now + length)
                memory["repair_seed"] = (now, witness)
                memory["repair_at"] = now + length
                memory["repair_misses"] = 0
                return True
        return False

    if (
        now == 0 or "repair_seed" in memory
        or (stalled and now - improved_at >= 22)
    ) and try_repair():
        return

    if recover_due and not step.exhausted():
        seed_routes = base if base is not None else [(pose,) for pose in here]
        grown, leader = grow(seed_routes)
        if grown is not None and replay(grown):
            done = all(view.dist(i, route[-1]) == 0 for i, route in enumerate(grown))
            memory["commit"] = (now, grown, None if done else now + 5)
            memory["leader"] = (leader, now + 26, distances[leader])
            memory["recover_at"] = now + 4
            return

    if moving_base and replay(base):
        memory["commit"] = (now, base, now + 5)
        return
    if recover_due:
        memory.pop("commit", None)
        memory["recover_at"] = now + 4
        if try_repair():
            return

    preferred = [None] * n
    suffixes = {}
    horizon = 3
    if partial is not None:
        offset = now - partial[0]
        for i in order:
            route = partial[1][i]
            if route and 0 <= offset < len(route) - 1 and route[offset] == here[i]:
                preferred[i] = route[offset + 1]
                suffix = route[offset:offset + horizon + 1]
                if recovering and not fixed and any(p != here[i] for p in suffix):
                    suffixes[i] = suffix

    focus = None
    if stalled and not fixed and active and not step.exhausted():
        old = memory.get("focus")
        if old is not None and old[0] in active and now < old[1]:
            focus, until, guide = old
            if len(guide) > 1 and guide[1] == here[focus]:
                guide = guide[1:]
            elif guide[0] != here[focus]:
                guide = ()
        else:
            tried = memory.get("leaders", {})
            focus = min(
                active, key=lambda i: (tried.get(i, -100), -agents[i]["area"], distances[i])
            )
            until, guide = now + 7, ()
        if not guide:
            guide = tb.new_table().path(focus, here[focus], min(3100, 900 + 40 * distances[focus]))
        if guide and len(guide) > 1:
            memory["focus"] = (focus, until, guide)
            preferred[focus] = guide[1]
            horizon = 5
            suffixes = {focus: guide[:horizon + 1]}
        else:
            focus = None

    cleared = memory.get("cleared", {})
    for i, (when, start, pose) in cleared.items():
        if when == now and start == here[i] and (i != focus or preferred[i] is None):
            if pose != preferred[i]:
                suffixes.pop(i, None)
            preferred[i] = pose

    guides = dict(list(suffixes.items())[:6])
    table = reservations(guides) if guides else None
    ranked = {}

    def choices(i):
        if i in ranked:
            return ranked[i]
        options = step.options(i)
        trail = [poses[i] for _, poses, _ in history[-10:]]
        previous = trail[-2] if len(trail) > 1 else None
        yield_for_route = (
            table is not None and i not in guides
            and first_conflict(table, i, here[i], horizon) < horizon
        )
        weight, limit = (6, 28) if stalled else (4, 20) if repeats >= 2 else (2, 12)

        def priority(option):
            pose = option["pose"]
            value = 4 * option["dist"] + min(limit, weight * trail.count(pose))
            if option["wait"] or pose == previous:
                value += 2
            guided = pose == preferred[i]
            if yield_for_route:
                conflict = horizon
                if not table.step_ok(i, here[i], pose, 0):
                    conflict = 0
                    value += 18
                else:
                    for tick in range(1, horizon):
                        if not table.step_ok(i, pose, pose, tick):
                            conflict = tick
                            value += 5 * (horizon - tick)
                            break
                if focus is not None and conflict < horizon:
                    guided = False
                    value += 4 * (horizon - conflict)
            parked = option["wait"] and distances[i] == 0 and not yield_for_route
            return not guided, not parked, value

        ranked[i] = sorted(
            (options[k] for k in step.rank(i, options)
             if distances[i] >= inf or options[k]["dist"] < inf),
            key=priority,
        )
        return ranked[i]

    cues = {}

    def push_all(pending):
        for index, i in enumerate(pending):
            if step.assigned(i) is None:
                return not step.exhausted() and place(i, True, pending[index + 1:])
        return True

    def place(i, forced, pending):
        for option in choices(i):
            if forced:
                if step.exhausted():
                    return False
                if option["wait"]:
                    continue

            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if blockers and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if push_all(tuple(blockers) + pending):
                    return True
                step.undo(mark)
            elif (
                not forced and option["turn"] and not step.exhausted()
                and (pose == preferred[i] or option["dist"] < distances[i])
                and step.sweepers(i, pose)
            ):
                mark = step.mark()
                displaced = step.clear(i, pose)
                if displaced is not None and push_all(tuple(displaced)):
                    cues[i] = (now + 1, here[i], pose)
                    return True
                step.undo(mark)
        return False

    mark = step.mark()
    required = tuple(j for i in fixed for j in step.blockers_of(i))
    if not push_all(required):
        step.undo(mark)
        return
    for i in order:
        if step.assigned(i) is None and not place(i, False, ()):
            step.undo(mark)
            return
    memory["cleared"] = cues
