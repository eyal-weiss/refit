import heapq


memory = {}


def generate(order, step, view) -> None:
    order = tuple(order)
    if not order:
        return

    n = step.n_agents
    now = step.time
    inf = view.INF
    tb = view.toolbox
    small = n <= 16
    current = tuple(step.pose(i) for i in range(n))
    distance = tuple(view.dist(i, current[i]) for i in range(n))
    area = tuple(view.agents[i]["area"] for i in range(n))
    priority = {i: k for k, i in enumerate(order)}
    fixed_set = set(step.constrained())
    fixed = tuple(i for i in order if i in fixed_set)
    active = tuple(i for i in order if 0 < distance[i] < inf)
    if not active and not fixed:
        return

    run = memory.setdefault("run", {})
    if run.get("time") != now - 1 or run.get("expected") != current:
        run.clear()
    history = run.get("history", ())
    repeated = history.count(current)
    previous_distance = run.get("distance", distance)
    old_stall = run.get("stall", (0,) * n)
    stall = tuple(
        0 if distance[i] == 0 or (
            distance[i] < previous_distance[i]
            and all(config[i] != current[i] for config in history[-5:])
        ) else min(40, old_stall[i] + 1)
        for i in range(n)
    )
    total = sum(distance[i] for i in active)
    best_total, best_time = run.get("progress", (total + 1, now))
    if total < best_total:
        best_total, best_time = total, now
    plateau = now - best_time
    jammed = bool(repeated or plateau >= 9 or any(stall[i] >= 10 for i in active))
    promised = run.pop("turns", {})
    run.update(
        time=now, history=(*history[-13:], current), distance=distance,
        stall=stall, progress=(best_total, best_time),
    )

    def finish():
        poses = tuple(step.assigned(i) for i in range(n))
        run["expected"] = tuple(
            current[i] if p is None else p for i, p in enumerate(poses)
        )

    def at(path, t):
        return path[min(t, len(path) - 1)]

    def reserve(paths):
        table = tb.new_table()
        for i, path in paths.items():
            table.add_path(i, path)
        return table

    if "goals" not in memory:
        shapes = []
        owners = {}
        for i in range(n):
            x, y, heading = view.agents[i]["goal"]
            choices = {}
            for h in range(4) if heading is None else (heading,):
                pose = (x, y, h)
                if view.fits(i, pose):
                    cells = frozenset(view.cells(i, pose))
                    choices[pose] = cells
                    for cell in cells:
                        owners.setdefault(cell, set()).add(i)
            shapes.append(choices)

        adjacent = []
        for i, choices in enumerate(shapes):
            others = {j for cells in choices.values() for c in cells for j in owners[c]}
            others.discard(i)
            adjacent.append(tuple(sorted(others)))

        domains = [tuple(dict.fromkeys(choices.values())) for choices in shapes]
        pending = [(i, j) for i in range(n) for j in adjacent[i]]
        while pending:
            i, j = pending.pop()
            kept = tuple(a for a in domains[i] if any(a.isdisjoint(b) for b in domains[j]))
            if kept and kept != domains[i]:
                domains[i] = kept
                pending.extend((k, i) for k in adjacent[i] if k != j)
        memory["goals"] = (shapes, adjacent, domains)
    shapes, adjacent, domains = memory["goals"]

    def parking_cost(i, pose, ends):
        cells = shapes[i].get(pose)
        if cells is None:
            return 0
        cost = 2 * (cells not in domains[i])
        for j in adjacent[i]:
            if j in ends:
                continue
            available = [
                b for b in domains[j]
                if all(k not in ends or b.isdisjoint(ends[k]) for k in adjacent[j])
            ]
            if available and all(not cells.isdisjoint(b) for b in available):
                cost += 3
        return cost

    def endpoint(i, path):
        cells = shapes[i].get(path[-1])
        return cells if cells is not None else frozenset(view.cells(i, path[-1]))

    def orient(i, path, table, ends, horizon):
        path = tuple(path)
        if len(shapes[i]) < 2:
            return path
        last = path[-1]
        risk = parking_cost(i, last, ends)
        if not risk:
            return path

        arrival = len(path) - 1
        best = path
        for delay in (0, 2):
            routes = [(last,)]
            for _ in range(2):
                extensions = []
                for route in routes:
                    t = arrival + delay + len(route) - 1
                    for pose in view.neighbours(i, route[-1]):
                        if pose in route or pose not in shapes[i]:
                            continue
                        if not table.step_ok(i, route[-1], pose, t):
                            continue
                        longer = (*route, pose)
                        extensions.append(longer)
                        value = parking_cost(i, pose, ends)
                        if value < risk and all(
                            table.step_ok(i, pose, pose, k)
                            for k in range(t + 1, max(t + 2, horizon + 1))
                        ):
                            risk = value
                            best = path + (last,) * delay + longer[1:]
                routes = extensions
            if risk == 0:
                break
        return best

    options_cache = {}

    def options_for(i):
        if i not in options_cache:
            options_cache[i] = step.options(i)
        return options_cache[i]

    def hardest(ids):
        return tuple(sorted(ids, key=lambda i: (len(options_for(i)), -area[i], priority[i])))

    def play(paths, tick):
        targets = list(current)
        for i, path in paths.items():
            if at(path, tick) != current[i]:
                return False
            targets[i] = at(path, tick + 1)
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        marker = step.mark()
        pending = [i for i in reversed(order) if targets[i] != current[i]]
        for i in fixed:
            pending.extend(reversed(hardest(step.blockers_of(i))))
        while pending:
            i = pending.pop()
            if step.assigned(i) is not None:
                continue
            ok, blockers = step.check(i, targets[i])
            if not ok or (blockers and step.exhausted()):
                step.undo(marker)
                return False
            step.assign(i, targets[i])
            pending.extend(reversed(hardest(blockers)))
        return True

    def fallback(advice, protected=(), table=None, tick=0, span=0):
        ranks = {}
        safe_cache = {}
        new_turns = {}
        trials = 0
        safety_checks = 1800
        limit = 110 if small else 90

        def safe(i, target):
            nonlocal safety_checks
            if table is None or target == current[i]:
                return True
            key = (i, target)
            if key not in safe_cache:
                checks = 1 + span - tick
                if checks > safety_checks:
                    return False
                safety_checks -= checks
                safe_cache[key] = table.step_ok(i, current[i], target, tick) and all(
                    table.step_ok(i, target, target, t) for t in range(tick + 1, span + 1)
                )
            return safe_cache[key]

        def ranked(i, pushed):
            key = (i, pushed)
            if key in ranks:
                return ranks[key]
            options = options_for(i)
            pressure = min(7, max(stall[i] // 3, plateau // 10, 2 * repeated))
            visits = {}
            for config in history[-10:]:
                p = config[i]
                visits[p] = visits.get(p, 0) + 1

            def cost(k):
                option = options[k]
                pose = option["pose"]
                change = min(3, max(-3, option["dist"] - distance[i]))
                value = (6 - 0.35 * pressure) * change
                value += (1.4 if pushed else 0.85) * option["blockers"]
                if option["wait"] and distance[i] == 0:
                    return value - 20
                value += (0.40 + 0.58 * pressure) * min(5, visits.get(pose, 0))
                if option["wait"]:
                    value += 1 + 0.7 * pressure
                if option["dist"] == 0:
                    value += 0.6 * parking_cost(i, pose, {})
                if pose == advice.get(i) and not option["wait"]:
                    value -= 9
                if pose == promised.get(i):
                    value -= 15
                if pressure >= 4 and not option["wait"]:
                    x, y, h = pose
                    value += 0.35 * ((13 * x + 7 * y + 3 * h + now // 3) % 5)
                return value

            ranks[key] = tuple(options[k] for k in sorted(step.rank(i, options), key=cost))
            return ranks[key]

        def settle(pending, depth):
            for k, i in enumerate(pending):
                if step.assigned(i) is None:
                    return place(i, pending[k + 1:], depth, True)
            return True

        def place(i, pending, depth, pushed):
            nonlocal trials
            if i in protected or (pushed and depth >= 48):
                return False

            for option in ranked(i, pushed):
                if pushed:
                    if trials >= limit or step.exhausted():
                        return False
                    if option["wait"]:
                        continue
                target = option["pose"]
                if not safe(i, target):
                    continue
                trials += 1
                ok, blockers = step.check(i, target)
                if ok:
                    if blockers and step.exhausted():
                        continue
                    marker = step.mark()
                    step.assign(i, target)
                    if settle(hardest(blockers) + pending, depth + 1):
                        return True
                    step.undo(marker)
                    continue

                if pushed or table is not None or not option["turn"] or step.exhausted():
                    continue
                useful = (
                    option["dist"] < distance[i] or target == advice.get(i)
                    or target == promised.get(i)
                    or (stall[i] >= 8 and option["dist"] <= distance[i])
                )
                if not useful or not step.sweepers(i, target):
                    continue
                wait_ok, waiting_on = step.check(i, current[i])
                if not wait_ok or waiting_on:
                    continue
                marker = step.mark()
                displaced = step.clear(i, target)
                if displaced is not None and settle(hardest(displaced), depth + 1):
                    new_turns[i] = target
                    return True
                step.undo(marker)
            return False

        required = tuple(dict.fromkeys(j for i in fixed for j in step.blockers_of(i)))
        if required and not settle(hardest(required), 0):
            return
        for i in active:
            if i not in protected and step.assigned(i) is None:
                trials = 0
                place(i, (), 0, False)
        run["turns"] = new_turns

    def install(paths, span):
        end = tuple(at(paths[i], span) if i in paths else current[i] for i in range(n))
        if span <= 0 or end == current or (len(paths) < n and end in history[-9:]):
            return False
        if not play(paths, 0):
            return False
        table = reserve(paths) if len(paths) < n else None
        run["schedule"] = (now, paths, span, table)
        if table is not None:
            fallback({}, paths, table, 0, span)
        return True

    schedule = run.pop("schedule", None)
    if schedule is not None:
        origin, paths, span, table = schedule
        tick = now - origin
        if 0 <= tick < span:
            if play(paths, tick):
                run["schedule"] = schedule
                if table is not None:
                    fallback({}, paths, table, tick, span)
                finish()
                return
            run["next_plan"] = now

    def conflict(table, i, path, horizon):
        for t in range(max(1, len(path) - 1, horizon)):
            if not table.step_ok(i, at(path, t), at(path, t + 1), t):
                return t
        return -1

    def coordinate(seed, offer):
        records = []
        record_ids = {}
        pairs = {}
        single_tables = {}
        reroutes = {}
        bits = tuple(1 << i for i in range(n))
        tests = 16000 if now == 0 else 10500
        queries = 44 if now == 0 else 29

        def record(i, path):
            key = (i, tuple(path))
            if key not in record_ids:
                record_ids[key] = len(records)
                records.append(key)
            return record_ids[key]

        empty = tb.new_table()
        initial = []
        for i in range(n):
            path = seed.get(i)
            if path is None:
                path = (current[i],) if distance[i] == 0 else empty.path(
                    i, current[i], 950 + 20 * min(distance[i], 125)
                )
            if path is None or step.exhausted():
                return None
            initial.append(record(i, path))

        def hit(a, b):
            nonlocal tests
            if a > b:
                a, b = b, a
            key = (a, b)
            if key in pairs:
                return pairs[key]
            if a not in single_tables:
                i, path = records[a]
                single_tables[a] = reserve({i: path})
            j, path = records[b]
            table = single_tables[a]
            horizon = max(1, len(records[a][1]) - 1, len(path) - 1)
            for t in range(horizon):
                if tests <= 0:
                    return None
                tests -= 1
                if not table.step_ok(j, at(path, t), at(path, t + 1), t):
                    pairs[key] = t
                    return t
            pairs[key] = -1
            return -1

        def parents(i, above, selected):
            return tuple(selected[j] for j in order if above[i] & bits[j])

        def reroute(i, higher, guard=None):
            nonlocal queries
            key = (i, higher, guard)
            if key in reroutes:
                return reroutes[key]
            if queries <= 0 or step.exhausted():
                return None
            queries -= 1
            paths = dict(records[r] for r in higher)
            table = reserve(paths)
            if guard is not None:
                table.hold(guard, current[guard], 7)
            cap = 1300 + 24 * min(distance[i], 125) + 150 * len(higher)
            route = table.path(i, current[i], cap)
            if route is not None:
                ends = {j: endpoint(j, p) for j, p in paths.items()}
                horizon = max((len(p) - 1 for p in paths.values()), default=0)
                route = record(i, orient(i, route, table, ends, horizon))
            reroutes[key] = route
            return route

        queue = []
        seen = set()
        ticket = 0
        zero = (0,) * n

        def enqueue(value, t, depth, above, selected):
            nonlocal ticket
            key = (above, selected)
            if key not in seen:
                seen.add(key)
                ticket += 1
                heapq.heappush(queue, (value, -t, ticket, depth, above, selected))

        enqueue(0, 0, 0, zero, tuple(initial))
        shortest = sum(distance)
        for _ in range(47 if now == 0 else 34):
            if not queue or tests <= 0 or step.exhausted():
                break
            value, _, _, depth, above, state = heapq.heappop(queue)
            selected = list(state)
            first = None
            blocked = False
            for i in sorted(order, key=lambda j: above[j].bit_count()):
                higher = parents(i, above, selected)
                impacts = []
                for r in higher:
                    t = hit(selected[i], r)
                    if t is None:
                        return None
                    if t >= 0:
                        impacts.append((t, r))
                if not impacts:
                    continue

                for k, a in enumerate(higher):
                    for b in higher[k + 1:]:
                        t = hit(a, b)
                        if t is None:
                            return None
                        if t >= 0 and (first is None or t < first[0]):
                            first = (t, records[a][0], records[b][0])
                if first is not None:
                    break

                result = reroute(i, higher)
                if result is not None:
                    selected[i] = result
                    continue

                blocked = True
                for t, r in sorted(impacts)[:2]:
                    j, route = records[r]
                    if len(route) <= 1:
                        continue
                    alternatives = []
                    leading = next((k for k, p in enumerate(route) if p != route[0]), len(route))
                    for wait in (4, 10, 20):
                        if wait >= leading and len(route) <= distance[j] + 36:
                            alternatives.append(record(j, (route[0],) * (wait - leading + 1) + route))
                    ancestors = parents(j, above, selected)
                    if t <= 12:
                        guarded = reroute(j, ancestors, i)
                        if guarded is not None:
                            alternatives.append(guarded)

                    for extra, alt in enumerate(dict.fromkeys(alternatives)):
                        compatible = True
                        for a in ancestors:
                            impact = hit(alt, a)
                            if impact is None:
                                return None
                            if impact >= 0:
                                compatible = False
                                break
                        if alt != r and compatible:
                            changed = tuple(selected[:j] + [alt] + selected[j + 1:])
                            enqueue(value + 4 + extra, t, depth + 1, above, changed)
                break

            if blocked:
                continue
            count = 1
            if first is None:
                count = 0
                for k, i in enumerate(order):
                    for j in order[k + 1:]:
                        if above[i] & bits[j] or above[j] & bits[i]:
                            continue
                        t = hit(selected[i], selected[j])
                        if t is None:
                            return None
                        if t >= 0:
                            count += 1
                            if first is None or t < first[0]:
                                first = (t, i, j)
                if first is None:
                    return dict(records[r] for r in selected)
                if first[0] >= 2:
                    offer(dict(records[r] for r in selected), min(7, first[0]))

            t, i, j = first
            selected = tuple(selected)
            high, low = sorted((i, j), key=lambda a: (
                t >= len(records[selected[a]][1]) - 1,
                -area[a], -distance[a], priority[a],
            ))
            arrival = sum(len(records[r][1]) - 1 for r in selected)
            estimate = 3 * count + depth + min(15, max(0, arrival - shortest) // 5)
            for penalty, (a, b) in enumerate(((high, low), (low, high))):
                if above[a] & bits[b] or above[b] & bits[a]:
                    continue
                inherited = above[a] | bits[a]
                updated = tuple(
                    mask | inherited if k == b or mask & bits[b] else mask
                    for k, mask in enumerate(above)
                )
                enqueue(estimate + 2 * penalty, t, depth + 1, updated, selected)
        return None

    origin, saved = run.get("advice", (now, {}))
    offset = now - origin
    aligned = {
        i: path[min(offset, len(path) - 1):] for i, path in saved.items()
        if offset >= 0 and at(path, offset) == current[i]
    }

    def plan():
        serial = run.get("serial", 0)
        run["serial"] = serial + 1
        run["next_plan"] = now + (5 if jammed else (8 if small else 10))
        best_prefix = None
        prefix_score = 0
        immobile = {i: (current[i],) for i in order if distance[i] >= inf}
        work = min(47500, 18500 + 650 * n)
        prefix_probes = 5700

        def offer(paths, horizon):
            nonlocal best_prefix, prefix_score, prefix_probes
            if prefix_probes <= 0:
                return
            clipped = {
                i: tuple(path[:horizon + 1]) for i, path in paths.items()
                if any(p != path[0] for p in path[1:horizon + 1])
            }
            for _ in range(6):
                if not clipped or prefix_probes <= 0:
                    return
                held = reserve({i: (current[i],) for i in order if i not in clipped})
                bad = []
                for i, path in clipped.items():
                    for a, b in zip(path, path[1:]):
                        prefix_probes -= 1
                        if prefix_probes <= 0:
                            return
                        if not held.step_ok(i, a, b, 0):
                            bad.append(i)
                            break
                if not bad:
                    break
                for i in bad:
                    del clipped[i]
            else:
                return

            end = tuple(clipped[i][-1] if i in clipped else current[i] for i in range(n))
            if end == current or end in history[-9:]:
                return
            span = max(len(p) - 1 for p in clipped.values())
            gain = arrivals = 0
            for i in clipped:
                d = view.dist(i, end[i])
                gain += min(distance[i], inf) - min(d, inf)
                arrivals += (d == 0) - (distance[i] == 0)
            value = 5 * gain + 6 * arrivals + min(5, len(clipped)) - span
            if gain > 0 and value > prefix_score:
                best_prefix = (clipped, span)
                prefix_score = value

        def rating(paths):
            held = reserve({i: (current[i],) for i in order if i not in paths})
            ready = sum(
                len(paths[i]) > 1 and held.step_ok(i, paths[i][0], paths[i][1], 0)
                for i in active if i in paths
            )
            covered = sum(i in paths for i in active)
            return (len(paths) == n, 5 * covered + 3 * ready, len(paths),
                    -sum(len(path) for path in paths.values()))

        def extend(seed, routing, guard):
            nonlocal work
            paths = {**immobile, **seed}
            table = reserve(paths)
            ends = {i: endpoint(i, p) for i, p in paths.items()}
            horizon = max((len(p) - 1 for p in paths.values()), default=0)
            failed = []
            for index, i in enumerate(routing):
                if i in paths:
                    continue
                if work < 500 or step.exhausted():
                    break
                planner = table
                if guard and index < 8:
                    planner = reserve(paths)
                    for j in order:
                        if j != i and j not in paths:
                            planner.hold(j, current[j], guard)
                cap = min(work, (1100 if small else 840) + 23 * min(distance[i], 125))
                path = planner.path(i, current[i], cap)
                if path is None:
                    work -= cap
                    failed.append(i)
                    continue
                work -= min(cap, 85 + 8 * len(path))
                path = orient(i, path, planner, ends, horizon)
                paths[i] = path
                ends[i] = endpoint(i, path)
                table.add_path(i, path)
                horizon = max(horizon, len(path) - 1)
            return paths, failed

        best = aligned.copy()
        best_rating = rating(best)
        missed = run.get("missed", ())
        attempts = 2 if now == 0 or (jammed and small) else 1
        for attempt in range(attempts):
            mode = (serial + attempt) % 4
            routing = sorted(order, key=lambda i: (
                distance[i] == 0,
                -area[i] if mode != 2 else -min(stall[i], 16),
                distance[i] if mode == 3 else -distance[i],
                priority[i],
            ))
            if missed and (serial or attempt):
                candidates = [i for i in missed if i in active]
                if candidates:
                    i = candidates[(serial + attempt - 1) % min(3, len(candidates))]
                    routing.remove(i)
                    routing.insert(0, i)

            keep = {}
            if mode == 3 and not repeated:
                keep = {
                    i: p for i, p in aligned.items()
                    if len(p) > 1 and p[1] != current[i] and stall[i] < 5
                }
            paths, failed = extend(keep, routing, 3 if mode in (1, 3) else 0)
            score = rating(paths)
            if score > best_rating:
                best, best_rating = paths, score
            if len(paths) == n and install(paths, max(len(p) - 1 for p in paths.values())):
                return True
            missed = tuple(failed) or missed
            for horizon in (4, 7):
                offer(paths, horizon)

        missing = [i for i in active if i not in best]
        if missing and best and work >= 2400 and (now == 0 or jammed):
            missing.sort(key=lambda i: (-stall[i], -area[i], priority[i]))
            i = missing[serial % min(3, len(missing))]
            solo = tb.new_table().path(i, current[i], 850 + 18 * min(distance[i], 120))
            if solo is not None:
                table = reserve({i: solo})
                hits = []
                for j, path in best.items():
                    if j in immobile:
                        continue
                    t = conflict(table, j, path, len(solo) - 1)
                    if t >= 0:
                        cells = endpoint(j, path)
                        seals_goal = bool(domains[i]) and all(
                            not cells.isdisjoint(b) for b in domains[i]
                        )
                        hits.append((not seals_goal, t, priority[j], j))
                victims = tuple(item[3] for item in sorted(hits)[:7])
                keep = {j: p for j, p in best.items() if j not in victims}
                routing = (i, *victims, *(j for j in order if j != i and j not in victims))
                paths, _ = extend(keep, routing, 0)
                score = rating(paths)
                if i in paths and score > best_rating:
                    best, best_rating = paths, score
                    offer(best, 7)
                    if len(best) == n and install(best, max(len(p) - 1 for p in best.values())):
                        return True

        if (
            n <= 15 and not immobile and len(best) < n and not step.exhausted()
            and now >= run.get("next_coordination", now)
        ):
            run["next_coordination"] = now + (12 if jammed else 18)
            seed = {} if serial % 3 == 2 else best
            paths = coordinate(seed, offer)
            if paths is not None and install(paths, max(len(p) - 1 for p in paths.values())):
                return True

        run["missed"] = tuple(i for i in missed if i not in best) or tuple(missing)
        run["advice"] = (now, best)
        run["prefix_candidate"] = best_prefix
        return False

    def clear_corridor():
        probes = 7100 if small else 6000
        static_tables = {}
        single = {}
        owners = {cell: i for i in order for cell in view.cells(i, current[i])}
        serial = run.get("escape_serial", 0)
        run["escape_serial"] = serial + 1
        run["next_escape"] = now + (3 if repeated else 5)
        participant_limit = 9 if small else 8

        def test(table, i, a, b, t):
            nonlocal probes
            if probes <= 0:
                return False
            probes -= 1
            return table.step_ok(i, a, b, t)

        def standing(ids):
            if ids not in static_tables:
                static_tables[ids] = reserve({i: (current[i],) for i in ids})
            return static_tables[ids]

        def impacts(i, path, eligible, limit):
            if not eligible:
                return {}
            table = standing(eligible)
            hits = {}
            for t, (a, b) in enumerate(zip(path, path[1:])):
                if a == b or test(table, i, a, b, 0):
                    continue
                if a[2] != b[2]:
                    if t == 0:
                        return None
                    candidates = eligible
                else:
                    nearby = {
                        owners[c] for p in (a, b) for c in view.cells(i, p) if c in owners
                    }
                    candidates = tuple(j for j in eligible if j in nearby)
                for j in candidates:
                    if j not in hits:
                        if j not in single:
                            single[j] = standing((j,))
                        if not test(single[j], i, a, b, 0):
                            hits[j] = t
                            if len(hits) > limit:
                                return None
                if probes <= 0:
                    return None
            return hits

        def refuges(i, deadline, routes, pending, horizon, room):
            table = reserve(routes)
            eligible = tuple(j for j in order if j not in routes and j not in pending)
            start = current[i]
            reached = {start}
            queue = [(start,)]
            candidates = []
            clear = 0
            max_delay = min(deadline, 5)
            width = 66 if small else 52

            for route in queue:
                if probes <= 0 or clear >= 3:
                    break
                pose = route[-1]
                depth = len(route) - 1
                if depth:
                    last_unsafe = depth - 1
                    for t in range(max(horizon, depth + max_delay), depth - 1, -1):
                        if not test(table, i, pose, pose, t):
                            last_unsafe = t
                            break
                    for wait in range(max(0, last_unsafe + 1 - depth), max_delay + 1):
                        path = (start,) * wait + route
                        if not all(
                            test(table, i, a, b, t) for t, (a, b) in enumerate(zip(path, path[1:]))
                        ):
                            continue
                        hits = impacts(i, path, eligible, room)
                        if hits is None:
                            continue
                        change = min(view.dist(i, pose), inf) - min(distance[i], inf)
                        cost = 10 * len(hits) + 2 * depth + wait + min(6, max(-3, change))
                        candidates.append((cost, path, hits))
                        if not hits:
                            clear += 1
                            break
                if depth < (8 if small else 7):
                    for p in view.neighbours(i, pose):
                        if len(queue) >= width:
                            break
                        if p not in reached:
                            reached.add(p)
                            queue.append((*route, p))

            candidates.sort(key=lambda item: item[0])
            unique = []
            seen = set()
            for _, path, hits in candidates:
                key = (path[-1], tuple(hits.items()))
                if key not in seen:
                    seen.add(key)
                    unique.append((path, hits))
                    if len(unique) == 4:
                        break
            return unique

        def stage(driver, route):
            attempts = 21 if small else 16

            def evacuate(routes, pending, horizon):
                nonlocal attempts
                if not pending:
                    return routes
                if attempts <= 0 or probes < 100 or step.exhausted():
                    return None
                attempts -= 1
                i = min(pending, key=lambda j: (
                    pending[j], len(options_for(j)), -area[j], priority[j]
                ))
                room = participant_limit + 1 - len(routes) - len(pending)
                for path, hits in refuges(i, pending[i], routes, pending, horizon, room):
                    remaining = {j: t for j, t in pending.items() if j != i}
                    remaining.update(hits)
                    result = evacuate({**routes, i: path}, remaining, max(horizon, len(path) - 1))
                    if result is not None:
                        return result
                return None

            eligible = tuple(i for i in order if i != driver)
            for lead in (0, 2, 5):
                if probes < 180 or step.exhausted():
                    break
                path = (current[driver],) * lead + route
                pending = impacts(driver, path, eligible, participant_limit)
                if pending is None:
                    continue
                solution = evacuate({driver: path}, pending, len(path) - 1)
                if solution is not None:
                    span = max(len(p) - 1 for p in solution.values())
                    if install(solution, span):
                        return True
            return False

        def direct(i, variant):
            route = [current[i]]
            d = distance[i]
            for _ in range(min(d, 19 if small else 15)):
                choices = [p for p in view.neighbours(i, route[-1]) if view.dist(i, p) == d - 1]
                if not choices:
                    break

                def preference(p):
                    blockers = {
                        owners[c] for c in view.cells(i, p) if c in owners and owners[c] != i
                    }
                    x, y, h = p
                    return (
                        len(blockers) + sum(area[j] > 1 for j in blockers),
                        (13 * x + 7 * y + 5 * h + variant * (x + 2 * y + h)) % 19,
                    )

                route.append(min(choices, key=preference))
                d -= 1
            return tuple(route)

        focus = sorted(active, key=lambda i: (
            -min(stall[i], 24) - 4 * (area[i] > 1), -area[i],
            (priority[i] - 3 * serial) % n,
        ))
        for i in focus[:4]:
            if probes < 240 or step.exhausted():
                break
            route = direct(i, serial % 7)
            horizons = (10, 6, 17) if small else (9, 5, 14)
            proposed = [route[:h + 1] for h in horizons]
            hint = aligned.get(i, ())
            if len(hint) > 1:
                proposed.insert(1, tuple(hint[:11]))
            for path in dict.fromkeys(proposed):
                if len(path) > 1 and view.dist(i, path[-1]) < distance[i]:
                    if stage(i, path):
                        return True
        return False

    if active and not fixed and not step.exhausted():
        run.pop("prefix_candidate", None)
        if now >= run.get("next_plan", now) and plan():
            finish()
            return
        prefix = run.pop("prefix_candidate", None)
        severe = repeated or plateau >= 15 or any(stall[i] >= 15 for i in active)
        if jammed and (prefix is None or severe) and now >= run.get("next_escape", now):
            if clear_corridor():
                finish()
                return
        if prefix is not None and install(*prefix):
            finish()
            return

    origin, saved = run.get("advice", (now, {}))
    tick = now - origin
    advice = {
        i: path[tick + 1] for i, path in saved.items()
        if 0 <= tick < len(path) - 1 and path[tick] == current[i]
    }
    fallback(advice)
    finish()
