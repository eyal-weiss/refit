from collections import Counter, deque
import random


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    now = step.time
    call = memory.get("call", 0) + 1
    memory["call"] = call
    poses = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())
    distances = tuple(step.state(i)["dist"] for i in range(n))
    if not fixed and not any(distances):
        return

    priority = {i: k for k, i in enumerate(order)}
    tb = view.toolbox
    if "areas" not in memory:
        memory["areas"] = tuple(view.agents[i]["area"] for i in range(n))
    areas = memory["areas"]
    cap = min(10000, max(2000, 64 * (view.width + view.height)))

    continued = now == memory.get("time", -2) + 1 and poses == memory.get("expected")
    history = (memory["history"] + [poses])[-16:] if continued else [poses]
    staged = memory.get("staged", {}) if continued else {}
    next_staged = {}
    memory["time"], memory["history"] = now, history

    progress = (sum(d == 0 for d in distances), -sum(distances))
    if not continued or progress > memory.get("progress", (-1, 0)):
        memory["progress"], memory["plateau"] = progress, 0
    else:
        memory["plateau"] += 1
    plateau = memory["plateau"]

    routes = {}
    previous = memory.get("routes")
    escape_until = memory.get("escape_until")
    if escape_until is not None and (not continued or now >= escape_until):
        previous = None
        escape_until = None
        memory.pop("escape_until")
    if previous is not None:
        start, paths = previous
        offset = now - start
        if 0 <= offset <= 1:
            for i, path in paths.items():
                index = min(offset, len(path) - 1)
                if path[index] == poses[i]:
                    routes[i] = path[index:]

    def blocker_order(ids):
        return tuple(sorted(ids, key=lambda i: (-areas[i], priority[i])))

    def follow(paths):
        if len(paths) != n:
            return False
        targets = tuple(paths[i][min(1, len(paths[i]) - 1)] for i in range(n))
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        mark = step.mark()
        pending = [(i, False) for i in reversed(order)]
        required = {j for i in fixed for j in step.blockers_of(i)}
        pending.extend((j, True) for j in reversed(blocker_order(required)))
        while pending:
            i, forced = pending.pop()
            if step.assigned(i) is not None:
                continue
            if forced and step.exhausted():
                step.undo(mark)
                return False
            ok, blockers = step.check(i, targets[i])
            if not ok or (blockers and step.exhausted()):
                step.undo(mark)
                return False
            step.assign(i, targets[i])
            pending.extend((j, True) for j in reversed(blocker_order(blockers)))

        memory["expected"], memory["routes"] = targets, (now, paths)
        memory["staged"] = {}
        return True

    if follow(routes):
        return
    if escape_until is not None:
        memory.pop("escape_until")
        routes = {}

    def parking_geometry():
        masks = [0] * n
        footprints, by_cell = {}, {}
        for i in order:
            x, y, heading = view.agents[i]["goal"]
            for h in range(4) if heading is None else (heading,):
                p = (x, y, h)
                if not view.fits(i, p):
                    continue
                bit = 1 << h
                masks[i] |= bit
                cells = view.cells(i, p)
                footprints[i, h] = cells
                for cell in cells:
                    by_cell.setdefault(cell, []).append((i, bit))

        conflicts = {}
        for (i, h), cells in footprints.items():
            overlaps = {}
            for cell in cells:
                for j, bit in by_cell[cell]:
                    if j != i:
                        overlaps[j] = overlaps.get(j, 0) | bit
            conflicts[i, h] = tuple(overlaps.items())
        return masks, conflicts

    def propagate(masks, pending, conflicts):
        while pending:
            i = pending.pop()
            h = masks[i].bit_length() - 1
            for j, forbidden in conflicts.get((i, h), ()):
                old = masks[j]
                new = old & ~forbidden
                if new != old:
                    if not new:
                        return None
                    masks[j] = new
                    if new & (new - 1) == 0:
                        pending.append(j)
        return masks

    def geometry():
        if "geometry" not in memory:
            initial, conflicts = parking_geometry()
            singles = [i for i in order if initial[i].bit_count() == 1]
            reduced = propagate(initial[:], singles, conflicts)
            memory["geometry"] = (initial if reduced is None else reduced, conflicts)
        return memory["geometry"]

    def restrict(masks, conflicts, i, p):
        bit = 1 << p[2]
        if masks[i] & bit == 0:
            return None
        if masks[i] == bit:
            return masks
        reduced = masks[:]
        reduced[i] = bit
        return propagate(reduced, [i], conflicts)

    def can_stay(table, i, p, arrival, horizon):
        end = max(arrival, horizon)
        if not table.step_ok(i, p, p, end):
            return False
        return all(table.step_ok(i, p, p, t) for t in range(arrival, end))

    def valid_path(table, i, path, start=0):
        return all(table.step_ok(i, path[t], path[t + 1], t)
                   for t in range(start, len(path) - 1))

    def predecessors(i, p):
        if view.agents[i]["motion"] in ("forward_backward_rotate", "translate4"):
            return view.neighbours(i, p)
        x, y, h = p
        candidates = ((x - 1, y, h), (x + 1, y, h), (x, y - 1, h),
                      (x, y + 1, h), (x, y, (h - 1) % 4), (x, y, (h + 1) % 4))
        return [q for q in candidates if view.fits(i, q) and p in view.neighbours(i, q)]

    def dock(table, i, path, masks, conflicts, horizon, deep):
        p = path[-1]
        reduced = restrict(masks, conflicts, i, p)
        if reduced is not None:
            return path, reduced

        if areas[i] > 1 and view.agents[i]["goal"][2] is None:
            t = len(path) - 1
            for q in view.neighbours(i, p):
                if q == p or q[:2] != p[:2] or not table.step_ok(i, p, q, t):
                    continue
                reduced = restrict(masks, conflicts, i, q)
                if reduced is not None and can_stay(table, i, q, t + 1, horizon):
                    return path + [q], reduced
                for r in view.neighbours(i, q):
                    if r == p or r == q or r[:2] != p[:2]:
                        continue
                    reduced = restrict(masks, conflicts, i, r)
                    if (reduced is not None and table.step_ok(i, q, r, t + 1)
                            and can_stay(table, i, r, t + 2, horizon)):
                        return path + [q, r], reduced

        if not deep:
            return None, None

        x, y, _ = view.agents[i]["goal"]
        ends = {}
        for h in range(4):
            q = (x, y, h)
            reduced = restrict(masks, conflicts, i, q)
            if reduced is not None:
                ends[q] = reduced
        if not ends:
            return None, None

        joins = {}
        for t in range(len(path) - 1, max(-1, len(path) - 27), -1):
            indices = joins.setdefault(path[t], [])
            if len(indices) < 2:
                indices.append(t)

        # Search the static pose graph backward from acceptable goal headings.
        # Only the reservation table checks the resulting timed suffixes.
        for stationary in (False, True):
            roots = [q for q in ends
                     if not stationary or table.step_ok(i, q, q, horizon)]
            links = {q: None for q in roots}
            queue = deque((q, 0) for q in roots)
            tests = 0
            while queue:
                q, depth = queue.popleft()
                if q in joins and tests < 18:
                    tail = []
                    end = q
                    while links[end] is not None:
                        end = links[end]
                        tail.append(end)
                    for t in joins[q]:
                        settle = max(0, horizon - t)
                        for delay in dict.fromkeys((0, 2, min(8, settle))):
                            candidate = path[:t + 1] + [q] * delay + tail
                            tests += 1
                            if (valid_path(table, i, candidate, t)
                                    and can_stay(table, i, end, len(candidate) - 1, horizon)):
                                return candidate, ends[end]
                            if tests >= 18:
                                break
                        if tests >= 18:
                            break
                if depth >= 12 or len(links) >= 192:
                    continue
                for r in predecessors(i, q):
                    if r in links:
                        continue
                    if stationary and not table.step_ok(i, r, q, horizon):
                        continue
                    links[r] = q
                    queue.append((r, depth + 1))
        return None, None

    def goal_layout(masks, conflicts, variant):
        budget = 160

        def choose(domains):
            nonlocal budget
            budget -= 1
            if budget < 0 or not all(domains):
                return None
            i = min((j for j in order if domains[j].bit_count() > 1),
                    key=lambda j: (domains[j].bit_count(), -areas[j], priority[j]),
                    default=None)
            if i is None:
                return domains

            x, y, _ = view.agents[i]["goal"]
            headings = [h for h in range(4) if domains[i] & (1 << h)]
            headings.sort(key=lambda h: (
                not (distances[i] == 0 and h == poses[i][2] and variant % 3 != 2),
                (h - i - variant) % 4,
            ))
            for h in headings:
                after = restrict(domains, conflicts, i, (x, y, h))
                if after is not None:
                    result = choose(after)
                    if result is not None:
                        return result
                if budget <= 0:
                    break
            return None

        return choose(masks)

    def parking_layers(layout):
        key = tuple(layout)
        cached = memory.get("parking_layers")
        if cached is not None and cached[0] == key:
            return cached[1]

        goals = {}
        for i in order:
            x, y, _ = view.agents[i]["goal"]
            goals[i] = (x, y, layout[i].bit_length() - 1)
        remaining = list(order)
        layers = [7] * n
        for layer in range(7):
            if not remaining:
                break
            table = tb.new_table()
            for i in remaining:
                table.add_path(i, [goals[i]])

            removed = set()
            for i in remaining:
                start = goals[i]
                seen = {start}
                queue = deque([(start, 0)])
                while queue:
                    p, depth = queue.popleft()
                    if abs(p[0] - start[0]) + abs(p[1] - start[1]) >= 3:
                        removed.add(i)
                        layers[i] = layer
                        break
                    if depth >= 7 or len(seen) >= 55:
                        continue
                    for q in predecessors(i, p):
                        if q not in seen and table.step_ok(i, q, p, 0):
                            seen.add(q)
                            queue.append((q, depth + 1))
            if not removed:
                break
            remaining = [i for i in remaining if i not in removed]

        memory["parking_layers"] = (key, layers)
        return layers

    traces = {}

    def trace(i):
        if i in traces:
            return traces[i]
        passage, nearby = {}, {}
        p = poses[i]
        for t in range(min(96, distances[i] + 1)):
            for x, y in view.cells(i, p):
                passage[x, y] = t
                nearby[x + 1, y] = t
                nearby[x - 1, y] = t
                nearby[x, y + 1] = t
                nearby[x, y - 1] = t
            d = view.dist(i, p)
            if d == 0:
                break
            q = min(view.neighbours(i, p), key=lambda q: (view.dist(i, q), q), default=p)
            if view.dist(i, q) >= d:
                break
            p = q
        traces[i] = (passage, nearby, set(view.cells(i, p)))
        return traces[i]

    def eviction_order(i):
        passage, nearby, destination = trace(i)

        def score(j):
            path = routes[j]
            arrival = len(path) - 1
            value = 0
            for cell in view.cells(j, path[-1]):
                crossing = passage.get(cell)
                if crossing is not None:
                    value += 9 if crossing + 5 >= arrival else 5
                elif cell in nearby:
                    value += 2
                if cell in destination:
                    value += 5
            for t, p in enumerate(path[1:11], 1):
                for cell in view.cells(j, p):
                    crossing = passage.get(cell)
                    if crossing is not None and abs(crossing - t) <= 3:
                        value += 2
            return -value, -arrival, priority[j]

        return sorted(routes, key=score)

    def build(seed, sequence, search_cap, delay_for, masks, conflicts, deep):
        remaining = masks
        table = tb.new_table()
        result, parking = {}, {}
        horizon = 0
        for i in order:
            table.hold(i, poses[i], 1)

        def delay_parking(i, path, beneficiary):
            if len(path) < 2:
                return path
            passage, nearby, _ = trace(beneficiary)
            crossing = max(
                (passage.get(cell, nearby.get(cell, -1)) for cell in view.cells(i, path[-1])),
                default=-1,
            )
            if crossing < 0:
                return path

            tested = 0
            for t in range(min(len(path) - 2, crossing + 6), -1, -1):
                p = path[t]
                if any(cell in passage or cell in nearby for cell in view.cells(i, p)):
                    continue
                delay = min(42, max(6, crossing + 10 - t))
                shifted = path[:t + 1] + [p] * delay + path[t + 1:]
                if (valid_path(table, i, shifted, t)
                        and can_stay(table, i, shifted[-1], len(shifted) - 1, horizon)):
                    return shifted
                tested += 1
                if tested == 3:
                    break
            return path

        def reserve(i, path, reduced):
            nonlocal remaining, horizon
            table.add_path(i, path)
            result[i] = path
            remaining = reduced
            horizon = max(horizon, len(path) - 1)

        for i, path in seed.items():
            reduced = restrict(remaining, conflicts, i, path[-1])
            if reduced is not None and table.step_ok(i, path[0], path[min(1, len(path) - 1)], 0):
                reserve(i, path, reduced)

        failures = 0
        failure_limit = min(9, max(4, n // 5))
        for i in sequence:
            if i in result:
                continue
            raw = table.path(i, poses[i], search_cap)
            if raw:
                path, reduced = dock(table, i, list(raw), remaining, conflicts, horizon, deep)
                if path is not None:
                    beneficiary = delay_for.get(i)
                    if beneficiary is not None:
                        path = delay_parking(i, path, beneficiary)
                    reserve(i, path, reduced)
                    continue
                for j, bits in conflicts.get((i, raw[-1][2]), ()):
                    if remaining[j] and remaining[j] & ~bits == 0:
                        parking[i] = j
                        break
            failures += 1
            if failures >= failure_limit:
                break
        return result, parking

    def merit(paths):
        return len(paths), sum(areas[i] for i in paths), -sum(map(len, paths.values()))

    if not fixed and len(routes) < n and call >= memory.get("next_plan", 0):
        masks, conflicts = geometry()
        attempt = memory.get("attempt", 0)
        repair_counts = memory.setdefault("repair_counts", {})
        parking = memory.get("parking", {})

        for _ in range(2 if attempt == 0 else 1):
            sequence = sorted(order, key=lambda i: (-areas[i], -distances[i], priority[i]))
            missing = [i for i in sequence if i not in routes]
            active = [i for i in missing if distances[i] > 0] or missing
            focus = active[(attempt // 2) % len(active)]
            owner = parking.get(focus)
            leaders = [focus]
            if owner is not None and owner not in routes and owner != focus:
                leaders = [owner, focus]

            seed, delay_for = {}, {}
            deep = plateau >= 14
            domains = masks
            layout = None
            if deep and attempt % 5 in (1, 3):
                layout = goal_layout(masks, conflicts, attempt // 5)
            if layout is not None:
                layers = parking_layers(layout)
                sequence.sort(key=lambda i: -layers[i])
                if attempt % 10 == 1:
                    domains = layout
            else:
                if not routes or attempt % 9 == 8:
                    if attempt:
                        rng = random.Random(
                            1000003 * call + 9176 * attempt + 131 * n
                            + 17 * view.width + view.height
                        )
                        rng.shuffle(sequence)
                        if attempt % 3:
                            sequence.sort(key=lambda i: -areas[i])
                else:
                    count = repair_counts.get(focus, 0)
                    repair_counts[focus] = count + 1
                    suspects = eviction_order(focus)
                    if owner in routes:
                        suspects.remove(owner)
                        suspects.insert(0, owner)
                    radius = 1 << min(3, count)
                    if plateau >= 18 and attempt % 3 == 1:
                        radius = max(radius, 4)
                    evicted = set(suspects[:radius])
                    seed = {i: path for i, path in routes.items() if i not in evicted}
                    victim = suspects[0]
                    if attempt % 5 == 2:
                        leaders = [victim] + leaders
                        delay_for[victim] = focus
                    elif attempt % 5 == 4:
                        leaders = [focus, victim] + [i for i in leaders if i != focus]
                        delay_for[focus] = victim
                if attempt:
                    sequence = leaders + [i for i in sequence if i not in leaders]

            search_cap = cap * (2 if attempt % 6 == 5 else 1)
            candidate, parking = build(
                seed, sequence, search_cap, delay_for, domains, conflicts, deep
            )
            attempt += 1
            if merit(candidate) >= merit(routes) or (
                focus in candidate and focus not in routes and len(candidate) >= len(routes) - 1
            ):
                routes = candidate
            if len(routes) == n:
                break

        memory["parking"], memory["attempt"] = parking, attempt
        interval = 2 if attempt < 5 else min(9, 4 + n // 10)
        memory["next_plan"] = call + (min(interval, 4) if plateau >= 12 else interval)
        if follow(routes):
            return

    def escape(focus, trial, anchor, masks, conflicts):
        table = tb.new_table()
        paths = {}
        remaining = masks
        for i in order:
            table.hold(i, poses[i], 1)

        mode = trial % 6
        for i in order:
            if i == focus:
                continue
            parked = distances[i] == 0 and (mode == 4 or (mode == 5 and areas[i] > 1))
            anchored = i == anchor and mode in (1, 3)
            if not parked and not anchored:
                continue
            if distances[i] == 0:
                reduced = restrict(remaining, conflicts, i, poses[i])
                if reduced is None:
                    continue
                remaining = reduced
            paths[i] = [poses[i]]
            table.add_path(i, paths[i])

        raw = table.path(focus, poses[focus], min(8000, cap))
        if not raw:
            return None, None
        lead = (3, 6, 0, 9, 2, 4)[mode]
        window = 36 if areas[focus] > 1 else 29
        path = ([poses[focus]] * lead + list(raw))[:window + 1]
        if view.dist(focus, path[-1]) == 0:
            landing, reduced = dock(table, focus, path, remaining, conflicts, 0, True)
            if landing is not None and len(landing) <= window + 1:
                path, remaining = landing, reduced
            else:
                while len(path) > 1 and view.dist(focus, path[-1]) == 0:
                    path.pop()

        end_dist = view.dist(focus, path[-1])
        reoriented = distances[focus] == 0 and end_dist == 0 and path[-1] != poses[focus]
        if (len(path) < 2 or (end_dist >= distances[focus] and not reoriented)
                or not valid_path(table, focus, path)):
            return None, None

        horizon = len(path) - 1
        deadlines = {i: horizon + 1 for i in order if i != focus and i not in paths}
        occupants = {}
        for i in deadlines:
            for cell in view.cells(i, poses[i]):
                occupants[cell] = i

        def reserve(i, trajectory):
            paths[i] = trajectory
            table.add_path(i, trajectory)
            deadlines.pop(i, None)
            single = tb.new_table()
            single.add_path(i, trajectory)
            for j, old in deadlines.items():
                p = poses[j]
                for t in range(min(old, len(trajectory))):
                    if not single.step_ok(j, p, p, t):
                        deadlines[j] = t
                        break

        def refuge(i, deadline):
            start = poses[i]
            delays = tuple(dict.fromkeys((0, min(2, deadline), min(5, deadline))))

            for variant in range(2):
                parents = {start: None}
                depths = {start: 0}
                queue = deque([start])
                while queue and len(parents) < 118:
                    p = queue.popleft()
                    depth = depths[p]
                    if depth >= min(horizon, 8 + 2 * variant):
                        continue
                    neighbours = view.neighbours(i, p)
                    if variant:
                        neighbours = sorted(
                            neighbours, key=lambda q: (view.dist(i, q), q), reverse=True
                        )
                    for q in neighbours:
                        if q in parents:
                            continue
                        if depth == 0 and not any(
                            table.step_ok(i, p, q, delay) for delay in delays
                        ):
                            continue
                        parents[q] = p
                        depths[q] = depth + 1
                        queue.append(q)

                def score(p):
                    occupied = sum(
                        occupants.get(cell) in deadlines and occupants[cell] != i
                        for cell in view.cells(i, p)
                    )
                    return (
                        2 * depths[p] + min(24, view.dist(i, p) - distances[i])
                        + 7 * occupied, depths[p], p
                    )

                candidates = sorted((p for p in parents if p != start), key=score)
                tested = 0
                for p in candidates:
                    if not table.step_ok(i, p, p, horizon):
                        continue
                    reverse_path = [p]
                    while reverse_path[-1] != start:
                        reverse_path.append(parents[reverse_path[-1]])
                    route = list(reversed(reverse_path))
                    for delay in delays:
                        arrival = depths[p] + delay
                        if arrival > horizon:
                            continue
                        trajectory = [start] * delay + route
                        if (valid_path(table, i, trajectory)
                                and can_stay(table, i, p, arrival, horizon)):
                            return trajectory
                    tested += 1
                    if tested == 24:
                        break
            return None

        reserve(focus, path)
        displaced = 0
        while deadlines:
            i = min(deadlines, key=lambda j: (deadlines[j], -areas[j], priority[j]))
            deadline = deadlines[i]
            if deadline > horizon:
                for j in deadlines:
                    paths[j] = [poses[j]]
                return paths, None
            if displaced >= 20 or step.exhausted():
                return None, i

            candidate, reduced = None, None
            raw = table.path(i, poses[i], min(3600, cap))
            if raw:
                prefix = list(raw[:horizon + 1])
                if view.dist(i, prefix[-1]) == 0:
                    candidate, reduced = dock(
                        table, i, prefix, remaining, conflicts, horizon, deadline >= 2
                    )
                else:
                    candidate = prefix
                if candidate is not None and (
                    len(candidate) > horizon + 1
                    or not can_stay(table, i, candidate[-1], len(candidate) - 1, horizon)
                ):
                    candidate, reduced = None, None

            if candidate is None:
                candidate = refuge(i, deadline)
            if candidate is None:
                return None, i
            if reduced is not None:
                remaining = reduced
            reserve(i, candidate)
            displaced += 1
        return paths, None

    escaped = memory.get("escapes", 0)
    if (not fixed and continued and now >= 52
            and plateau >= (16 if escaped else 25)
            and call >= memory.get("next_escape", 0) and not step.exhausted()):
        masks, conflicts = geometry()
        unfinished = [
            i for i in order
            if 0 < distances[i] < view.INF
            or (distances[i] == 0 and not (masks[i] & (1 << poses[i][2])))
        ]
        if unfinished:
            trials = memory.setdefault("escape_trials", {})
            anchors = memory.setdefault("escape_anchors", {})
            focus = min(unfinished, key=lambda i: (
                trials.get(i, 0) // 2 + (areas[i] == 1), -areas[i], priority[i]
            ))
            trial = trials.get(focus, 0)
            trials[focus] = trial + 1
            memory["next_escape"] = call + 6
            proposal, blocked = escape(focus, trial, anchors.get(focus), masks, conflicts)
            if blocked is not None:
                anchors[focus] = blocked
            if proposal is not None:
                end = tuple(proposal[i][-1] for i in range(n))
                end_count = sum(view.dist(i, p) == 0 for i, p in enumerate(end))
                recent = memory.setdefault("escape_ends", [])
                allowance = 0
                if trial % 3 == 2 or plateau >= 90:
                    allowance = min(3, 1 + plateau // 45)
                if progress[0] - end_count <= allowance and end not in recent:
                    if follow(proposal):
                        memory["escapes"] = escaped + 1
                        memory["escape_until"] = now + max(map(len, proposal.values())) - 1
                        recent.append(end)
                        del recent[:-24]
                        return

    memory["routes"] = (now, routes)
    hints, traffic = {}, None
    for i, path in routes.items():
        if len(path) < 2:
            continue
        assigned = step.assigned(i)
        if assigned is not None and assigned != path[1]:
            continue
        if traffic is None:
            traffic = tb.new_table()
        traffic.add_path(i, path[:4])
        hints[i] = path[1]

    ranked = {}
    work = stage_attempts = 0

    def candidates(i, forced):
        key = (i, forced)
        if key in ranked:
            return ranked[key]
        options = step.options(i)
        distance = distances[i]
        visits = Counter(old[i] for old in history)
        pressure = visits[poses[i]] - 1
        preferred = staged.get(i)

        def score(entry):
            rank, option = entry
            p = option["pose"]
            if p == hints.get(i):
                return 0, 0, rank
            if p == preferred:
                return 1, 0, rank
            conflict = 0
            if traffic is not None:
                if not traffic.step_ok(i, poses[i], p, 0):
                    conflict = 16
                elif not traffic.step_ok(i, p, p, 1):
                    conflict = 5
                elif not traffic.step_ok(i, p, p, 2):
                    conflict = 2
            if option["wait"] and distance == 0 and not conflict:
                return 2, 0, rank
            if traffic is None and not forced and not pressure:
                return 3, 0, rank
            cost = 6 * (option["dist"] - distance) + conflict
            cost += min(11, 1 + 2 * pressure) * visits[p]
            if forced:
                cost += 2 * min(4, option["blockers"])
            if option["wait"]:
                cost += 1 + 2 * pressure
            return 3, cost, rank

        entries = [
            (rank, options[k]) for rank, k in enumerate(step.rank(i, options))
            if not forced or not options[k]["wait"]
        ]
        entries.sort(key=score)
        ranked[key] = pressure, [option for _, option in entries]
        return ranked[key]

    def resolve(pending, depth):
        for k, i in enumerate(pending):
            if step.assigned(i) is None:
                return push(i, pending[k + 1:], True, depth)
        return True

    def assign_and_push(i, p, blockers, pending, depth):
        mark = step.mark()
        step.assign(i, p)
        if resolve(blocker_order(blockers) + pending, depth + 1):
            return True
        step.undo(mark)
        return False

    def exits(j, stationary, turning):
        start = poses[j]
        queue = deque([(start, start, 0)])
        seen, moves = {start}, []
        for _ in range(28):
            if not queue:
                break
            p, first, depth = queue.popleft()
            if depth and turning.step_ok(j, p, p, 0):
                if first not in moves:
                    moves.append(first)
                    if len(moves) == 2:
                        break
                continue
            if depth == 4:
                continue
            for q in view.neighbours(j, p):
                if q in seen or not stationary.step_ok(j, p, q, 0):
                    continue
                if depth == 0 and not step.check(j, q)[0]:
                    continue
                seen.add(q)
                queue.append((q, first if depth else q, depth + 1))
        return moves

    def stage_turn(i, target, sweepers, pending, depth):
        nonlocal stage_attempts
        if stage_attempts >= 2 or step.exhausted():
            return False
        ok, blockers = step.check(i, poses[i])
        if not ok or blockers:
            return False
        stage_attempts += 1
        stationary = tb.new_table()
        stationary.add_path(i, [poses[i]])
        turning = tb.new_table()
        turning.add_path(i, [poses[i], target])

        mark = step.mark()
        step.assign(i, poses[i])
        for j in blocker_order(sweepers):
            if step.assigned(j) is not None or step.exhausted():
                continue
            for p in exits(j, stationary, turning):
                ok, blockers = step.check(j, p)
                if ok and assign_and_push(j, p, blockers, pending, depth):
                    next_staged[i] = target
                    return True
        step.undo(mark)
        return False

    def push(i, pending, forced, depth):
        nonlocal work
        if forced and (depth >= 32 or work >= 88 or step.exhausted()):
            return False

        pressure, options = candidates(i, forced)
        for option in options:
            if forced:
                if work >= 88 or step.exhausted():
                    return False
                work += 1

            p = option["pose"]
            ok, blockers = step.check(i, p)
            if ok:
                if blockers and step.exhausted():
                    continue
                if assign_and_push(i, p, blockers, pending, depth):
                    return True
                continue

            if forced or not option["turn"] or step.exhausted():
                continue
            promising = (p == hints.get(i) or p == staged.get(i)
                         or option["dist"] < distances[i])
            if not promising and pressure < 2:
                continue
            sweepers = step.sweepers(i, p)
            if sweepers is None:
                continue
            sweepers = tuple(sweepers)

            mark = step.mark()
            blockers = step.clear(i, p)
            if blockers is not None and resolve(blocker_order(blockers) + pending, depth + 1):
                next_staged[i] = p
                return True
            step.undo(mark)
            if promising and stage_turn(i, p, sweepers, pending, depth):
                return True
        return False

    initial = step.mark()
    required = {j for i in fixed for j in step.blockers_of(i)}
    if resolve(blocker_order(required), 0):
        for i in order:
            if step.assigned(i) is not None:
                continue
            work = 0
            if not push(i, (), False, 0):
                ok, blockers = step.check(i, poses[i])
                if not ok or blockers:
                    step.undo(initial)
                    next_staged.clear()
                    break
                step.assign(i, poses[i])
    else:
        step.undo(initial)

    assigned = tuple(step.assigned(i) for i in range(n))
    memory["expected"] = tuple(poses[i] if p is None else p for i, p in enumerate(assigned))
    memory["staged"] = next_staged
