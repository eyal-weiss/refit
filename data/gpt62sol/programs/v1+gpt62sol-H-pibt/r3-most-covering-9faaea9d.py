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
    priority = {i: k for k, i in enumerate(order)}
    tb = view.toolbox

    if "areas" not in memory:
        memory["areas"] = tuple(view.agents[i]["area"] for i in range(n))
    areas = memory["areas"]
    distances = tuple(step.state(i)["dist"] for i in range(n))
    base_cap = min(10000, max(2000, 64 * (view.width + view.height)))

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

    def follow():
        if len(routes) != n:
            return False
        targets = tuple(routes[i][min(1, len(routes[i]) - 1)] for i in range(n))
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        mark = step.mark()
        pending = [(i, False) for i in reversed(order)]
        required = {j for i in fixed for j in step.blockers_of(i)}
        pending.extend((i, True) for i in reversed(blocker_order(required)))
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

        memory["expected"], memory["routes"] = targets, (now, routes)
        memory["staged"] = {}
        return True

    if follow():
        return
    if escape_until is not None:
        memory.pop("escape_until")
        routes = {}

    def parking_geometry():
        masks = [0] * n
        by_cell = {}
        footprints = {}
        for i in range(n):
            x, y, heading = view.agents[i]["goal"]
            for h in range(4) if heading is None else (heading,):
                p = (x, y, h)
                if view.fits(i, p):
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
                if old == new:
                    continue
                if not new:
                    return None
                masks[j] = new
                if new & (new - 1) == 0:
                    pending.append(j)
        return masks

    def goal_masks(geometry):
        initial, conflicts = geometry
        singles = [i for i, mask in enumerate(initial)
                   if mask and mask & (mask - 1) == 0]
        reduced = propagate(initial[:], singles, conflicts)
        return initial[:] if reduced is None else reduced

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
        last = max(arrival, horizon)
        if not table.step_ok(i, p, p, last):
            return False
        return all(table.step_ok(i, p, p, t) for t in range(arrival, last))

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
            q = min(view.neighbours(i, p), key=lambda q: (view.dist(i, q), q),
                    default=p)
            if view.dist(i, q) >= d:
                break
            p = q

        result = passage, nearby, set(view.cells(i, p))
        traces[i] = result
        return result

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

    def build(seed, sequence, cap, delay_for, geometry):
        _, conflicts = geometry
        remaining = goal_masks(geometry)
        table = tb.new_table()
        result, parking = {}, {}
        horizon = 0
        for i in range(n):
            table.hold(i, poses[i], 1)

        def alternate_parking(i, path):
            p = path[-1]
            reduced = restrict(remaining, conflicts, i, p)
            if reduced is not None:
                return path, reduced
            if areas[i] > 1 and view.agents[i]["goal"][2] is None:
                arrival = len(path) - 1
                for q in view.neighbours(i, p):
                    if q == p or q[:2] != p[:2] or not table.step_ok(i, p, q, arrival):
                        continue
                    reduced = restrict(remaining, conflicts, i, q)
                    if reduced is not None and can_stay(table, i, q, arrival + 1, horizon):
                        return path + [q], reduced
                    for r in view.neighbours(i, q):
                        if r == p or r == q or r[:2] != p[:2]:
                            continue
                        reduced = restrict(remaining, conflicts, i, r)
                        if (reduced is not None and table.step_ok(i, q, r, arrival + 1)
                                and can_stay(table, i, r, arrival + 2, horizon)):
                            return path + [q, r], reduced

            for j, bits in conflicts.get((i, p[2]), ()):
                if remaining[j] and remaining[j] & ~bits == 0:
                    parking[i] = j
                    break
            return path, None

        def delay_parking(i, path, beneficiary):
            if len(path) < 2:
                return path
            passage, nearby, _ = trace(beneficiary)
            crossing = max(
                (passage.get(cell, nearby.get(cell, -1))
                 for cell in view.cells(i, path[-1])),
                default=-1,
            )
            if crossing < 0:
                return path

            latest = min(len(path) - 2, crossing + 6)
            tested = 0
            for index in range(latest, -1, -1):
                p = path[index]
                cells = view.cells(i, p)
                if any(cell in passage or cell in nearby for cell in cells):
                    continue

                delay = min(42, max(6, crossing + 10 - index))
                shifted = path[:index + 1] + [p] * delay + path[index + 1:]
                arrival = len(shifted) - 1
                if (all(table.step_ok(i, shifted[t], shifted[t + 1], t)
                        for t in range(index, arrival))
                        and can_stay(table, i, shifted[-1], arrival, horizon)):
                    return shifted

                tested += 1
                if tested == 3:
                    break
            return path

        def reserve(i, path, masks):
            nonlocal remaining, horizon
            table.add_path(i, path)
            result[i] = path
            remaining = masks
            horizon = max(horizon, len(path) - 1)

        for i, path in seed.items():
            target = path[min(1, len(path) - 1)]
            masks = restrict(remaining, conflicts, i, path[-1])
            if masks is not None and table.step_ok(i, path[0], target, 0):
                reserve(i, path, masks)

        failures = 0
        failure_limit = min(9, max(4, n // 5))
        for i in sequence:
            if i in result:
                continue
            path = table.path(i, poses[i], cap)
            if path:
                path, masks = alternate_parking(i, list(path))
                if masks is not None:
                    beneficiary = delay_for.get(i)
                    if beneficiary is not None:
                        path = delay_parking(i, path, beneficiary)
                    reserve(i, path, masks)
                    continue

            failures += 1
            if failures >= failure_limit:
                break

        return result, parking

    def merit(paths):
        return len(paths), sum(areas[i] for i in paths), -sum(map(len, paths.values()))

    if not fixed and len(routes) < n and call >= memory.get("next_plan", 0):
        if "geometry" not in memory:
            memory["geometry"] = parking_geometry()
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
            if owner is not None and owner != focus and owner not in routes:
                leaders = [owner, focus]

            seed, delay_for = {}, {}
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
                mode = attempt % 5
                if mode == 2:
                    leaders = [victim, focus] + [i for i in leaders if i != focus]
                    delay_for[victim] = focus
                elif mode == 4:
                    leaders = [focus, victim] + [i for i in leaders if i != focus]
                    delay_for[focus] = victim

            if attempt:
                sequence = leaders + [i for i in sequence if i not in leaders]
            cap = base_cap * (2 if attempt % 6 == 5 else 1)
            candidate, parking = build(seed, sequence, cap, delay_for, memory["geometry"])
            attempt += 1

            if merit(candidate) >= merit(routes) or (
                focus in candidate and focus not in routes
                and len(candidate) >= len(routes) - 1
            ):
                routes = candidate
            if len(routes) == n:
                break

        memory["parking"], memory["attempt"] = parking, attempt
        interval = 2 if attempt < 5 else min(9, 4 + n // 10)
        if plateau >= 12:
            interval = min(interval, 4)
        memory["next_plan"] = call + interval
        if follow():
            return

    def local_poses(i, start, limit, radius):
        parents = {start: None}
        depths = {start: 0}
        queue = deque([start])
        while queue and len(parents) < limit:
            p = queue.popleft()
            depth = depths[p]
            if depth == radius:
                continue
            for q in view.neighbours(i, p):
                if q in parents:
                    continue
                parents[q] = p
                depths[q] = depth + 1
                queue.append(q)
                if len(parents) == limit:
                    break
        return parents, depths

    def local_path(parents, p):
        path = []
        while p is not None:
            path.append(p)
            p = parents[p]
        path.reverse()
        return path

    def escape(focus, trial, anchor, geometry):
        _, conflicts = geometry
        remaining = goal_masks(geometry)
        table = tb.new_table()
        paths = {}
        for i in range(n):
            table.hold(i, poses[i], 1)

        mode = trial % 6
        for i in order:
            if i == focus:
                continue
            parked = distances[i] == 0 and (mode == 4 or (mode == 5 and areas[i] > 1))
            anchored = i == anchor and mode in (1, 3)
            if parked or anchored:
                paths[i] = [poses[i]]
                table.add_path(i, paths[i])

        raw = table.path(focus, poses[focus], min(8000, base_cap))
        if not raw or len(raw) < 2:
            return None, None
        path = list(raw)
        lead = (2, 5, 0, 8, 1, 3)[mode]
        window = 36 if areas[focus] > 1 else 29

        if len(path) - 1 + lead <= window:
            reduced = restrict(remaining, conflicts, focus, path[-1])
            if reduced is None:
                parents, depths = local_poses(focus, path[-1], 48, 5)
                for p, depth in depths.items():
                    if not depth or view.dist(focus, p) != 0:
                        continue
                    masks = restrict(remaining, conflicts, focus, p)
                    if masks is None:
                        continue
                    tail = local_path(parents, p)
                    t = len(path) - 1 + lead
                    if all(table.step_ok(focus, a, b, t + k)
                           for k, (a, b) in enumerate(zip(tail, tail[1:]))):
                        path.extend(tail[1:])
                        reduced = masks
                        break
                if reduced is None:
                    path.pop()
        path = ([poses[focus]] * lead + path)[:window + 1]
        if (len(path) < 2
                or view.dist(focus, path[-1]) >= distances[focus]):
            return None, None
        if view.dist(focus, path[-1]) == 0:
            masks = restrict(remaining, conflicts, focus, path[-1])
            if masks is None:
                return None, None
            remaining = masks

        horizon = len(path) - 1
        deadlines = {i: horizon + 1 for i in order if i not in paths and i != focus}
        occupants = {}
        for i in deadlines:
            for cell in view.cells(i, poses[i]):
                occupants[cell] = i

        def reserve(i, trajectory):
            paths[i] = trajectory
            table.add_path(i, trajectory)
            deadlines.pop(i, None)

            # Each new reservation can only make an existing deadline earlier.
            # Its parked tail is covered by the final stationary check.
            single = tb.new_table()
            single.add_path(i, trajectory)
            for j, old in deadlines.items():
                p = poses[j]
                for t in range(min(old, len(trajectory))):
                    if not single.step_ok(j, p, p, t):
                        deadlines[j] = t
                        break

        def refuge(i, deadline):
            parents, depths = local_poses(i, poses[i], 112, 8)

            def score(p):
                occupied = sum(
                    occupants.get(cell) in deadlines and occupants[cell] != i
                    for cell in view.cells(i, p)
                )
                distance = view.dist(i, p)
                return (2 * depths[p] + min(24, distance - distances[i])
                        + 7 * occupied, depths[p], p)

            candidates = sorted((p for p in parents if p != poses[i]), key=score)
            for p in candidates:
                depth = depths[p]
                if depth > horizon or not table.step_ok(i, p, p, horizon):
                    continue
                route = local_path(parents, p)
                for delay in (0, min(2, deadline)):
                    if delay == 0 and depth <= horizon:
                        trajectory = route
                    elif depth + delay <= horizon:
                        trajectory = [poses[i]] * delay + route
                    else:
                        continue
                    arrival = len(trajectory) - 1
                    if not all(table.step_ok(i, a, b, t)
                               for t, (a, b) in enumerate(zip(trajectory, trajectory[1:]))):
                        continue
                    if can_stay(table, i, p, arrival, horizon):
                        return trajectory
            return None

        reserve(focus, path)
        for _ in range(min(n, 18)):
            i = min(deadlines, key=lambda j: (deadlines[j], -areas[j], priority[j]),
                    default=None)
            if i is None or deadlines[i] > horizon:
                for j in deadlines:
                    paths[j] = [poses[j]]
                return paths, None
            if step.exhausted():
                return None, i

            deadline = deadlines[i]
            candidate = None
            reduced = None
            goal_path = table.path(i, poses[i], min(3200, base_cap))
            if goal_path:
                candidate = list(goal_path[:horizon + 1])
                end = candidate[-1]
                if view.dist(i, end) == 0:
                    reduced = restrict(remaining, conflicts, i, end)
                    if reduced is None:
                        candidate = None
                if candidate is not None and not can_stay(
                    table, i, end, len(candidate) - 1, horizon
                ):
                    candidate, reduced = None, None

            if candidate is None:
                candidate = refuge(i, deadline)
            if candidate is None:
                return None, i
            if reduced is not None:
                remaining = reduced
            reserve(i, candidate)

        return None, None

    escaped = memory.get("escapes", 0)
    if (not fixed and continued and now >= 72
            and plateau >= (17 if escaped else 36)
            and call >= memory.get("next_escape", 0)
            and not step.exhausted()):
        unfinished = [i for i in order if 0 < distances[i] < view.INF]
        if unfinished:
            if "geometry" not in memory:
                memory["geometry"] = parking_geometry()
            trials = memory.setdefault("escape_trials", {})
            anchors = memory.setdefault("escape_anchors", {})
            focus = min(
                unfinished,
                key=lambda i: (trials.get(i, 0) // 2 + (areas[i] == 1),
                               -areas[i], priority[i]),
            )
            trial = trials.get(focus, 0)
            trials[focus] = trial + 1
            memory["next_escape"] = call + 7
            proposal, blocked = escape(focus, trial, anchors.get(focus), memory["geometry"])
            if blocked is not None:
                anchors[focus] = blocked
            if proposal is not None:
                final = tuple(proposal[i][-1] for i in range(n))
                end_count = sum(view.dist(i, p) == 0 for i, p in enumerate(final))
                recent = memory.setdefault("escape_ends", [])
                loss = progress[0] - end_count
                if (loss <= 0 or (loss <= 2 and trial % 3 == 2)) and final not in recent:
                    saved = routes
                    routes = proposal
                    if follow():
                        memory["escapes"] = escaped + 1
                        memory["escape_until"] = now + len(proposal[focus]) - 1
                        recent.append(final)
                        del recent[:-16]
                        return
                    routes = saved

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
        key = i, forced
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
            if preferred is not None and p == preferred:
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
