import random


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    tick = step.time
    fixed = tuple(step.constrained())
    states = [step.state(i) for i in range(n)]
    poses = [state["pose"] for state in states]
    home = [state["at_goal"] for state in states]
    distances = [min(view.INF, state["dist"]) for state in states]
    arrived = sum(home)
    total = sum(distances)
    if arrived == n and not fixed:
        return

    def pin(domains, i, bit):
        if not bit or not domains[i] & bit:
            return None
        result = domains[:]
        result[i] = bit
        pending = [(i, bit)]
        while pending:
            agent, chosen = pending.pop()
            for j, denied in conflicts[agent][chosen.bit_length() - 1]:
                before = result[j]
                after = before & ~denied
                if before == after:
                    continue
                if not after:
                    return None
                result[j] = after
                if after & (after - 1) == 0:
                    pending.append((j, after))
        return result

    if "layout" not in memory:
        goal_bits = []
        footprints = []
        owners = {}
        for i in range(n):
            x, y, goal_heading = view.agents[i]["goal"]
            headings = range(4) if goal_heading is None else (goal_heading,)
            bits = {}
            by_cells = {}
            choices = []
            for h in headings:
                pose = (x, y, h)
                if not view.fits(i, pose) or view.dist(i, pose) != 0:
                    continue
                cells = frozenset(view.cells(i, pose))
                bit = by_cells.get(cells)
                if bit is None:
                    bit = 1 << len(choices)
                    by_cells[cells] = bit
                    choices.append(cells)
                    for cell in cells:
                        owners.setdefault(cell, []).append((i, bit))
                bits[pose] = bit
            goal_bits.append(bits)
            footprints.append(choices)

        conflicts = []
        for i, choices in enumerate(footprints):
            row = []
            for cells in choices:
                denied = {}
                for cell in cells:
                    for j, bit in owners[cell]:
                        if j != i:
                            denied[j] = denied.get(j, 0) | bit
                row.append(tuple(sorted(denied.items())))
            conflicts.append(row)

        raw = [(1 << len(choices)) - 1 for choices in footprints]
        base_domains = raw
        for i, bit in enumerate(raw):
            if bit and bit & (bit - 1) == 0:
                updated = pin(base_domains, i, bit)
                if updated is None:
                    base_domains = raw
                    break
                base_domains = updated

        areas = [agent["area"] for agent in view.agents]
        reach = [agent["length"] + agent["width"] + 1 for agent in view.agents]
        goal_owners = {
            cell: frozenset(i for i, _ in entries)
            for cell, entries in owners.items()
        }
        memory["layout"] = goal_bits, conflicts, base_domains, areas, reach, goal_owners
        memory["approaches"] = {}

    goal_bits, conflicts, base_domains, areas, reach, goal_owners = memory["layout"]

    if memory.get("tick") != tick - 1:
        memory.update(
            routes={}, safe=False, due=tick, last_plan=tick - 4, attempt=0,
            best_arrived=arrived, best_total=total, last_gain=tick,
            best=distances[:], progress=[tick] * n, was_home=home[:],
            visits=[{} for _ in range(n)], debt=[0] * n,
            focused=[tick - 30] * n, last_arrival=tick,
            rescue_due=tick, rescue_attempt=0, rescue_until=tick,
            rescued=[tick - 80] * n, avoid={},
        )
    memory["tick"] = tick

    if arrived > memory["best_arrived"]:
        memory["last_arrival"] = tick
    if arrived > memory["best_arrived"] or total < memory["best_total"]:
        memory["best_arrived"] = max(arrived, memory["best_arrived"])
        memory["best_total"] = min(total, memory["best_total"])
        memory["last_gain"] = tick

    visits = memory["visits"]
    progress = memory["progress"]
    debt = memory["debt"]
    focused = memory["focused"]
    for i in range(n):
        trail = visits[i]
        trail.pop(poses[i], None)
        trail[poses[i]] = tick
        if len(trail) > 26:
            del trail[next(iter(trail))]
        if home[i] or memory["was_home"][i] or distances[i] < memory["best"][i]:
            memory["best"][i] = distances[i]
            progress[i] = tick
    memory["was_home"] = home

    routes = memory["routes"]
    slipped = False
    for i, (path, cursor, lag) in list(routes.items()):
        following = min(cursor + 1, len(path) - 1)
        if poses[i] == path[following]:
            routes[i] = path, following, 0
        elif poses[i] == path[cursor] and lag < 2:
            routes[i] = path, cursor, lag + 1
            slipped = True
        else:
            del routes[i]
            slipped = True
    if slipped or fixed:
        memory["safe"] = False

    tb = view.toolbox

    def reserve(paths):
        table = tb.new_table()
        horizon = 0
        for i, path in paths.items():
            table.add_path(i, path)
            horizon = max(horizon, len(path) - 1)
        return table, horizon

    def first_conflict(table, i, path, horizon, start=0):
        end = len(path) - 1
        for t in range(start, max(horizon, end) + 1):
            a = path[min(t, end)]
            b = path[min(t + 1, end)]
            if not table.step_ok(i, a, b, t):
                return t
        return None

    def park_domains(domains, i, pose):
        bit = goal_bits[i].get(pose, 0)
        return pin(domains, i, bit) if bit else domains

    def approach(i, end):
        cache = memory["approaches"]
        key = i, end
        if key not in cache:
            toward = {end: None}
            queue = [(end, 0)]
            for pose, depth in queue:
                if depth >= 9:
                    continue
                for previous in view.neighbours(i, pose):
                    if previous not in toward:
                        toward[previous] = pose
                        queue.append((previous, depth + 1))
            cache[key] = toward
        return cache[key]

    def goal_path(i, table, domains, horizon, cap, feasible=None):
        if not domains[i]:
            return None, None
        path = table.path(i, poses[i], cap)
        if not path:
            return None, None
        path = list(path)
        updated = pin(domains, i, goal_bits[i].get(path[-1], 0))
        if updated is not None and (feasible is None or feasible(updated)):
            return path, updated
        if view.agents[i]["motion"] != "forward_backward_rotate":
            return None, None

        candidates = []
        arrival = len(path) - 1
        for end, bit in goal_bits[i].items():
            after = pin(domains, i, bit)
            if after is None or feasible is not None and not feasible(after):
                continue
            toward = approach(i, end)
            for join in range(arrival, max(-1, arrival - 10), -1):
                pose = path[join]
                if pose not in toward:
                    continue
                suffix = []
                while toward[pose] is not None:
                    pose = toward[pose]
                    suffix.append(pose)
                for delay in sorted({0, 2, max(0, horizon - join)}):
                    candidates.append((join + delay + len(suffix), join,
                                       delay, suffix, after))

        candidates.sort(key=lambda item: (item[0], -item[1]))
        for _, join, delay, suffix, after in candidates[:48]:
            candidate = path[:join + 1] + [path[join]] * delay + suffix
            if first_conflict(table, i, candidate, horizon, join) is None:
                return candidate, after
        return None, None

    def prefixes(i, depth, limit, offset=0):
        start = poses[i]
        paths = [[start]]
        seen = {start}
        for path in paths:
            if len(path) >= depth + 1:
                break
            neighbours = view.neighbours(i, path[-1])
            if offset and neighbours:
                shift = offset % len(neighbours)
                neighbours = neighbours[shift:] + neighbours[:shift]
            for pose in neighbours:
                if pose not in seen:
                    seen.add(pose)
                    paths.append(path + [pose])
            if len(paths) >= limit:
                break
        return paths[1:]

    def refuge(i, table, domains, horizon):
        start = poses[i]
        after = park_domains(domains, i, start)
        if after is not None and first_conflict(table, i, [start], horizon) is None:
            return [start], after

        def cost(path):
            distance = view.dist(i, path[-1])
            return 2 * len(path) + min(12, max(-4, distance - distances[i]))

        candidates = prefixes(i, 6, 90)
        candidates.sort(key=cost)
        for path in candidates:
            end = path[-1]
            after = park_domains(domains, i, end)
            final_tick = max(horizon, len(path) + 1)
            if after is None or not table.step_ok(i, end, end, final_tick):
                continue
            for delay in (0, 1, 2):
                candidate = [start] * delay + path
                if first_conflict(table, i, candidate, horizon) is None:
                    return candidate, after
        return None, None

    def merit(paths):
        finished = 0
        active = 0
        remaining = 0
        for i, path in paths.items():
            if path[-1] in goal_bits[i]:
                finished += 1
                active += not home[i]
                remaining += len(path) - 1
        return finished == n, active, finished, -remaining

    def seal(paths):
        table, horizon = reserve(paths)
        domains = base_domains
        for i, path in paths.items():
            domains = park_domains(domains, i, path[-1])
            if domains is None:
                return None
        missing = []
        for i in order:
            if i not in paths:
                conflict = first_conflict(table, i, [poses[i]], horizon)
                missing.append((horizon + 1 if conflict is None else conflict, i))
        missing.sort(key=lambda item: item[0])
        result = paths.copy()
        for _, i in missing:
            path, after = refuge(i, table, domains, horizon)
            if path is None:
                return None
            table.add_path(i, path)
            result[i] = path
            domains = after
            horizon = max(horizon, len(path) - 1)
        return result

    def repair(focus, old, trusted, mode):
        if focus is None:
            return None
        background = {
            i: old[i] if trusted else [poses[i]]
            for i in order if i != focus
        }
        domains = base_domains
        for i, path in background.items():
            domains = park_domains(domains, i, path[-1])
            if domains is None:
                break
        if domains is not None:
            table, horizon = reserve(background)
            path, _ = goal_path(focus, table, domains, horizon, 2200)
            if path is not None:
                background[focus] = path
                return background

        table = tb.new_table()
        path, domains = goal_path(focus, table, base_domains, 0, 3300)
        if path is None:
            return None
        delay = (4, 7, 2, 10)[mode % 4]
        path = [poses[focus]] * delay + path
        focus_horizon = len(path) - 1
        table.add_path(focus, path)
        isolated, _ = reserve({focus: path})
        result = {focus: path}
        horizon = focus_horizon
        pending = []
        for i, previous in background.items():
            hit = first_conflict(isolated, i, previous, focus_horizon)
            after = park_domains(domains, i, previous[-1])
            if hit is not None or after is None:
                deadline = hit if hit is not None else focus_horizon + 1
                pending.append((deadline, -areas[i], i))
                continue
            table.add_path(i, previous)
            result[i] = previous
            domains = after
            horizon = max(horizon, len(previous) - 1)

        pending.sort()
        for _, _, i in pending:
            cap = 1900 + 35 * min(44, distances[i])
            path, after = goal_path(i, table, domains, horizon, cap)
            if path is None:
                path, after = refuge(i, table, domains, horizon)
            if path is None:
                return None
            table.add_path(i, path)
            result[i] = path
            domains = after
            horizon = max(horizon, len(path) - 1)
        return result

    def recover(focus, attempt, stale):
        memo = {}
        orientation_budget = 320

        def feasible(domains):
            nonlocal orientation_budget
            key = tuple(domains)
            if key in memo:
                return memo[key]
            chosen = None
            choices = ()
            for i, mask in enumerate(domains):
                if not mask:
                    return False
                bits = []
                remaining = mask
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    denied = conflicts[i][bit.bit_length() - 1]
                    if all(not domains[j] & other for j, other in denied):
                        break
                    if all(domains[j] & ~other for j, other in denied):
                        bits.append(bit)
                else:
                    if not bits:
                        memo[key] = False
                        return False
                    if chosen is None or len(bits) < len(choices):
                        chosen, choices = i, bits

            if chosen is None:
                memo[key] = True
                return True
            if orientation_budget == 0:
                return True
            orientation_budget -= 1
            for bit in choices:
                after = pin(domains, chosen, bit)
                if after is not None and feasible(after):
                    return True
            memo[key] = False
            return False

        def exposure(i, path, pending):
            moves = [
                (t, a, b)
                for t, (a, b) in enumerate(zip(path, path[1:]))
                if a != b
            ]
            if not moves:
                return {}
            left = min(pose[0] for pose in path)
            right = max(pose[0] for pose in path)
            bottom = min(pose[1] for pose in path)
            top = max(pose[1] for pose in path)
            isolated = None
            hits = {}
            for j in pending:
                if j == i:
                    continue
                x, y, _ = poses[j]
                pad = reach[i] + reach[j]
                if not (left - pad <= x <= right + pad and bottom - pad <= y <= top + pad):
                    continue
                for t, a, b in moves:
                    if abs(x - a[0]) > pad or abs(y - a[1]) > pad:
                        continue
                    if isolated is None:
                        isolated = tb.new_table()
                        isolated.add_path(i, path)
                    if not isolated.step_ok(j, poses[j], poses[j], t):
                        hits[j] = t
                        break
            return hits

        root_table = tb.new_table()
        previous = memory["avoid"].get(focus)
        path = None
        if previous is not None and attempt % 4 != 3:
            j, pose = previous
            if pose == poses[j]:
                root_table.add_path(j, [pose])
                path, domains = goal_path(
                    focus, root_table, base_domains, 0, 4000, feasible
                )
                root_table = tb.new_table()
        if path is None:
            path, domains = goal_path(
                focus, root_table, base_domains, 0, 4200, feasible
            )
        if path is None:
            return None

        pending = [i for i in order if i != focus]
        deadlines = exposure(focus, path, pending)
        if deadlines:
            delay = (6, 9, 4, 12)[attempt % 4]
            path = [poses[focus]] * delay + path
            deadlines = {i: deadline + delay for i, deadline in deadlines.items()}

        table = tb.new_table()
        table.add_path(focus, path)
        paths = {focus: path}
        horizon = len(path) - 1
        moves_left = min(len(pending), 12 + n // 4)
        position = {i: k for k, i in enumerate(order)}

        def relief(i, allowed, deadline):
            start = poses[i]
            best = None
            best_score = None
            parking_cost = {}

            def park_cost(pose):
                if pose not in parking_cost:
                    parking_cost[pose] = sum(
                        2 for cell in view.cells(i, pose)
                        if any(j != i for j in goal_owners.get(cell, ()))
                    )
                return parking_cost[pose]

            def consider(candidate):
                nonlocal best, best_score
                end = candidate[-1]
                finishes = end in goal_bits[i]
                hits = exposure(i, candidate, pending)
                new_hits = [t for j, t in hits.items() if j not in deadlines]
                earlier = sum(t < deadlines[j] for j, t in hits.items() if j in deadlines)
                distance_change = view.dist(i, end) - distances[i]
                score = (
                    10 * len(new_hits) + 2 * earlier
                    + sum(max(0, 4 - t) for t in new_hits)
                    + min(24, len(candidate) - 1)
                    + 2 * min(8, max(-6, distance_change))
                )
                if not finishes:
                    score += park_cost(end) + (24 if home[i] else 5)
                    if end in visits[i] and tick - visits[i][end] < 8:
                        score += 3
                if best_score is None or score < best_score:
                    best, best_score = (candidate, hits), score
                return finishes and not new_hits and not earlier

            if home[i] or distances[i] <= 27:
                route, _ = goal_path(
                    i, table, allowed, horizon, 1200 + 45 * min(40, distances[i]), feasible
                )
                if route is not None and consider(route):
                    return best

            candidates = prefixes(i, 8, 125, attempt % 5)

            def static_cost(candidate):
                end = candidate[-1]
                extra = view.dist(i, end) - distances[i]
                return (
                    2 * len(candidate) + min(12, max(-6, extra))
                    + (0 if end in goal_bits[i] else park_cost(end))
                )

            candidates.sort(key=static_cost)
            valid = 0
            for candidate in candidates[:85]:
                end = candidate[-1]
                after = park_domains(allowed, i, end)
                if after is None or not feasible(after):
                    continue
                if not table.step_ok(i, end, end, max(horizon, len(candidate) + 3)):
                    continue
                late = max(0, min(horizon, deadline - len(candidate) + 1))
                for delay in sorted({0, min(2, late), late}):
                    route = [start] * delay + candidate
                    if first_conflict(table, i, route, horizon) is None:
                        consider(route)
                        valid += 1
                        break
                if valid >= 8:
                    break

            if best is None and not home[i] and distances[i] > 27:
                route, _ = goal_path(i, table, allowed, horizon, 2300, feasible)
                if route is not None:
                    consider(route)
            return best

        while pending:
            allowed = domains
            if deadlines:
                i = min(deadlines, key=lambda j: (deadlines[j], -areas[j], position[j]))
                deadline = deadlines[i]
            else:
                i = None
                deadline = horizon + 1
                for j in pending:
                    if not home[j]:
                        continue
                    after = park_domains(allowed, j, poses[j])
                    if after is None or not feasible(after):
                        i = j
                        break
                    allowed = after
                if i is None:
                    break

            if moves_left == 0:
                memory["avoid"][focus] = i, poses[i]
                return None
            choice = relief(i, allowed, deadline)
            if choice is None:
                memory["avoid"][focus] = i, poses[i]
                return None
            route, hits = choice
            domains = park_domains(domains, i, route[-1])
            table.add_path(i, route)
            paths[i] = route
            horizon = max(horizon, len(route) - 1)
            pending.remove(i)
            deadlines.pop(i, None)
            for j, deadline in hits.items():
                deadlines[j] = min(deadline, deadlines.get(j, deadline))
            moves_left -= 1

        for i in pending:
            paths[i] = [poses[i]]

        gained = [i for i in order if not home[i] and paths[i][-1] in goal_bits[i]]
        lost = [i for i in order if home[i] and paths[i][-1] not in goal_bits[i]]
        if len(gained) <= len(lost):
            weighted_gain = sum(2 + areas[i] for i in gained)
            weighted_loss = sum(2 + areas[i] for i in lost)
            if len(lost) > len(gained) + 1:
                return None
            if weighted_gain <= weighted_loss and not (stale >= 45 and len(gained) == len(lost)):
                return None

        memory["avoid"].pop(focus, None)
        return paths

    stale = tick - memory["last_gain"]
    stalled = stale >= 9
    locked = memory["safe"] and tick < memory["rescue_until"]
    scheduled_arrival = memory["safe"] and any(
        not home[i] and cursor < len(path) - 1 and path[-1] in goal_bits[i]
        for i, (path, cursor, _) in routes.items()
    )
    prolonged = stale >= 27 or (tick - memory["last_arrival"] >= 60 and stale >= 10)
    if not fixed and not locked and not scheduled_arrival and prolonged and tick >= memory["rescue_due"]:
        attempt = memory["rescue_attempt"]
        rescued = memory["rescued"]
        focus = max(
            (i for i in order if not home[i]),
            key=lambda i: (
                2 * min(90, tick - rescued[i]) + 5 * areas[i]
                + min(24, tick - progress[i]) + min(12, debt[i])
                - (min(45, distances[i]) if attempt % 3 == 2 else 0)
            ),
            default=None,
        )
        if focus is not None:
            rescued[focus] = tick
            memory["rescue_attempt"] = attempt + 1
            memory["rescue_due"] = tick + 11
            recovered = recover(focus, attempt, stale)
            if recovered is not None:
                routes = {i: (path, 0, 0) for i, path in recovered.items()}
                memory["routes"] = routes
                memory["safe"] = True
                memory["rescue_until"] = tick + max(len(path) - 1 for path in recovered.values())
                locked = True

    repair_due = slipped and tick - memory["last_plan"] >= 3
    ready_to_plan = tick >= memory["due"] or repair_due
    if not fixed and not locked and ready_to_plan:
        existing = {
            i: path[cursor:]
            for i, (path, cursor, _) in routes.items()
        }
        current_merit = merit(existing)
        trusted = memory["safe"] and len(existing) == n
        in_motion = any(len(path) > 1 for path in existing.values())
        if not current_merit[0] or not trusted:
            attempt = memory["attempt"]
            memory["attempt"] = attempt + 1
            rng = random.Random(1000003 * (tick + 1) + 1009 * n + 9176 * attempt)
            noise = [rng.randrange(9) for _ in range(n)]

            def choose_focus(paths):
                active = [
                    i for i in order
                    if not home[i] and (
                        i not in paths or paths[i][-1] not in goal_bits[i]
                    )
                ]
                if not active:
                    active = [i for i in order if not home[i]]
                return max(
                    active,
                    key=lambda i: (
                        3 * debt[i] + 3 * areas[i] + min(20, tick - progress[i])
                        + 2 * min(20, tick - focused[i]) + noise[i]
                    ),
                    default=None,
                )

            def build(mode, focus, carry):
                def priority(i):
                    work = min(48, distances[i])
                    if mode % 3 == 2:
                        work = (48 - work) // 3
                    else:
                        work //= 2
                    return (
                        5 * debt[i] + 6 * areas[i] + work + noise[i]
                        - 55 * home[i]
                    )

                sequence = sorted(order, key=priority, reverse=True)
                if focus is not None:
                    sequence.remove(focus)
                    sequence.insert(0, focus)

                table = tb.new_table()
                domains = base_domains
                paths = {}
                horizon = 0
                if carry:
                    for i in sequence:
                        path = existing.get(i)
                        if path is None:
                            continue
                        after = pin(domains, i, goal_bits[i].get(path[-1], 0))
                        if after is None:
                            continue
                        if first_conflict(table, i, path, horizon) is not None:
                            continue
                        table.add_path(i, path)
                        paths[i] = path
                        domains = after
                        horizon = max(horizon, len(path) - 1)

                for index, i in enumerate(sequence):
                    if i in paths:
                        continue
                    cap = 1500 + 35 * min(48, distances[i]) + 170 * debt[i]
                    if i == focus:
                        cap += 1300
                    planning_table = table
                    if mode and index < 18:
                        x, y, _ = poses[i]
                        hold = 3 + mode % 3
                        nearby = [
                            j for j in sequence[index + 1:]
                            if j not in paths
                            and abs(poses[j][0] - x) + abs(poses[j][1] - y) <= hold + 6
                        ]
                        if nearby:
                            planning_table, _ = reserve(paths)
                            for j in nearby:
                                planning_table.hold(j, poses[j], hold)
                    path, after = goal_path(i, planning_table, domains, horizon, cap)
                    if path is not None:
                        table.add_path(i, path)
                        paths[i] = path
                        domains = after
                        horizon = max(horizon, len(path) - 1)
                return paths

            chosen = None
            chosen_safe = False
            focus = choose_focus(existing)
            if attempt and (stalled or trusted and not in_motion):
                recovered = repair(focus, existing, trusted, attempt)
                if focus is not None:
                    focused[focus] = tick
                if recovered is not None:
                    score = merit(recovered)
                    if not trusted or not in_motion or score[:3] >= current_merit[:3]:
                        chosen, chosen_safe = recovered, True

            if chosen is None and (not trusted or not in_motion or attempt % 3 == 0):
                mode = 0 if attempt % 4 == 0 else attempt % 3 + 1
                lead = focus if attempt and (stalled or attempt % 3 == 1) else None
                carry = bool(attempt and attempt % 3 == 1 and existing and not stalled)
                planned = build(mode, lead, carry)
                score = merit(planned)
                if attempt == 0 and not score[0]:
                    alternative = build(1, choose_focus(planned), False)
                    if merit(alternative) > score:
                        planned = alternative
                        score = merit(planned)
                if score[0]:
                    chosen, chosen_safe = planned, True
                elif planned and (not trusted or score[:3] > current_merit[:3]):
                    sealed = None
                    if len(planned) >= max(1, 2 * n // 3):
                        sealed = seal(planned)
                    if sealed is not None:
                        chosen, chosen_safe = sealed, True
                    elif not trusted and (not existing or stalled or score >= current_merit):
                        chosen = planned

            if chosen is not None:
                routes = {i: (path, 0, 0) for i, path in chosen.items()}
                memory["routes"] = routes
                memory["safe"] = chosen_safe
                memory["rescue_until"] = tick

            for i in order:
                entry = routes.get(i)
                if entry is not None and entry[0][-1] in goal_bits[i]:
                    debt[i] = max(0, debt[i] - 1)
                else:
                    debt[i] = min(12, debt[i] + 2)
            memory["last_plan"] = tick
            memory["due"] = tick + (6 if stalled else 9)
        else:
            memory["due"] = tick + 6

    hints = {}
    if not fixed:
        hints = {
            i: path[min(cursor + 1, len(path) - 1)]
            for i, (path, cursor, _) in routes.items()
        }

    def follow(i, depth):
        if step.assigned(i) is not None:
            return True
        if depth and (depth >= 96 or step.exhausted()):
            return False
        pose = hints[i]
        ok, blockers = step.check(i, pose)
        if not ok or blockers and step.exhausted():
            return False
        step.assign(i, pose)
        for j in blockers:
            if not follow(j, depth + 1):
                return False
        return True

    if len(hints) == n and any(
        cursor < len(path) - 1 for path, cursor, _ in routes.values()
    ):
        mark = step.mark()
        if all(follow(i, 0) for i in order):
            return
        step.undo(mark)
        memory["safe"] = False
        memory["rescue_until"] = tick

    immediate = {}
    soon = {}
    sweep_pressure = set()
    for i, hint in hints.items():
        if hint != poses[i] and hint[:2] == poses[i][:2]:
            sweepers = step.sweepers(i, hint)
            if sweepers:
                sweep_pressure.update(sweepers)
        path, cursor, _ = routes[i]
        owner = 1 << i
        previous = poses[i]
        for lead in (1, 2, 3):
            pose = path[min(cursor + lead, len(path) - 1)]
            if pose != previous:
                demand = immediate if lead == 1 else soon
                for cell in view.cells(i, pose):
                    demand[cell] = demand.get(cell, 0) | owner
            previous = pose

    risk_cache = {}

    def risk(i, pose):
        key = i, pose
        if key not in risk_cache:
            others = ~(1 << i)
            value = 0
            for cell in view.cells(i, pose):
                if immediate.get(cell, 0) & others:
                    value += 8
                if soon.get(cell, 0) & others:
                    value += 2
            risk_cache[key] = value
        return risk_cache[key]

    def push_all(blockers, depth):
        for j in blockers:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    def push(i, depth):
        if depth and (depth >= 96 or step.exhausted()):
            return False

        options = step.options(i)
        ranked = list(step.rank(i, options))
        hint = hints.get(i)
        stuck = not home[i] and tick - progress[i] >= 6
        under_sweep = i in sweep_pressure
        if stuck or under_sweep or immediate or soon:
            def score(k):
                option = options[k]
                pose = option["pose"]
                value = 5 * min(view.INF, option["dist"]) + min(3, option["blockers"])
                if immediate or soon:
                    value += risk(i, pose)
                if stuck:
                    seen = visits[i].get(pose, tick - 9)
                    value += 2 * max(0, 9 - (tick - seen)) + 4 * option["wait"]
                if under_sweep:
                    value += 12 * option["wait"] + 4 * option["turn"]
                return value

            ranked.sort(key=score)

        if hint is not None and (hint != poses[i] or not under_sweep):
            ranked.sort(key=lambda k: options[k]["pose"] != hint)

        for k in ranked:
            option = options[k]
            if depth and option["wait"]:
                continue
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if not blockers:
                    step.assign(i, pose)
                    return True
                if step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if push_all(blockers, depth):
                    return True
                step.undo(mark)
            elif (
                depth == 0 and option["turn"] and not step.exhausted()
                and (pose == hint or stuck or option["dist"] < distances[i])
                and step.sweepers(i, pose)
            ):
                mark = step.mark()
                displaced = step.clear(i, pose)
                if displaced is not None and push_all(displaced, depth):
                    return True
                step.undo(mark)
        return False

    if fixed:
        mark = step.mark()
        for i in fixed:
            if not push_all(step.blockers_of(i), 0):
                step.undo(mark)
                return

    for i in order:
        if step.assigned(i) is None:
            push(i, 0)
