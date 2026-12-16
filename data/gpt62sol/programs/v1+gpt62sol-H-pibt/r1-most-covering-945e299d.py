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
        for i in range(n):
            bit = base_domains[i]
            if bit and bit & (bit - 1) == 0:
                updated = pin(base_domains, i, bit)
                if updated is None:
                    base_domains = raw
                    break
                base_domains = updated
        areas = [agent["area"] for agent in view.agents]
        padding = [
            1 if agent["area"] == 1 else agent["length"] + agent["width"]
            for agent in view.agents
        ]
        memory["layout"] = goal_bits, conflicts, base_domains, areas, padding
        memory["approaches"] = {}

    goal_bits, conflicts, base_domains, areas, padding = memory["layout"]
    if memory.get("tick") != tick - 1:
        memory.update(
            routes={}, safe=False, due=tick, last_plan=tick - 4, attempt=0,
            best_arrived=arrived, best_total=total, last_gain=tick,
            best=distances[:], progress=[tick] * n, was_home=home[:],
            visits=[{} for _ in range(n)], debt=[0] * n,
            focused=[tick - 30] * n, recovery_count=[0] * n,
            recovery_time=[tick - 100] * n, avoid={},
            last_recovery=tick - 12, protected_until=tick,
        )
    memory["tick"] = tick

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

    def approach(i, end, limit):
        cache = memory["approaches"]
        key = i, end, limit
        if key not in cache:
            toward = {end: None}
            queue = [(end, 0)]
            for pose, depth in queue:
                if depth >= limit:
                    continue
                for previous in view.neighbours(i, pose):
                    if previous not in toward:
                        toward[previous] = pose
                        queue.append((previous, depth + 1))
            cache[key] = toward
        return cache[key]

    def goal_path(i, table, domains, horizon, cap, deep=False):
        if not domains[i]:
            return None, None
        path = table.path(i, poses[i], cap)
        if not path:
            return None, None
        path = list(path)
        updated = pin(domains, i, goal_bits[i].get(path[-1], 0))
        if updated is not None:
            return path, updated
        if view.agents[i]["motion"] != "forward_backward_rotate":
            return None, None

        limit = 14 if deep else 9
        candidates = []
        arrival = len(path) - 1
        for end, bit in goal_bits[i].items():
            after = pin(domains, i, bit)
            if after is None:
                continue
            toward = approach(i, end, limit)
            for join in range(arrival, max(-1, arrival - limit - 1), -1):
                pose = path[join]
                if pose not in toward:
                    continue
                suffix = []
                while toward[pose] is not None:
                    pose = toward[pose]
                    suffix.append(pose)
                delays = {0, 2, max(0, horizon - join)}
                if deep:
                    delays.add(4)
                for delay in sorted(delays):
                    candidates.append((join + delay + len(suffix), join,
                                       delay, suffix, after))

        candidates.sort(key=lambda item: (item[0], -item[1]))
        for _, join, delay, suffix, after in candidates[:72 if deep else 48]:
            candidate = path[:join + 1] + [path[join]] * delay + suffix
            if first_conflict(table, i, candidate, horizon, join) is None:
                return candidate, after
        return None, None

    def refuge(i, table, domains, horizon, wide=False):
        start = poses[i]
        after = park_domains(domains, i, start)
        if after is not None and first_conflict(table, i, [start], horizon) is None:
            return [start], after

        prefixes = [[start]]
        seen = {start: 0}
        max_length = 11 if wide else 7
        max_prefixes = 200 if wide else 90
        for path in prefixes:
            if len(path) >= max_length:
                continue
            for pose in view.neighbours(i, path[-1]):
                if pose == path[-1]:
                    continue
                first = pose if len(path) == 1 else path[1]
                bit = 1 << prefixes[0].index(start)
                if wide:
                    # Keep a second approach to a pose when the first move differs.
                    first_moves = first_steps
                    bit = first_moves.get(first, 0)
                    if not bit:
                        bit = 1 << len(first_moves)
                        first_moves[first] = bit
                used = seen.get(pose, 0)
                if pose == start or used & bit or (wide and used.bit_count() >= 2):
                    continue
                seen[pose] = used | bit
                prefixes.append(path + [pose])
            if len(prefixes) >= max_prefixes:
                break

        def cost(path):
            distance = view.dist(i, path[-1])
            return 2 * len(path) + min(12, max(-4, distance - distances[i]))

        prefixes = prefixes[1:]
        prefixes.sort(key=cost)
        delays = (0, 1, 2, 3, 5) if wide else (0, 1, 2)
        for path in prefixes:
            end = path[-1]
            after = park_domains(domains, i, end)
            final_tick = max(horizon, len(path) + 1)
            if after is None or not table.step_ok(i, end, end, final_tick):
                continue
            for delay in delays:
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

    def recover(focus, old, trusted, variant):
        def bounds(i, path):
            pad = padding[i]
            return (
                min(p[0] for p in path) - pad,
                max(p[0] for p in path) + pad,
                min(p[1] for p in path) - pad,
                max(p[1] for p in path) + pad,
            )

        def intersects(a, b):
            return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]

        flexible = {
            j: old[j] if trusted else [poses[j]]
            for j in order if j != focus
        }
        boxes = {j: bounds(j, path) for j, path in flexible.items()}
        standing = {j: [poses[j]] for j in flexible}
        standing_boxes = {j: bounds(j, path) for j, path in standing.items()}
        priority = {j: k for k, j in enumerate(order)}
        committed = {}
        pending = {}
        displaced_by = {}
        committed_domains = base_domains
        all_domains = base_domains
        clearance = (5, 8, 3, 11)[variant % 4]
        avoid = memory["avoid"].get(focus)

        seed = tb.new_table()
        for j in flexible:
            if j == avoid:
                seed.add_path(j, standing[j])
            else:
                seed.hold(j, poses[j], 3 + variant % 3)
        path, after = goal_path(focus, seed, base_domains, 0, 3300, True)
        if path is None:
            path, after = goal_path(
                focus, tb.new_table(), base_domains, 0, 2600, True
            )
        if path is None:
            return None
        path = [poses[focus]] * clearance + path
        focus_time = len(path) - 1

        def inspect(i, candidate, domains):
            probe, horizon = reserve({i: candidate})
            box = bounds(i, candidate)
            removed = []
            for j, previous in flexible.items():
                hit = None
                if intersects(box, boxes[j]):
                    hit = first_conflict(probe, j, previous, horizon)
                if hit is None:
                    updated = park_domains(domains, j, previous[-1])
                    if updated is not None:
                        domains = updated
                        continue
                    hit = horizon + 1
                removed.append((j, hit))
            return removed, domains, probe, box

        def install(i, candidate, domains, inspection):
            nonlocal committed_domains, all_domains
            committed[i] = candidate
            committed_domains = domains
            removed, all_domains, probe, box = inspection
            for j, hit in removed:
                del flexible[j]
                pending[j] = hit
                displaced_by[j] = i
            horizon = len(candidate) - 1
            for j in pending:
                if pending[j] == 0 or not intersects(box, standing_boxes[j]):
                    continue
                hit = first_conflict(probe, j, standing[j], horizon)
                if hit is not None:
                    pending[j] = min(pending[j], hit)

        def reserve_starts(table, agents, duration):
            for j in agents:
                pose = poses[j]
                hold = 1
                while hold < duration and table.step_ok(j, pose, pose, hold - 1):
                    hold += 1
                table.hold(j, pose, hold)

        def remember_failure(i):
            while displaced_by[i] != focus:
                i = displaced_by[i]
            memory["avoid"][focus] = i

        install(focus, path, after, inspect(focus, path, after))
        moved = 0
        while pending:
            i = min(
                pending,
                key=lambda j: (pending[j], -areas[j], priority[j]),
            )
            if moved >= 22 or step.exhausted():
                remember_failure(i)
                return None
            del pending[i]
            moved += 1

            cap = 1350 + 30 * min(45, distances[i]) + 90 * areas[i]
            combined = dict(committed)
            combined.update(flexible)
            table, horizon = reserve(combined)
            reserve_starts(table, pending, 2 + variant % 2)
            candidate, after_all = goal_path(i, table, all_domains, horizon, cap, True)
            if candidate is None:
                candidate, after_all = refuge(i, table, all_domains, horizon, True)
            if candidate is not None:
                after_core = park_domains(committed_domains, i, candidate[-1])
                probe, _ = reserve({i: candidate})
                install(i, candidate, after_core,
                        ([], after_all, probe, bounds(i, candidate)))
                continue

            # Release further paths only where the new route conflicts with them.
            best = None
            best_score = None
            for protect_starts in (True, False):
                table, horizon = reserve(committed)
                if protect_starts:
                    reserve_starts(table, pending, 3)
                    x, y, _ = poses[i]
                    nearby = [
                        j for j in flexible
                        if abs(poses[j][0] - x) + abs(poses[j][1] - y) <= 6
                    ]
                    reserve_starts(table, nearby, 3 + variant % 2)

                candidate, after_core = goal_path(
                    i, table, committed_domains, horizon, cap + 500, True
                )
                if candidate is not None:
                    inspection = inspect(i, candidate, after_core)
                    removed = inspection[0]
                    score = (
                        sum(3 + areas[j] + 2 * home[j] for j, _ in removed)
                        + (len(candidate) - 1) // 4
                    )
                    if best_score is None or score < best_score:
                        best = candidate, after_core, inspection
                        best_score = score
                    if len(removed) <= 1:
                        break

                parking, after_core = refuge(
                    i, table, committed_domains, horizon, True
                )
                if parking is not None:
                    inspection = inspect(i, parking, after_core)
                    removed = inspection[0]
                    score = (
                        sum(3 + areas[j] + 2 * home[j] for j, _ in removed)
                        + (len(parking) - 1) // 4
                        + (0 if parking[-1] in goal_bits[i] else 5)
                    )
                    if best_score is None or score < best_score:
                        best = parking, after_core, inspection
                        best_score = score
                    if len(removed) <= 1:
                        break

            if best is None:
                remember_failure(i)
                return None
            candidate, after_core, inspection = best
            install(i, candidate, after_core, inspection)

        committed.update(flexible)
        memory["avoid"].pop(focus, None)
        return committed, focus_time

    stalled = tick - memory["last_gain"] >= 9
    repair_due = slipped and tick - memory["last_plan"] >= 3
    ready_to_plan = tick >= memory["due"] or repair_due
    protected = memory["safe"] and tick < memory["protected_until"]
    if not fixed and ready_to_plan and not protected:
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
            stall_age = tick - memory["last_gain"]
            if (
                focus is not None
                and stall_age >= (26 if trusted and in_motion else 17)
                and tick - memory["last_recovery"] >= 10
                and not step.exhausted()
            ):
                last = memory["recovery_time"]
                counts = memory["recovery_count"]
                candidates = [
                    i for i in order
                    if not home[i] and goal_bits[i] and (
                        i not in existing or existing[i][-1] not in goal_bits[i]
                    )
                ]
                if not candidates:
                    candidates = [i for i in order if not home[i] and goal_bits[i]]
                if candidates:
                    rescue_focus = max(
                        candidates,
                        key=lambda i: (
                            -counts[i], min(80, tick - last[i]),
                            3 * areas[i] + debt[i] + noise[i],
                        ),
                    )
                    variant = counts[rescue_focus]
                    counts[rescue_focus] += 1
                    last[rescue_focus] = tick
                    memory["last_recovery"] = tick
                    recovered = recover(rescue_focus, existing, trusted, variant)
                    if recovered is not None:
                        chosen, arrival_time = recovered
                        chosen_safe = True
                        memory["protected_until"] = tick + arrival_time

            if chosen is None and attempt and (stalled or trusted and not in_motion):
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
