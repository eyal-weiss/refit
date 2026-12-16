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
    toolbox = view.toolbox

    frame = memory.get("frame")
    if frame is not None:
        last_time, last_poses = frame
        if not last_time <= now <= last_time + 1 or (
            now == last_time and here != last_poses
        ):
            for key in (
                "plan", "retry_at", "promote", "history", "cleared",
                "focus", "last_focus", "guide",
            ):
                memory.pop(key, None)
    memory["frame"] = (now, here)

    def replay(routes, start):
        offset = now - start
        if offset < 0:
            return False

        targets = []
        for i, route in enumerate(routes):
            end = len(route) - 1
            if route[min(offset, end)] != here[i]:
                return False
            targets.append(route[min(offset + 1, end)])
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
        for i in order:
            if not place_target(i):
                step.undo(mark)
                return False
        return True

    plan = memory.get("plan")
    if plan is not None and plan[2]:
        if replay(plan[1], plan[0]):
            return
        if not fixed:
            plan = memory["plan"] = (plan[0], plan[1], False)
            memory["retry_at"] = now + 1

    distances = tuple(view.dist(i, pose) for i, pose in enumerate(here))
    if not fixed and all(d == 0 for d in distances):
        return

    history = memory.setdefault("history", [])
    total = sum(distances)
    if not history or history[-1][0] != now:
        history.append((now, here, total, distances))
        del history[:-12]

    recent = history[-5:-1]
    repeats = sum(entry[1] == here for entry in history[:-1])
    recovering = repeats > 0 or (
        len(recent) == 4 and total >= min(entry[2] for entry in recent)
    )
    stalled = len(history) >= 9 and (
        repeats >= 2 or total >= min(entry[2] for entry in history[:-5])
    )

    def first_conflict(table, i, pose, horizon):
        for tick in range(horizon):
            if not table.step_ok(i, pose, pose, tick):
                return tick
        return horizon

    def build_schedule():
        goal_cells = memory.get("goal_cells")
        if goal_cells is None:
            goal_cells = []
            for i in range(n):
                x, y, h = agents[i]["goal"]
                headings = range(4) if h is None else (h,)
                poses = ((x, y, heading) for heading in headings)
                goal_cells.append({
                    pose: frozenset(view.cells(i, pose))
                    for pose in poses if view.fits(i, pose)
                })
            memory["goal_cells"] = goal_cells
            memory["footprints"] = [
                tuple(dict.fromkeys(cells.values())) for cells in goal_cells
            ]
        footprints = memory["footprints"]

        def remaining_domains(i, pose, pending, domains):
            cells = goal_cells[i][pose]
            changes = []
            for j in pending:
                old = domains[j]
                if not old:
                    continue
                allowed = tuple(foot for foot in old if cells.isdisjoint(foot))
                if not allowed:
                    return None, j
                if len(allowed) < len(old):
                    changes.append((j, allowed))
            return changes, None

        def can_stop(table, i, pose, arrival, stationary_from):
            return all(
                table.step_ok(i, pose, pose, tick)
                for tick in range(arrival, max(arrival, stationary_from) + 1)
            )

        def choose_end(i, route, table, pending, domains, stationary_from, detour):
            changes, competitor = remaining_domains(i, route[-1], pending, domains)
            if changes is not None or agents[i]["goal"][2] is not None:
                return route, changes, competitor

            for direction in (1, -1):
                trial = list(route)
                for _ in range(3):
                    previous = trial[-1]
                    x, y, h = previous
                    pose = (x, y, (h + direction) % 4)
                    tick = len(trial) - 1
                    if pose not in view.neighbours(i, previous):
                        break
                    if not table.step_ok(i, previous, pose, tick):
                        break
                    trial.append(pose)
                    changes, _ = remaining_domains(i, pose, pending, domains)
                    if changes is not None and can_stop(
                        table, i, pose, tick + 1, stationary_from
                    ):
                        return trial, changes, None

            if not detour or agents[i]["motion"] != "forward_rotate":
                return route, None, competitor

            endings = {}
            for pose in goal_cells[i]:
                changes, _ = remaining_domains(i, pose, pending, domains)
                if changes is not None:
                    endings[pose] = changes
            if not endings:
                return route, None, competitor

            # Static approaches supply candidate suffixes. The table checks their timing.
            key = (i, tuple(endings))
            approaches = memory.setdefault("approaches", {})
            towards_goal = approaches.get(key)
            if towards_goal is None:
                towards_goal = dict.fromkeys(endings)
                frontier = list(endings)
                directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
                for _ in range(13):
                    following = []
                    for pose in frontier:
                        x, y, h = pose
                        dx, dy = directions[h]
                        predecessors = (
                            (x - dx, y - dy, h),
                            (x, y, (h + 1) % 4),
                            (x, y, (h - 1) % 4),
                        )
                        for previous in predecessors:
                            if previous in towards_goal or not view.fits(i, previous):
                                continue
                            if pose in view.neighbours(i, previous):
                                towards_goal[previous] = pose
                                following.append(previous)
                    if not following:
                        break
                    frontier = following
                approaches[key] = towards_goal

            best = None
            for offset in range(len(route) - 1, max(-1, len(route) - 15), -1):
                pose = route[offset]
                if pose not in towards_goal:
                    continue
                tail = [pose]
                while towards_goal[tail[-1]] is not None:
                    tail.append(towards_goal[tail[-1]])
                arrival = offset + len(tail) - 1
                if best is not None and arrival >= best[0]:
                    continue
                if all(
                    table.step_ok(i, a, b, offset + tick)
                    for tick, (a, b) in enumerate(zip(tail, tail[1:]))
                ) and can_stop(table, i, tail[-1], arrival, stationary_from):
                    best = (arrival, list(route[:offset]) + tail, endings[tail[-1]])
            if best is not None:
                return best[1], best[2], None
            return route, None, competitor

        def plan_in_order(sequence, hold_ticks, cap, clearance):
            routes = [None] * n
            domains = footprints[:]
            parked = []
            stationary_from = hold_ticks - 1
            failure = None

            for position, i in enumerate(sequence):
                table = toolbox.new_table()
                for j in parked:
                    table.add_path(j, routes[j])
                pending = [j for j in sequence if j != i and routes[j] is None]
                for j in pending:
                    table.hold(j, here[j], hold_ticks)

                route = table.path(i, here[i], cap)
                if not route:
                    failure = failure or (i, None)
                    continue
                route, changes, competitor = choose_end(
                    i, route, table, pending, domains, stationary_from, False
                )
                if changes is None:
                    failure = failure or (i, competitor)
                    continue

                routes[i] = route
                parked.append(i)
                stationary_from = max(stationary_from, len(route) - 1)
                for j, allowed in changes:
                    domains[j] = allowed

                if clearance and len(route) > 1:
                    lead = toolbox.new_table()
                    lead.add_path(i, route[:7])
                    sequence[position + 1:] = sorted(
                        sequence[position + 1:],
                        key=lambda j: first_conflict(lead, j, here[j], 6),
                    )
                    clearance = False

            return routes, failure

        def score(routes):
            return (
                sum(r is not None and distances[i] != 0 for i, r in enumerate(routes)),
                sum(r is not None for r in routes),
                -sum(len(r) for r in routes if r is not None),
            )

        seed = now * 1000003 + view.width * 101 + view.height
        for x, y, h in here:
            seed = (seed * 65599 + x * 101 + y * 5 + h) & 0xFFFFFFFFFFFFFFFF
        rng = random.Random(seed)
        longest = max((d for d in distances if d < view.INF), default=0)
        cap = max(1600, min(6500, 64 * (longest + 8)))

        def repair_schedule(initial, first):
            routes = initial[:]
            best = initial
            best_score = score(initial)
            attempts = [0] * n
            singleton = [None] * n
            recent_insertions = []

            def find_route(i, kept, hold_ticks, budget):
                table = toolbox.new_table()
                pending = [j for j in order if j != i and j not in kept]
                domains = footprints[:]
                stationary_from = hold_ticks - 1

                for j in order:
                    if j not in kept:
                        continue
                    route = routes[j]
                    table.add_path(j, route)
                    stationary_from = max(stationary_from, len(route) - 1)
                    cells = goal_cells[j][route[-1]]
                    for k in pending:
                        domains[k] = tuple(
                            foot for foot in domains[k] if cells.isdisjoint(foot)
                        )

                for j in pending:
                    holds = 1 + first_conflict(table, j, here[j], hold_ticks - 1)
                    table.hold(j, here[j], holds)

                route = table.path(i, here[i], budget)
                if route:
                    route, changes, _ = choose_end(
                        i, route, table, pending, domains, stationary_from, True
                    )
                    if changes is not None:
                        return route, table, stationary_from
                return None, table, stationary_from

            def route_ok(table, i, route, stationary_from):
                end = len(route) - 1
                for tick in range(max(end, stationary_from) + 1):
                    if not table.step_ok(
                        i, route[min(tick, end)], route[min(tick + 1, end)], tick
                    ):
                        return False
                return True

            rounds = min(18, 6 + n)
            budget = min(4600, max(1800, cap))
            for trial in range(rounds):
                missing = [i for i in order if routes[i] is None]
                if not missing:
                    return routes, True

                i = min(
                    missing,
                    key=lambda j: (
                        attempts[j], j != first, -agents[j]["area"], -distances[j]
                    ),
                )
                attempts[i] += 1
                parked = {j for j in order if routes[j] is not None}
                route = None
                evicted = ()

                if trial > 0 and (len(missing) <= 5 or trial % 2 == 0):
                    route, _, _ = find_route(i, parked, 1, budget)

                if not route:
                    kept = set(recent_insertions[-3:]).intersection(parked)
                    if trial % 4 == 2:
                        others = [j for j in order if j in parked and j not in kept]
                        rng.shuffle(others)
                        kept.update(others[:3])
                    if trial % 4 == 3:
                        kept.clear()

                    holds = (1, 3, 2, 5)[trial % 4]
                    witness, table, stationary_from = find_route(i, kept, holds, budget)
                    if not witness and (kept or holds > 1):
                        kept.clear()
                        witness, table, stationary_from = find_route(i, kept, 1, budget)
                    if not witness:
                        continue

                    candidates = [witness]
                    for delay in (2 + trial % 3, 6 + trial % 4):
                        shifted = [here[i]] * delay + list(witness)
                        if route_ok(table, i, shifted, stationary_from):
                            candidates.append(shifted)

                    best_insert = None
                    for candidate in candidates:
                        conflicts = []
                        for j in order:
                            if j not in parked or j in kept:
                                continue
                            other = routes[j]
                            entry = singleton[j]
                            if entry is None or entry[0] is not other:
                                reservation = toolbox.new_table()
                                reservation.add_path(j, other)
                                entry = singleton[j] = (other, reservation)
                            if not route_ok(entry[1], i, candidate, len(other) - 1):
                                conflicts.append(j)

                        insertion = (
                            len(conflicts),
                            sum(agents[j]["area"] for j in conflicts),
                            len(candidate),
                        )
                        if best_insert is None or insertion < best_insert:
                            best_insert, route, evicted = insertion, candidate, conflicts
                        if not conflicts:
                            break

                for j in evicted:
                    routes[j] = None
                routes[i] = route
                recent_insertions.append(i)
                if not evicted and len(missing) == 1:
                    return routes, True
                candidate_score = score(routes)
                if candidate_score > best_score:
                    best, best_score = routes[:], candidate_score

            return best, False

        sequence = sorted(
            order,
            key=lambda i: (-agents[i]["area"], len(footprints[i]), -distances[i]),
        )
        promote = memory.get("promote")
        if promote in sequence:
            sequence.remove(promote)
            sequence.insert(0, promote)

        tried = set()
        best = best_score = next_promote = first_missing = None
        normal_attempts = 4 if now == 0 else 2
        for attempt in range(normal_attempts + int(recovering)):
            clearance = attempt == normal_attempts
            if clearance:
                phase = now // 4
                hold_ticks = 3 + phase % 2
                budget = min(6000, 2 * cap)
                active = [i for i in order if 0 < distances[i] < view.INF]
                if active and phase % 2:
                    leader = active[(phase + repeats) % min(3, len(active))]
                    sequence.remove(leader)
                    sequence.insert(0, leader)
            else:
                hold_ticks = 2 if attempt == 0 else 1
                budget = cap if attempt == 0 else min(9000, 2 * cap)
                if (tuple(sequence), hold_ticks) in tried:
                    sequence = list(order)
                    rng.shuffle(sequence)
                    if attempt % 2 == 0:
                        sequence.sort(key=lambda i: -agents[i]["area"])

            tried.add((tuple(sequence), hold_ticks))
            routes, failure = plan_in_order(sequence[:], hold_ticks, budget, clearance)
            if failure is None:
                return routes, True

            candidate_score = score(routes)
            failed, competitor = failure
            promote = failed if competitor is None else competitor
            if best_score is None or candidate_score > best_score:
                best, best_score = routes, candidate_score
                next_promote, first_missing = promote, failed
            sequence.remove(promote)
            sequence.insert(0 if competitor is None else sequence.index(failed), promote)

        memory["promote"] = next_promote
        if now == 0 or stalled or (recovering and repeats >= 2):
            repaired, complete = repair_schedule(best, first_missing)
            if complete or (stalled and score(repaired) > best_score):
                return repaired, complete
        return best, False

    retry_early = recovering and plan is not None and now >= plan[0] + 4
    if not fixed and (now >= memory.get("retry_at", now) or retry_early):
        routes, complete = build_schedule()
        plan = memory["plan"] = (now, routes, complete)
        memory["retry_at"] = now + (4 if recovering else 6)
        if complete:
            if replay(routes, now):
                return
            plan = memory["plan"] = (now, routes, False)
            memory["retry_at"] = now + 1

    preferred = [None] * n
    suffixes = {}
    horizon = 3
    if plan is not None and now >= plan[0]:
        offset = now - plan[0]
        for i in order:
            route = plan[1][i]
            if route and offset < len(route) - 1 and route[offset] == here[i]:
                preferred[i] = route[offset + 1]
                if recovering and not fixed:
                    suffix = route[offset:offset + horizon + 1]
                    if any(pose != here[i] for pose in suffix):
                        suffixes[i] = suffix

    focus = None
    if stalled and not fixed:
        active = [i for i in order if 0 < distances[i] < view.INF]
        if active:
            previous = memory.get("focus")
            if previous is not None and previous[0] in active and now < previous[1]:
                focus = previous[0]
            else:
                last_focus = memory.setdefault("last_focus", {})
                earlier = history[0][3]
                focus = max(
                    active,
                    key=lambda i: (
                        now - last_focus.get(i, -n * 8) >= n * 2,
                        earlier[i] - distances[i] <= 1,
                        agents[i]["area"],
                        -last_focus.get(i, -n * 8),
                        distances[i],
                    ),
                )
                last_focus[focus] = now
                memory["focus"] = (focus, now + 8)

            guide = memory.get("guide")
            route = None
            if guide is not None and guide[0] == focus:
                old = guide[1]
                if len(old) > 1 and old[1] == here[focus]:
                    route = old[1:]
                elif old[0] == here[focus]:
                    route = old
            if route is None:
                cap = max(900, min(3500, 40 * (distances[focus] + 6)))
                route = toolbox.new_table().path(focus, here[focus], cap)
            if route and len(route) > 1:
                memory["guide"] = (focus, route)
                preferred[focus] = route[1]
                horizon = 5
                suffixes = {focus: [here[focus]] + list(route[:horizon])}
            else:
                focus = None

    cleared = memory.setdefault("cleared", {})
    for i in order:
        cue = cleared.pop(i, None)
        if cue is not None and cue[:2] == (now, here[i]):
            if i != focus or preferred[i] is None:
                if cue[2] != preferred[i]:
                    suffixes.pop(i, None)
                preferred[i] = cue[2]

    reserved = set(list(suffixes)[:6])
    reservations = None
    if reserved:
        reservations = toolbox.new_table()
        for i, suffix in suffixes.items():
            if i in reserved:
                reservations.add_path(i, suffix)

    ranked = {}

    def choices(i):
        if i in ranked:
            return ranked[i]

        options = step.options(i)
        trail = [entry[1][i] for entry in history[-10:]]
        previous = trail[-2] if len(trail) > 1 else None
        must_yield = (
            reservations is not None and i not in reserved
            and first_conflict(reservations, i, here[i], horizon) < horizon
        )
        if stalled:
            visit_weight, visit_cap = 6, 28
        elif repeats >= 2:
            visit_weight, visit_cap = 4, 20
        else:
            visit_weight, visit_cap = 2, 12

        def preference(option):
            pose = option["pose"]
            value = 4 * option["dist"]
            value += min(visit_cap, visit_weight * trail.count(pose))
            if option["wait"] or pose == previous:
                value += 2

            guided = pose == preferred[i]
            if must_yield:
                conflict = horizon
                if not reservations.step_ok(i, here[i], pose, 0):
                    conflict = 0
                    value += 18
                else:
                    for tick in range(1, horizon):
                        if not reservations.step_ok(i, pose, pose, tick):
                            conflict = tick
                            value += 5 * (horizon - tick)
                            break
                if focus is not None and conflict < horizon:
                    guided = False
                    value += 4 * (horizon - conflict)
            park = option["wait"] and distances[i] == 0 and not must_yield
            return not guided, not park, value

        ranked[i] = sorted(
            (options[k] for k in step.rank(i, options)), key=preference
        )
        return ranked[i]

    def push_all(pending):
        for index, j in enumerate(pending):
            if step.assigned(j) is None:
                return not step.exhausted() and place(j, True, pending[index + 1:])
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
                    cleared[i] = (now + 1, here[i], pose)
                    return True
                step.undo(mark)
        return False

    required = tuple(j for i in fixed for j in step.blockers_of(i))
    if not push_all(required):
        return
    for i in order:
        if step.assigned(i) is None and not place(i, False, ()):
            return
