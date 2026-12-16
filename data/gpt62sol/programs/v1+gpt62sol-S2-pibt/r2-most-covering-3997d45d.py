import random


memory = {}


def generate(order, step, view):
    n = step.n_agents
    now = step.time
    poses = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())
    previous_time = memory.get("time")
    if previous_time != now - 1 and (
        previous_time != now or memory.get("poses") != poses
    ):
        memory.clear()
        memory.update(
            routes=[None] * n,
            epoch=now,
            prefix_end=None,
            trails=[[] for i in range(n)],
            recent=[],
            next_plan=now,
            last_plan=now - 10,
            last_progress=now,
            best_distance=None,
            best_goals=0,
            goal_progress=now,
            rescue_after=now + 16,
            rescue_leader=None,
            rescue_tries=[0] * n,
            round=0,
            passage_after=now + 44,
            passage_leader=None,
            passage_tries=[0] * n,
            passage_blocks=[None] * n,
            passage_ends=[],
        )

    if previous_time != now or memory.get("poses") != poses:
        recent = memory["recent"]
        recent.append(poses)
        if len(recent) > 20:
            del recent[0]
        for trail, pose in zip(memory["trails"], poses):
            trail.append(pose)
            if len(trail) > 12:
                del trail[0]

    memory["time"] = now
    memory["poses"] = poses
    trails = memory["trails"]
    toolbox = view.toolbox
    areas = [agent["area"] for agent in view.agents]

    def suffixes(routes, epoch):
        age = now - epoch
        result = [None] * n
        for i, path in enumerate(routes):
            if path:
                cursor = min(age, len(path) - 1)
                if path[cursor] == poses[i]:
                    result[i] = path[cursor:]
        return result

    def next_poses(routes):
        return [path[min(1, len(path) - 1)] if path else None for path in routes]

    def replay(targets):
        if any(target is None for target in targets):
            return False
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        mark = step.mark()
        pending = list(reversed(order))
        for i in reversed(fixed):
            pending.extend(reversed(tuple(step.blockers_of(i))))

        while pending:
            i = pending.pop()
            if step.assigned(i) is not None:
                continue
            if step.exhausted():
                step.undo(mark)
                return False
            ok, blockers = step.check(i, targets[i])
            if not ok:
                step.undo(mark)
                return False
            step.assign(i, targets[i])
            pending.extend(reversed(tuple(blockers)))
        return True

    routes = memory["routes"]
    prefix_end = memory["prefix_end"]
    prefix_finished = prefix_end is not None and now >= prefix_end
    aligned = [None] * n if prefix_finished else suffixes(routes, memory["epoch"])
    targets = next_poses(aligned)
    complete = all(path is not None for path in aligned)
    if complete and replay(targets):
        return

    states = [step.state(i) for i in range(n)]
    distances = [state["dist"] for state in states]
    active = [i for i in order if not states[i]["at_goal"]]
    if not active and not fixed:
        return

    total_distance = sum(distances)
    if memory["best_distance"] is None or total_distance < memory["best_distance"]:
        memory["best_distance"] = total_distance
        memory["last_progress"] = now

    goal_count = sum(state["at_goal"] for state in states)
    if goal_count > memory["best_goals"]:
        memory["best_goals"] = goal_count
        memory["goal_progress"] = now

    dry = now - memory["last_progress"]
    goal_dry = now - memory["goal_progress"]
    stalled = next((i for i in active if trails[i].count(poses[i]) >= 4), None)
    rescue_due = now >= memory["rescue_after"] and (
        memory["rescue_leader"] in active
        or dry >= 16
        or (stalled is not None and goal_dry >= max(24, n // 2))
    )
    passage_due = n >= 20 and now >= memory["passage_after"] and (
        memory["passage_leader"] in active
        or (dry >= 15 and goal_dry >= 20)
        or (stalled is not None and goal_dry >= 42)
    )
    since_plan = now - memory["last_plan"]
    lost = sum(routes[i] is not None and aligned[i] is None for i in active)
    due = (
        prefix_finished
        or rescue_due
        or passage_due
        or now >= memory["next_plan"]
        or (since_plan >= 4 and (complete or lost >= max(2, len(active) // 3)))
        or (since_plan >= 6 and (stalled is not None or dry >= 10))
    )

    if active and not fixed and due and since_plan > 0 and not step.exhausted():
        serial = memory["round"]
        cap = max(1800, min(7600, 120000 // max(1, n)))
        base = tuple(
            sorted(order, key=lambda i: (states[i]["at_goal"], -areas[i], -distances[i]))
        )
        retained = aligned if prefix_end is None and not complete else [None] * n
        route_cache = {}
        solo_cells = {}

        def empty_table(hold):
            table = toolbox.new_table()
            for i, pose in enumerate(poses):
                table.hold(i, pose, hold)
            return table

        def build(priority, hold, limit, saved=None):
            table = empty_table(hold)
            result = [None] * n
            if saved is not None:
                for i in priority:
                    path = saved[i]
                    if path and table.step_ok(i, path[0], path[min(1, len(path) - 1)], 0):
                        table.add_path(i, path)
                        result[i] = path

            for k, i in enumerate(priority):
                if step.exhausted():
                    break
                if result[i] is not None or distances[i] >= view.INF:
                    continue
                key = (hold, limit, priority[:k + 1])
                if saved is None and key in route_cache:
                    path = route_cache[key]
                else:
                    path = table.path(i, poses[i], limit)
                    if saved is None:
                        route_cache[key] = path
                if path:
                    table.add_path(i, path)
                    result[i] = path
            return result

        def grade(candidate):
            covered = sum(path is not None for path in candidate)
            rescued = stalled is not None and candidate[stalled] is not None
            moving = sum(candidate[i] is not None for i in active)
            cost = sum(len(path) - 1 for path in candidate if path)
            return covered == n, 3 * covered + 4 * rescued, moving, -cost

        def transit_cells(i):
            if i not in solo_cells:
                here = poses[i]
                distance = distances[i]
                cells = set(view.cells(i, here))
                if distance < view.INF:
                    for _ in range(min(distance, 120)):
                        following = min(
                            view.neighbours(i, here), key=lambda p: view.dist(i, p)
                        )
                        new_distance = view.dist(i, following)
                        if new_distance >= distance:
                            break
                        here, distance = following, new_distance
                        cells.update(view.cells(i, here))
                solo_cells[i] = cells
            return solo_cells[i]

        def promote(priority, agents):
            front = set(agents)
            return tuple(agents) + tuple(i for i in priority if i not in front)

        def directed_orders(priority, candidate):
            missed = [
                i for i in priority
                if candidate[i] is None and distances[i] < view.INF
            ]
            if stalled in missed:
                missed.remove(stalled)
                missed.insert(0, stalled)
            parked = {}
            variants = []
            for i in missed[:2]:
                index = priority.index(i)
                corridor = transit_cells(i)
                conflicts = []
                for k, j in enumerate(priority[:index]):
                    if candidate[j] is None:
                        continue
                    if j not in parked:
                        parked[j] = set(view.cells(j, candidate[j][-1]))
                    overlap = len(corridor & parked[j])
                    if overlap:
                        conflicts.append((overlap, areas[j], -k, k))
                if conflicts:
                    anchor = max(conflicts)[3]
                    variants.append(
                        priority[:anchor] + (i,) + priority[anchor:index]
                        + priority[index + 1:]
                    )
                variants.append(promote(priority, (i,)))
            if missed:
                variants.append(promote(base, missed))
            return variants

        def stage(candidate):
            horizon = 7 if serial % 2 == 0 else 9
            table = empty_table(1)
            result = [None] * n

            def fits_schedule(i, path, delay=0):
                last = len(path) - 1
                for t in range(horizon):
                    a = path[min(last, max(0, t - delay))]
                    b = path[min(last, max(0, t + 1 - delay))]
                    if not table.step_ok(i, a, b, t):
                        return False
                return True

            for i in base:
                if step.exhausted():
                    return None, horizon
                if candidate[i]:
                    path = candidate[i][:horizon + 1]
                    if fits_schedule(i, path):
                        table.add_path(i, path)
                        result[i] = path

            def first_conflict(i):
                here = poses[i]
                for t in range(horizon):
                    if not table.step_ok(i, here, here, t):
                        return t
                return horizon

            missing = [i for i in base if result[i] is None]
            missing.sort(key=first_conflict)
            for i in missing:
                if step.exhausted():
                    return None, horizon
                here = poses[i]
                queue = [(here,)]
                seen = {here}
                chosen = None
                best_score = None

                for path in queue:
                    end = path[-1]
                    moves = len(path) - 1
                    gain = distances[i] - view.dist(i, end)
                    score = (
                        4 * max(-12, min(12, gain))
                        - moves - min(4, trails[i].count(end)),
                        -moves,
                    )
                    if best_score is None or score > best_score:
                        for delay in range(3 if moves else 1):
                            if fits_schedule(i, path, delay):
                                chosen = (here,) * delay + path
                                best_score = score
                                break
                    if moves < 5 and len(queue) < 56:
                        for following in view.neighbours(i, end):
                            if following not in seen:
                                seen.add(following)
                                queue.append(path + (following,))
                                if len(queue) == 56:
                                    break

                if chosen is None:
                    return None, horizon
                table.add_path(i, chosen)
                result[i] = chosen

            end_poses = tuple(path[-1] for path in result)
            if end_poses in memory["recent"]:
                return None, horizon
            gain = sum(
                max(-12, min(12, distances[i] - view.dist(i, end_poses[i])))
                for i in range(n)
            )
            if gain <= 0 and (dry < 12 or gain < -4):
                return None, horizon
            return result, horizon

        def coordinated_passage(candidate):
            tries = memory["passage_tries"]
            remembered_blocks = memory["passage_blocks"]
            focus = memory["passage_leader"]
            leaders = sorted(
                (i for i in active if 0 < distances[i] < view.INF),
                key=lambda i: (
                    i != focus,
                    6 * tries[i] - areas[i]
                    - 2 * min(5, trails[i].count(poses[i]))
                    - min(12, states[i]["elapsed"] // 6)
                    + min(16, distances[i]) // 4,
                ),
            )
            if not leaders:
                return None

            owners = {
                cell: i
                for i, here in enumerate(poses)
                for cell in view.cells(i, here)
            }
            reach = [
                agent["length"] + agent["width"] + 1 for agent in view.agents
            ]
            contacts_cache = {}
            distance_cache = {}
            clearances_cache = {}
            goal_probes = 0

            def contacts(i, pose):
                key = (i, pose)
                if key not in contacts_cache:
                    contacts_cache[key] = frozenset(
                        owners[cell]
                        for cell in view.cells(i, pose)
                        if cell in owners and owners[cell] != i
                    )
                return contacts_cache[key]

            def distance(i, pose):
                key = (i, pose)
                if key not in distance_cache:
                    distance_cache[key] = view.dist(i, pose)
                return distance_cache[key]

            def park_ok(table, i, pose, first, last):
                return all(table.step_ok(i, pose, pose, t) for t in range(first, last))

            def downhill(i, limit, variant):
                path = [poses[i]]
                for _ in range(limit):
                    here = path[-1]
                    moves = [
                        p for p in view.neighbours(i, here)
                        if distance(i, p) < distance(i, here)
                    ]
                    if not moves:
                        break
                    path.append(min(moves, key=lambda p: (
                        len(contacts(i, p)),
                        trails[i].count(p),
                        (p[2] + variant) % 4,
                        p,
                    )))
                return tuple(path)

            def spatial_clearances(i):
                if i not in clearances_cache:
                    here = poses[i]
                    queue = [((here,), frozenset())]
                    seen = {here}
                    for path, touched in queue:
                        if len(path) >= 12 or len(queue) >= 136:
                            continue
                        for p in view.neighbours(i, path[-1]):
                            if p in seen:
                                continue
                            seen.add(p)
                            queue.append((path + (p,), touched | contacts(i, p)))
                            if len(queue) >= 136:
                                break
                    clearances_cache[i] = queue[1:]
                return clearances_cache[i]

            def schedule(table, i, route, departure, horizon):
                path = [route[0]] * (departure + 1)
                waited = 0
                for p in route[1:]:
                    here = path[-1]
                    t = len(path) - 1
                    while t < horizon and not table.step_ok(i, here, p, t):
                        if waited == 3 or not table.step_ok(i, here, here, t):
                            return None
                        path.append(here)
                        waited += 1
                        t += 1
                    if t >= horizon:
                        return None
                    path.append(p)
                return tuple(path)

            def clearance_options(table, i, deadlines, horizon):
                nonlocal goal_probes
                deadline = deadlines[i]
                stationary = {j for j, t in enumerate(deadlines) if t >= 0 and j != i}
                found = {}

                def value(end, touched, moves):
                    new_distance = distance(i, end)
                    gain = max(-12, min(12, distances[i] - new_distance))
                    return (
                        5 * gain + 10 * (new_distance == 0) - 2 * moves
                        - 22 * len(contacts(i, end) & stationary)
                        - 6 * len(touched & stationary)
                        - min(5, trails[i].count(end))
                    )

                def record(path):
                    end = path[-1]
                    touched = set()
                    moves = 0
                    for a, b in zip(path, path[1:]):
                        if a != b:
                            touched.update(contacts(i, b))
                            moves += 1
                    key = (value(end, touched, moves), -len(path))
                    if end not in found or key > found[end][0]:
                        found[end] = (key, path)

                if goal_probes < 14 and distances[i] < view.INF and not step.exhausted():
                    goal_probes += 1
                    goal_path = table.path(i, poses[i], 650)
                    if goal_path and len(goal_path) > 1:
                        last = min(horizon, len(goal_path) - 1)
                        for k in dict.fromkeys((last, max(1, last - 3))):
                            if park_ok(table, i, goal_path[k], k, horizon):
                                record(tuple(goal_path[:k + 1]))

                ranked = sorted(
                    spatial_clearances(i),
                    key=lambda entry: -value(entry[0][-1], entry[1], len(entry[0]) - 1),
                )
                reversible = view.agents[i]["motion"] in (
                    "forward_backward_rotate", "translate4"
                )
                for index, (route, _) in enumerate(ranked):
                    if step.exhausted() or (index >= 27 and len(found) >= 4):
                        break
                    if index >= 76 and found:
                        break
                    moves = len(route) - 1
                    latest = min(deadline, horizon - moves)
                    if latest < 0:
                        continue
                    for departure in dict.fromkeys((latest, 0, max(0, latest - 3))):
                        path = schedule(table, i, route, departure, horizon)
                        if path is None:
                            continue
                        end = path[-1]
                        arrival = len(path) - 1
                        can_park = park_ok(table, i, end, arrival, horizon)
                        if can_park:
                            record(path)

                        if states[i]["at_goal"] and reversible and index < 20:
                            reverse = route[::-1]
                            for release in dict.fromkeys((
                                horizon - moves,
                                max(arrival, horizon - moves - 3),
                                max(arrival, deadline + 1),
                            )):
                                if (
                                    release < arrival or release + moves > horizon
                                    or not park_ok(table, i, end, arrival, release)
                                ):
                                    continue
                                returning = schedule(table, i, reverse, release, horizon)
                                if returning is None:
                                    continue
                                finish = len(returning) - 1
                                if park_ok(table, i, poses[i], finish, horizon):
                                    record(path + returning[arrival + 1:])
                                    break
                        if can_park:
                            break

                choices = sorted(found.values(), key=lambda entry: entry[0], reverse=True)
                return [path for _, path in choices[:3]]

            def attempt_passage(leader, retry, node_limit):
                variant = tries[leader]
                tries[leader] += 1
                delay = (3, 5, 2, 7, 1, 4, 0)[variant % 7]
                span = (17 if variant % 2 else 27) if retry else 25
                limit = span - delay
                source = candidate[leader]
                avoid = remembered_blocks[leader]
                if retry and avoid is not None:
                    diverted = empty_table(1)
                    diverted.add_path(avoid, (poses[avoid],))
                    source = diverted.path(leader, poses[leader], 1800)
                elif variant % 3 == 2:
                    source = None

                route = [poses[leader]]
                if source:
                    for pose in source[1:3 * limit + 1]:
                        if pose != route[-1]:
                            route.append(pose)
                            if len(route) > limit:
                                break
                required_gain = min(2, distances[leader])
                if distances[leader] - distance(leader, route[-1]) < required_gain:
                    route = downhill(leader, limit, variant)
                if distances[leader] - distance(leader, route[-1]) < required_gain:
                    return None

                route = (poses[leader],) * delay + tuple(route)
                horizon = len(route) + 1
                table = empty_table(1)
                if any(
                    not table.step_ok(leader, a, b, t)
                    for t, (a, b) in enumerate(zip(route, route[1:]))
                ):
                    return None
                if not park_ok(table, leader, route[-1], len(route) - 1, horizon):
                    return None

                nodes = 0
                hardest = None
                hardest_depth = -1

                def extend(table, reserved, deadlines, i, path):
                    nonlocal nodes, hardest, hardest_depth
                    nodes += 1
                    table.add_path(i, path)
                    reserved = reserved + ((i, path),)
                    deadlines = list(deadlines)
                    deadlines[i] = -1

                    left = min(p[0] for p in path) - reach[i]
                    right = max(p[0] for p in path) + reach[i]
                    top = min(p[1] for p in path) - reach[i]
                    bottom = max(p[1] for p in path) + reach[i]
                    for j, deadline in enumerate(deadlines):
                        if deadline <= 0:
                            continue
                        x, y, _ = poses[j]
                        margin = reach[j]
                        if (
                            x + margin < left or x - margin > right
                            or y + margin < top or y - margin > bottom
                        ):
                            continue
                        for t in range(deadline):
                            if not table.step_ok(j, poses[j], poses[j], t):
                                deadlines[j] = t
                                break

                    blocked = min(
                        (j for j, t in enumerate(deadlines) if 0 <= t < horizon),
                        key=lambda j: (deadlines[j], -areas[j], j),
                        default=None,
                    )
                    if blocked is None:
                        return reserved
                    if nodes >= node_limit or step.exhausted():
                        return None

                    options = clearance_options(table, blocked, deadlines, horizon)
                    if not options and len(reserved) > hardest_depth:
                        hardest = blocked
                        hardest_depth = len(reserved)
                    for k, escape in enumerate(options):
                        if nodes >= node_limit or step.exhausted():
                            break
                        if k:
                            table = empty_table(1)
                            for j, saved in reserved:
                                table.add_path(j, saved)
                        solution = extend(table, reserved, deadlines, blocked, escape)
                        if solution is not None:
                            return solution
                    return None

                reserved = extend(table, (), [horizon] * n, leader, route)
                if reserved is None:
                    if hardest is not None:
                        remembered_blocks[leader] = hardest
                    return None

                result = [None] * n
                for i, path in reserved:
                    result[i] = path

                background = toolbox.new_table()
                for i, path in enumerate(result):
                    if path is None:
                        background.hold(i, poses[i], horizon + 1)
                    else:
                        background.add_path(i, path)

                tested = 0
                for i in active:
                    if result[i] is not None or distances[i] >= view.INF:
                        continue
                    if tested == 12 or step.exhausted():
                        break
                    tested += 1
                    proposals = [downhill(i, horizon, variant)]
                    if candidate[i]:
                        proposals.insert(0, candidate[i][:horizon + 1])

                    best_path = None
                    best_distance = distances[i]
                    for path in proposals:
                        last = len(path) - 1
                        for t in range(last):
                            if not background.step_ok(i, path[t], path[t + 1], t):
                                last = t
                                break
                        for k in range(last, 0, -1):
                            end_distance = distance(i, path[k])
                            if end_distance < best_distance and park_ok(
                                background, i, path[k], k, horizon
                            ):
                                best_path = path[:k + 1]
                                best_distance = end_distance
                                break
                    if best_path is not None:
                        background.add_path(i, best_path)
                        result[i] = best_path

                for i in range(n):
                    if result[i] is None:
                        result[i] = (poses[i],)
                ending = tuple(path[-1] for path in result)
                if ending in memory["recent"] or ending in memory["passage_ends"]:
                    return None

                # Removing a joint wait preserves all relative motion.
                moving_times = [0]
                for t in range(1, max(map(len, result))):
                    if any(t < len(path) and path[t] != path[t - 1] for path in result):
                        moving_times.append(t)
                if len(moving_times) == 1:
                    return None
                compact = [
                    tuple(path[min(t, len(path) - 1)] for t in moving_times)
                    for path in result
                ]
                remembered_blocks[leader] = None
                return compact, len(moving_times) - 1, leader, ending

            jobs = [(leaders[0], False, 13), (leaders[0], True, 9)]
            if len(leaders) > 1:
                jobs.append((leaders[1], False, 8))
            for leader, retry, node_limit in jobs:
                if step.exhausted():
                    break
                result = attempt_passage(leader, retry, node_limit)
                if result is not None:
                    return result
            return None

        def rescue(candidate):
            tries = memory["rescue_tries"]
            former_leader = memory["rescue_leader"]
            leaders = sorted(
                (i for i in active if distances[i] < view.INF),
                key=lambda i: (i != former_leader, tries[i], i != stalled, -areas[i]),
            )
            if not leaders:
                return None

            owners = {
                cell: i
                for i, here in enumerate(poses)
                for cell in view.cells(i, here)
            }
            reach = [
                agent["length"] + agent["width"] + 1
                for agent in view.agents
            ]
            crowd_cache = {}

            def crowd(i, pose):
                key = (i, pose)
                if key not in crowd_cache:
                    crowd_cache[key] = len({
                        owners[cell]
                        for cell in view.cells(i, pose)
                        if cell in owners and owners[cell] != i
                    })
                return crowd_cache[key]

            def downhill(i, limit, variant):
                path = [poses[i]]
                distance = distances[i]
                for _ in range(limit):
                    if distance == 0:
                        break
                    moves = [
                        p for p in view.neighbours(i, path[-1])
                        if view.dist(i, p) < distance
                    ]
                    if not moves:
                        break
                    following = min(
                        moves,
                        key=lambda p: (
                            crowd(i, p),
                            trails[i].count(p),
                            (p[2] + variant) % 4,
                            p,
                        ),
                    )
                    path.append(following)
                    distance = view.dist(i, following)
                return tuple(path)

            def park_ok(table, i, pose, first, horizon):
                for t in range(first, horizon):
                    if not table.step_ok(i, pose, pose, t):
                        return False
                return True

            def trace_ok(table, i, path, delay):
                for t in range(len(path) - 1):
                    if not table.step_ok(i, path[t], path[t + 1], delay + t):
                        return False
                return True

            def clearance(table, i, deadline, horizon):
                here = poses[i]
                limit = 104 if n <= 12 else 72
                max_moves = 7 if n <= 12 else 5
                queue = [(here,)]
                seen = {here}
                chosen = None
                chosen_delay = 0
                best_score = None

                for path in queue:
                    moves = len(path) - 1
                    end = path[-1]
                    if moves:
                        end_dist = view.dist(i, end)
                        if end_dist < view.INF:
                            gain = max(-8, min(8, distances[i] - end_dist))
                            if distances[i] >= view.INF:
                                gain = 0
                            score = (
                                4 * gain - 3 * moves - 9 * crowd(i, end)
                                - min(4, trails[i].count(end)),
                                -moves,
                            )
                            if best_score is None or score > best_score:
                                latest = min(deadline, horizon - moves)
                                if latest >= 0:
                                    delays = dict.fromkeys(
                                        (latest, max(0, latest - 2), 0, max(0, latest - 5))
                                    )
                                    for delay in delays:
                                        if (
                                            park_ok(table, i, end, delay + moves, horizon)
                                            and trace_ok(table, i, path, delay)
                                        ):
                                            best_score = score
                                            chosen = path
                                            chosen_delay = delay
                                            break
                    if moves < max_moves and len(queue) < limit:
                        for following in view.neighbours(i, end):
                            if following not in seen:
                                seen.add(following)
                                queue.append(path + (following,))
                                if len(queue) == limit:
                                    break

                if chosen is None:
                    return None

                scheduled = (here,) * chosen_delay + chosen
                if states[i]["at_goal"] and view.agents[i]["motion"] in (
                    "forward_backward_rotate", "translate4"
                ):
                    end = chosen[-1]
                    arrived = len(scheduled) - 1
                    reverse = chosen[::-1]
                    latest_return = horizon - len(reverse) + 1
                    for departure in range(latest_return, max(arrived - 1, latest_return - 4), -1):
                        if (
                            trace_ok(table, i, reverse, departure)
                            and park_ok(
                                table, i, here, departure + len(reverse) - 1, horizon
                            )
                        ):
                            return scheduled + (end,) * (departure - arrived) + reverse[1:]
                return scheduled

            def attempt_passage(leader, delay, span, variant):
                hint = candidate[leader]
                route = tuple(hint[:span - delay + 1]) if hint and variant % 2 == 0 else ()
                if not route or distances[leader] - view.dist(leader, route[-1]) < 2:
                    route = downhill(leader, span - delay, variant)

                lead_gain = distances[leader] - view.dist(leader, route[-1])
                if lead_gain < min(2, distances[leader]):
                    return None

                route = (poses[leader],) * delay + route
                horizon = max(4, len(route) - 1)
                table = empty_table(1)
                if not trace_ok(table, leader, route, 0):
                    return None
                if not park_ok(table, leader, route[-1], len(route) - 1, horizon):
                    return None

                result = [None] * n
                waiting = {i: horizon for i in range(n)}

                def reserve(i, path):
                    result[i] = path
                    del waiting[i]
                    table.add_path(i, path)

                    left = min(p[0] for p in path) - reach[i]
                    right = max(p[0] for p in path) + reach[i]
                    top = min(p[1] for p in path) - reach[i]
                    bottom = max(p[1] for p in path) + reach[i]
                    for j, deadline in waiting.items():
                        x, y, _ = poses[j]
                        margin = reach[j]
                        if (
                            x + margin < left or x - margin > right
                            or y + margin < top or y - margin > bottom
                        ):
                            continue
                        for t in range(deadline):
                            if not table.step_ok(j, poses[j], poses[j], t):
                                waiting[j] = t
                                break

                reserve(leader, route)
                displaced = 0
                while waiting:
                    i = min(waiting, key=lambda j: (waiting[j], -areas[j], j))
                    deadline = waiting[i]
                    if deadline == horizon:
                        break
                    if displaced >= (n - 1 if n <= 12 else 10) or step.exhausted():
                        return None
                    path = clearance(table, i, deadline, horizon)
                    if path is None:
                        return None
                    reserve(i, path)
                    displaced += 1

                ending = tuple(
                    result[i][-1] if result[i] is not None else poses[i]
                    for i in range(n)
                )
                if ending in memory["recent"]:
                    return None
                gain = sum(
                    max(-10, min(10, distances[i] - view.dist(i, ending[i])))
                    for i in range(n)
                    if distances[i] < view.INF
                )
                if gain < -max(5, lead_gain):
                    return None

                background = toolbox.new_table()
                for i, path in enumerate(result):
                    if path is None:
                        background.hold(i, poses[i], horizon + 1)
                    else:
                        background.add_path(i, path)

                tested = 0
                for i in active:
                    if result[i] is not None or distances[i] >= view.INF:
                        continue
                    if tested == 16 or step.exhausted():
                        break
                    tested += 1
                    hint = candidate[i]
                    prefixes = [downhill(i, horizon, variant)]
                    if hint and len(hint) > 1:
                        prefixes.insert(0, tuple(hint[:horizon + 1]))
                    chosen = None
                    chosen_dist = distances[i]
                    for path in prefixes:
                        for delay in (0, 2):
                            last = min(len(path) - 1, horizon - delay)
                            for t in range(last):
                                if not background.step_ok(i, path[t], path[t + 1], delay + t):
                                    last = t
                                    break
                            for k in range(last, 0, -1):
                                distance = view.dist(i, path[k])
                                if distance < chosen_dist and park_ok(
                                    background, i, path[k], delay + k, horizon
                                ):
                                    chosen = (poses[i],) * delay + path[:k + 1]
                                    chosen_dist = distance
                    if chosen is not None:
                        background.add_path(i, chosen)
                        result[i] = chosen

                for i in range(n):
                    if result[i] is None:
                        result[i] = (poses[i],)
                return result, horizon, leader

            wide = 22 if n <= 12 else 14
            short = 12 if n <= 12 else 9
            jobs = [(leaders[0], wide)]
            if len(leaders) > 1:
                jobs.append((leaders[1], short))
            if n <= 12 or len(leaders) == 1:
                jobs.append((leaders[0], short))

            delays = (2, 4, 1, 5, 0, 3)
            for leader, span in jobs:
                if step.exhausted():
                    break
                variant = tries[leader]
                tries[leader] += 1
                delay = delays[variant % len(delays)]
                passage = attempt_passage(leader, delay, span, variant)
                if passage is not None:
                    return passage
            return None

        best = [None] * n
        kept_count = sum(path is not None for path in retained)
        if 0 < n - kept_count <= max(3, n // 5) and kept_count:
            best = build(base, 1, cap + cap // 2, retained)

        seed = ((view.width * 1009 + view.height) * 1009 + n) * 1009
        rng = random.Random(seed + now * 17 + serial)
        shuffled = list(base)
        rng.shuffle(shuffled)
        variants = [
            tuple(sorted(base, key=lambda i: (states[i]["at_goal"], -distances[i]))),
            tuple(sorted(base, key=lambda i: (states[i]["at_goal"], areas[i], -distances[i]))),
            tuple(sorted(base, key=lambda i: (states[i]["at_goal"], -areas[i], distances[i]))),
            tuple(shuffled),
        ]
        offset = serial % len(variants)
        variants = variants[offset:] + variants[:offset]
        jobs = [(base, 2 if serial % 3 == 0 else 1)]
        directed = []
        tried = set()
        attempts = 6 if n <= 12 and (serial == 0 or dry >= 8) else 4
        if n > 24:
            attempts = 3

        for attempt_number in range(attempts):
            if all(path is not None for path in best) or step.exhausted():
                break
            if attempt_number <= 1:
                choices = jobs + directed
            elif attempt_number % 2 == 0:
                choices = [(priority, 1) for priority in variants] + directed
            else:
                choices = directed + [(priority, 1) for priority in variants]
            choices.append((base, 1 if jobs[0][1] == 2 else 2))
            job = next((choice for choice in choices if choice not in tried), None)
            if job is None:
                break
            tried.add(job)
            priority, hold = job
            limit = cap if attempt_number < 2 else cap + cap // 2
            candidate = build(priority, hold, limit)
            if grade(candidate) > grade(best):
                best = candidate
            if not all(path is not None for path in best) and not step.exhausted():
                new_jobs = [(variant, 1) for variant in directed_orders(priority, candidate)]
                if attempt_number == 0 and new_jobs:
                    jobs.append(new_jobs[-1])
                directed = new_jobs + directed

        memory["round"] = serial + 1
        memory["last_plan"] = now
        covered = sum(path is not None for path in best)
        memory["next_plan"] = now + (6 if covered * 2 < n else 10 + min(10, n // 4))
        memory["prefix_end"] = None
        memory["routes"] = best
        memory["epoch"] = now
        aligned = best
        targets = next_poses(aligned)
        if covered == n and replay(targets):
            memory["rescue_leader"] = None
            memory["passage_leader"] = None
            return

        if passage_due and not step.exhausted():
            passage = coordinated_passage(best)
            if passage is not None:
                staged, horizon, leader, ending = passage
                if replay(next_poses(staged)):
                    memory["routes"] = staged
                    memory["prefix_end"] = now + horizon
                    memory["passage_after"] = now + horizon
                    memory["passage_leader"] = leader
                    ends = memory["passage_ends"]
                    ends.append(ending)
                    if len(ends) > 24:
                        del ends[0]
                    return
            memory["passage_after"] = now + 10
            memory["passage_leader"] = None

        if rescue_due and not step.exhausted():
            passage = rescue(best)
            if passage is not None:
                staged, horizon, leader = passage
                if replay(next_poses(staged)):
                    memory["routes"] = staged
                    memory["prefix_end"] = now + horizon
                    memory["rescue_after"] = now + horizon
                    memory["rescue_leader"] = leader
                    return
            memory["rescue_after"] = now + (6 if n <= 12 else 10)
            memory["rescue_leader"] = None

        if (
            covered < n and n <= 24 and not step.exhausted()
            and (dry >= 7 or stalled is not None or prefix_finished)
        ):
            staged, horizon = stage(best)
            if staged is not None and replay(next_poses(staged)):
                memory["routes"] = staged
                memory["prefix_end"] = now + horizon
                return

    options_cache = {}
    ranked = {}
    guide = None
    guide_leader = None
    improvised_move = None

    def options_for(i):
        if i not in options_cache:
            options_cache[i] = step.options(i)
        return options_cache[i]

    if active and not step.exhausted():
        leader = active[0]
        if targets[leader] is None:
            moves = [option for option in options_for(leader) if not option["wait"]]
            if moves:
                repeats = trails[leader].count(poses[leader])
                choice = min(
                    moves,
                    key=lambda option: (
                        8 * option["dist"] + 2 * option["blockers"]
                        + (6 if repeats >= 3 else 2)
                        * trails[leader].count(option["pose"])
                    ),
                )
                here = poses[leader]
                improvised_move = choice["pose"]
                prefix = [here, improvised_move]
                if choice["turn"] and step.sweepers(leader, improvised_move):
                    prefix.insert(0, here)
                while len(prefix) < 5:
                    last = prefix[-1]
                    following = min(
                        view.neighbours(leader, last), key=lambda p: view.dist(leader, p)
                    )
                    if view.dist(leader, following) >= view.dist(leader, last):
                        break
                    prefix.append(following)
                guide = toolbox.new_table()
                guide.add_path(leader, prefix)
                guide_leader = leader

        if guide is None:
            count = 0
            for i in order:
                path = aligned[i]
                if not path or all(pose == poses[i] for pose in path[:5]):
                    continue
                if guide is None:
                    guide = toolbox.new_table()
                guide.add_path(i, path[:5])
                count += 1
                if count == 4:
                    break

    def alternatives(i):
        if i in ranked:
            return ranked[i]
        options = options_for(i)
        baseline = step.rank(i, options)
        here = poses[i]
        trail = trails[i]
        at_goal = states[i]["at_goal"]
        repeating = not at_goal and trail.count(here) >= 3
        previous = trail[-2] if len(trail) > 1 else None

        def score(index):
            option = options[index]
            pose = option["pose"]
            value = 7 * (option["dist"] - distances[i]) + 2 * option["blockers"]
            if at_goal:
                if option["wait"]:
                    value -= 4
            else:
                value += (5 if repeating else 1) * trail.count(pose)
                if repeating and (pose == previous or option["wait"]):
                    value += 5
            if pose == targets[i]:
                value -= 24 if improvised_move is None else 8
            if guide is not None and i != guide_leader:
                if not guide.step_ok(i, here, pose, 0):
                    value += 28
                if not guide.step_ok(i, pose, pose, 1):
                    value += 18
                if not guide.step_ok(i, pose, pose, 2):
                    value += 7
            return value

        ranked[i] = [options[j] for j in sorted(baseline, key=score)]
        return ranked[i]

    def settle(pending, depth):
        for k, i in enumerate(pending):
            if step.assigned(i) is None:
                if depth >= 72 or step.exhausted():
                    return False
                return choose(i, pending[k + 1:], depth)
        return True

    def attempt(i, pose, can_clear, pending, depth):
        ok, blockers = step.check(i, pose)
        if ok:
            if blockers and step.exhausted():
                return False
            mark = step.mark()
            step.assign(i, pose)
        elif can_clear and not step.exhausted() and step.sweepers(i, pose):
            mark = step.mark()
            blockers = step.clear(i, pose)
            if blockers is None:
                step.undo(mark)
                return False
        else:
            return False

        blockers = tuple(blockers)
        if len(blockers) > 1:
            blockers = tuple(sorted(blockers, key=lambda j: -areas[j]))
        if settle(blockers + pending, depth + 1):
            return True
        step.undo(mark)
        return False

    def choose(i, pending, depth):
        here = poses[i]
        forced = depth > 0
        wanted = improvised_move if i == guide_leader else targets[i]
        tried = None
        if wanted is not None and (not forced or wanted != here):
            defer = (
                improvised_move is not None and i != guide_leader
                and (
                    not guide.step_ok(i, here, wanted, 0)
                    or (wanted == here and not guide.step_ok(i, wanted, wanted, 1))
                )
            )
            if not defer:
                tried = wanted
                turn = wanted[:2] == here[:2] and wanted != here
                if attempt(i, wanted, turn and not forced, pending, depth):
                    return True
                if (
                    turn and not forced and i == guide_leader
                    and trails[i].count(here) <= 4 and not step.exhausted()
                    and step.sweepers(i, wanted)
                    and attempt(i, here, False, pending, depth)
                ):
                    return True

        for option in alternatives(i):
            if step.exhausted():
                break
            pose = option["pose"]
            if pose == tried or (forced and option["wait"]):
                continue
            can_clear = (
                not forced and option["turn"]
                and (i == guide_leader or option["dist"] < distances[i])
            )
            if attempt(i, pose, can_clear, pending, depth):
                return True
        return False

    pending = tuple(j for i in fixed for j in step.blockers_of(i))
    if not settle(pending, 1):
        return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is None:
            choose(i, (), 0)
