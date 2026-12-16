import random
from heapq import heapify, heappop, heappush


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    first = not memory
    if first:
        memory.update(
            areas=tuple(agent["area"] for agent in view.agents),
            calls=0,
            probes=0,
            review=0,
            tried=set(),
            replay={},
            guides=[],
            visits={},
        )

    areas = memory["areas"]
    visits = memory["visits"]
    replay = memory["replay"]
    memory["calls"] += 1
    calls = memory["calls"]
    depth = step.time
    current = tuple(step.pose(i) for i in range(n))
    constrained = tuple(step.constrained())

    def replay_step():
        following = replay.get(current)
        if following is None:
            return False
        if any(step.assigned(i) != following[i] for i in constrained):
            return False

        pending = [(i, False) for i in reversed(order)]
        for i in reversed(constrained):
            pending.extend((j, True) for j in step.blockers_of(i))

        mark = step.mark()
        while pending:
            i, inherited = pending.pop()
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned != following[i]:
                    step.undo(mark)
                    return False
                continue
            if inherited and step.exhausted():
                step.undo(mark)
                return False

            ok, blockers = step.check(i, following[i])
            if not ok or (blockers and step.exhausted()):
                step.undo(mark)
                return False
            step.assign(i, following[i])
            pending.extend((j, True) for j in blockers)
        return True

    if replay_step():
        return

    def plan_routes(distances, rounds):
        seed = depth + 7919 * memory["probes"]
        for x, y, heading in current:
            seed = (seed * 131 + 31 * x + 7 * y + heading) % 2147483647
        rng = random.Random(seed)
        toolbox = view.toolbox
        empty = toolbox.new_table()

        def adjacent_cells(cells):
            nearby = set()
            for x, y in cells:
                for cell in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if cell not in cells and view.free(*cell):
                        nearby.add(cell)
            return nearby

        solo = []
        bodies = []
        footprints = []
        turn_nearby = []
        goal_cells = []
        start_owner = {}
        goal_owners = {}

        for i, start in enumerate(current):
            distance = distances[i]
            route = None
            if 0 < distance < view.INF:
                route = empty.path(i, start, cap=640)
            if route is None:
                route = [start]
                if 0 < distance < view.INF:
                    pose = start
                    for _ in range(min(distance, 96)):
                        target = next(
                            (p for p in view.neighbours(i, pose)
                             if view.dist(i, p) == distance - 1),
                            None,
                        )
                        if target is None:
                            break
                        route.append(target)
                        pose = target
                        distance -= 1

            coverage = [set(view.cells(i, pose)) for pose in route]
            footprint = set().union(*coverage)
            nearby = set()
            for t, (a, b) in enumerate(zip(route, route[1:])):
                if a[:2] == b[:2] and a[2] != b[2]:
                    nearby.update(adjacent_cells(coverage[t] | coverage[t + 1]))

            goal = coverage[-1] if view.dist(i, route[-1]) == 0 else set()
            for cell in coverage[0]:
                start_owner[cell] = i
            for cell in goal:
                goal_owners.setdefault(cell, []).append(i)

            solo.append(route)
            bodies.append(coverage)
            footprints.append(footprint)
            turn_nearby.append(nearby - footprint)
            goal_cells.append(goal)

        base = sorted(
            range(n), key=lambda i: (distances[i] == 0, -areas[i], -distances[i], i)
        )
        goal_load = [
            sum(1 + (areas[i] > 1) for i in range(n)
                if i != j and not goal.isdisjoint(footprints[i]))
            for j, goal in enumerate(goal_cells)
        ]
        flow = sorted(
            base,
            key=lambda i: (
                distances[i] == 0,
                3 * goal_load[i] - distances[i] - 3 * areas[i],
            ),
        )

        edges = [{} for _ in range(n)]
        for i, coverage in enumerate(bodies):
            for t, cells in enumerate(coverage):
                for cell in cells:
                    for j in goal_owners.get(cell, ()):
                        if j != i:
                            weight = 4 if distances[j] <= t + 4 else 1
                            edges[i][j] = max(edges[i].get(j, 0), weight)
                    if 0 < t <= 3:
                        j = start_owner.get(cell)
                        if j is not None and j != i and 0 < distances[j] < view.INF:
                            edges[j][i] = max(edges[j].get(i, 0), 2)

        incoming = [0] * n
        for edges_from in edges:
            for j, weight in edges_from.items():
                incoming[j] += weight
        flow_rank = [0] * n
        for k, i in enumerate(flow):
            flow_rank[i] = k
        queue = [(incoming[i], flow_rank[i], i) for i in flow]
        heapify(queue)
        dependency_order = []
        while queue:
            weight, _, i = heappop(queue)
            if weight != incoming[i]:
                continue
            dependency_order.append(i)
            incoming[i] = -1
            for j, contribution in edges[i].items():
                if incoming[j] >= 0:
                    incoming[j] -= contribution
                    heappush(queue, (incoming[j], flow_rank[j], j))

        def temporal_conflicts(i, table, reserved_end, hits):
            def record(a, b, t, cells):
                if table.step_ok(i, a, b, t):
                    return
                owners = set()
                for x, y in cells:
                    owners.add(table.occupant(t, x, y))
                    owners.add(table.occupant(t + 1, x, y))
                owners.discard(None)
                owners.discard(i)
                if not owners:
                    for x, y in adjacent_cells(cells):
                        owners.add(table.occupant(t, x, y))
                        owners.add(table.occupant(t + 1, x, y))
                    owners.discard(None)
                    owners.discard(i)
                for j in owners:
                    hits[j] += 2 if t < 5 else 1

            route = solo[i]
            coverage = bodies[i]
            arrival = len(route) - 1
            for t in range(min(arrival, 64)):
                record(route[t], route[t + 1], t, coverage[t] | coverage[t + 1])
            if goal_cells[i]:
                for t in range(arrival, min(arrival + 16, reserved_end)):
                    record(route[-1], route[-1], t, coverage[-1])

        best_paths, best_table, best_score = None, None, (-1, 0, 0)
        previous_paths, previous_table, previous_count = None, None, 0
        focus_count = [0] * n

        for attempt in range(rounds):
            kept = {}
            focus = []
            if attempt == 0:
                priority = base
            elif rounds >= 8 and attempt == 1:
                priority = flow
            elif rounds >= 8 and attempt == 5:
                missing = [i for i in dependency_order if best_paths[i] is None]
                priority = missing + [
                    i for i in dependency_order if best_paths[i] is not None
                ]
                focus = missing[:3]
            elif rounds >= 8 and attempt == 8:
                jitter = [rng.randrange(25) for _ in range(n)]
                priority = sorted(
                    flow,
                    key=lambda i: (
                        distances[i] == 0,
                        2 * goal_load[i] - distances[i] - 2 * areas[i] + jitter[i],
                    ),
                )
            else:
                if previous_count + 2 >= best_score[0]:
                    source, source_table = previous_paths, previous_table
                else:
                    source, source_table = best_paths, best_table

                missing = [i for i in base if source[i] is None and distances[i] < view.INF]
                missing.sort(key=lambda i: (focus_count[i], -areas[i], -distances[i]))
                focus = missing[:min(3, 1 + len(missing) // 3)]
                reserved_end = max((len(path) - 1 for path in source if path), default=0)
                timed_hits = [0] * n
                for i in focus:
                    focus_count[i] += 1
                    temporal_conflicts(i, source_table, reserved_end, timed_hits)

                def removal_score(j):
                    parked = set(view.cells(j, source[j][-1]))
                    direct = sum(not parked.isdisjoint(footprints[i]) for i in focus)
                    near = sum(not parked.isdisjoint(turn_nearby[i]) for i in focus)
                    through_goal = sum(
                        not goal_cells[i].isdisjoint(footprints[j]) for i in focus
                    )
                    return (
                        12 * direct + 5 * near + 6 * through_goal
                        + 3 * min(8, timed_hits[j]) + rng.randrange(8)
                    )

                parked = [j for j in base if source[j] is not None]
                parked.sort(key=removal_score, reverse=True)
                remove_count = 4 + len(focus) + (attempt % 3) * max(2, n // 12)
                kept = {j: source[j] for j in parked[remove_count:]}
                focus_set = set(focus)
                priority = focus + [i for i in flow if i not in kept and i not in focus_set]

            table = toolbox.new_table()
            for i, pose in enumerate(current):
                table.hold(i, pose, 1)
            paths = [None] * n
            for i, path in kept.items():
                table.add_path(i, path)
                paths[i] = path

            focus_set = set(focus)
            for i in priority:
                if distances[i] >= view.INF:
                    continue
                cap = 6800 if i in focus_set else (3000 if attempt == 0 else 4200)
                path = table.path(i, current[i], cap=cap)
                if path is not None:
                    table.add_path(i, path)
                    paths[i] = path

            reached = [i for i in range(n) if paths[i] is not None]
            count = len(reached)
            if count == n:
                return paths, count
            score = (
                count,
                sum(areas[i] for i in reached),
                -sum(len(paths[i]) - 1 for i in reached),
            )
            if score > best_score:
                best_paths, best_table, best_score = paths, table, score
            previous_paths, previous_table, previous_count = paths, table, count

        return best_paths, best_score[0]

    probe = first
    if (
        not first and not constrained and memory["probes"] < 6
        and calls >= memory["review"] and not step.exhausted()
    ):
        age = calls - memory["probe_call"]
        probe = depth >= memory["probe_depth"] + 8 or (
            age >= 512 and depth >= max(2, memory["probe_depth"] - 8)
        )

    if probe:
        distances = tuple(view.dist(i, pose) for i, pose in enumerate(current))
        remaining = sum(distances)
        if first or (
            current not in memory["tried"]
            and max(distances) < view.INF
            and (
                remaining <= memory["probe_dist"] - max(4, n // 7)
                or (
                    calls - memory["probe_call"] >= 512
                    and remaining <= memory["probe_dist"] + max(6, n // 4)
                )
            )
        ):
            paths, count = plan_routes(distances, 10 if first else 4)
            memory["tried"].add(current)
            memory.update(
                probes=memory["probes"] + 1,
                probe_call=calls,
                probe_depth=depth,
                probe_dist=remaining,
                review=calls + 8,
            )
            if count:
                horizon = max(len(path) - 1 for path in paths if path is not None)
                guides = memory["guides"]
                guides.append((depth, horizon, paths, count))
                del guides[:-3]
                if count == n:
                    before = current
                    for t in range(1, horizon + 1):
                        after = tuple(path[min(t, len(path) - 1)] for path in paths)
                        if before != after:
                            replay[before] = after
                        before = after
                    if replay_step():
                        return
        else:
            memory["review"] = calls + 32

    guides = []
    for start_depth, horizon, paths, count in reversed(memory["guides"]):
        offset = depth - start_depth
        if not 0 <= offset <= horizon + 2:
            continue
        aligned = sum(
            path is not None and path[min(offset, len(path) - 1)] == current[i]
            for i, path in enumerate(paths)
        )
        if aligned * 3 >= count:
            use_waits = count * 5 >= n * 4 and aligned * 5 >= count * 4
            guides.append((offset, paths, use_waits))

    if len(visits) > max(8192, 128 * n):
        visits.clear()
    options_cache = {}
    push_checks = 0
    push_limit = 28 + 3 * n

    def options_for(i):
        if i not in options_cache:
            options_cache[i] = step.options(i)
        return options_cache[i]

    def guided_pose(i, inherited):
        here = current[i]
        for offset, paths, use_waits in guides:
            path = paths[i]
            if path is None:
                continue
            for shift in (0, -1, 1, -2, -3):
                t = offset + shift
                if 0 <= t < len(path) - 1 and path[t] == here:
                    target = path[t + 1]
                    if target != here or (shift == 0 and use_waits and not inherited):
                        return target
        return None

    def candidates(i, inherited):
        here = current[i]
        preferred = guided_pose(i, inherited)
        if preferred is not None:
            yield preferred, preferred[:2] == here[:2] and preferred[2] != here[2]

        options = options_for(i)
        distance = step.state(i)["dist"]
        seen = visits.get((i, here), 0)
        if not inherited and distance > 0:
            visits[i, here] = min(64, seen + 1)
        stalled = not inherited and 0 < distance < view.INF and seen >= 10

        def move_cost(k):
            option = options[k]
            target = option["pose"]
            cost = 8 * (option["dist"] - distance)
            for j in option["blocker_ids"]:
                if step.assigned(j) is None:
                    cost += 1 + (areas[j] > 1) + inherited
            target_seen = visits.get((i, target), 0)
            if option["wait"]:
                if distance > 0:
                    cost += 5 if seen % 5 < 2 else 11
            else:
                cost += min(5, target_seen // 2) + (distance == 0)
            if stalled:
                cost += min(10, target_seen // 2)
            return cost

        ranked = (
            k for k in step.rank(i, options)
            if options[k]["pose"] != preferred
            and not (inherited and options[k]["wait"])
            and (distance >= view.INF or options[k]["dist"] < view.INF)
        )
        for k in sorted(ranked, key=move_cost):
            option = options[k]
            clearable = option["turn"] and (
                option["dist"] < distance or (stalled and option["dist"] == distance)
            )
            yield option["pose"], clearable

    def can_push(ceiling):
        return push_checks < ceiling and not step.exhausted()

    def add_blockers(pending, blockers):
        if len(blockers) > 1:
            blockers = sorted(
                blockers, key=lambda i: (len(options_for(i)), -areas[i], i), reverse=True
            )
        return pending + tuple(blockers)

    def resolve(pending, ceiling, level):
        while pending and step.assigned(pending[-1]) is not None:
            pending = pending[:-1]
        if not pending:
            return True
        return (
            level < 72 and can_push(ceiling)
            and push(pending[-1], pending[:-1], True, ceiling, level)
        )

    def push(i, pending, inherited, ceiling, level):
        nonlocal push_checks
        for pose, clearable in candidates(i, inherited):
            if inherited:
                if not can_push(ceiling):
                    return False
                push_checks += 1

            ok, blockers = step.check(i, pose)
            if ok:
                if not blockers and not pending:
                    step.assign(i, pose)
                    return True
                if not can_push(ceiling):
                    continue
                limit = ceiling
                if not inherited:
                    limit = min(ceiling, push_checks + max(48, 2 * n + 12) + 5 * len(blockers))
                mark = step.mark()
                step.assign(i, pose)
                if resolve(add_blockers(pending, blockers), limit, level + 1):
                    return True
                step.undo(mark)
            elif not inherited and clearable and can_push(ceiling):
                sweepers = step.sweepers(i, pose)
                if not sweepers:
                    continue
                wait_ok, wait_blockers = step.check(i, current[i])
                if not wait_ok or wait_blockers:
                    continue
                mark = step.mark()
                displaced = step.clear(i, pose)
                limit = min(ceiling, push_checks + max(48, 2 * n + 12) + 5 * len(sweepers))
                if displaced is not None and resolve(add_blockers((), displaced), limit, 1):
                    return True
                step.undo(mark)
        return False

    if constrained:
        forced = tuple(dict.fromkeys(j for i in constrained for j in step.blockers_of(i)))
        if forced:
            mark = step.mark()
            if not resolve(add_blockers((), forced), push_limit, 1):
                step.undo(mark)
                return

    for i in order:
        if step.assigned(i) is None and not push(i, (), False, push_limit, 0):
            return
