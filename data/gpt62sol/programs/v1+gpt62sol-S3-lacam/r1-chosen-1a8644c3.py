from collections import deque


memory = {}


def generate(order, step, view) -> None:
    if not order:
        return

    n = view.n_agents
    agents = range(n)
    current = tuple(step.pose(i) for i in agents)
    fixed = tuple(sorted(step.constrained()))
    radius = 10
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))

    if not memory:
        footprints = []
        owners = {}
        for i in agents:
            x, y, heading = view.agents[i]["goal"]
            goals = {}
            for h in range(4) if heading is None else (heading,):
                pose = (x, y, h)
                if view.fits(i, pose) and view.dist(i, pose) == 0:
                    goals[pose] = frozenset(view.cells(i, pose))
            footprints.append(goals)
            for cell in frozenset().union(*goals.values()):
                owners.setdefault(cell, []).append(i)

        contacts = [set() for i in agents]
        for ids in owners.values():
            for i in ids:
                contacts[i].update(j for j in ids if j != i)

        domains = [tuple(goals) for goals in footprints]
        pending = deque(agents)
        while pending and all(domains):
            j = pending.popleft()
            for i in sorted(contacts[j]):
                kept = tuple(
                    pose for pose in domains[i]
                    if any(
                        footprints[i][pose].isdisjoint(footprints[j][other])
                        for other in domains[j]
                    )
                )
                if kept != domains[i]:
                    domains[i] = kept
                    pending.append(i)

        memory.update(
            footprints=footprints,
            domains=tuple(domains) if all(domains) else None,
            areas=tuple(view.agents[i]["area"] for i in agents),
            padding=tuple(
                view.agents[i]["length"] + view.agents[i]["width"] + 1
                for i in agents
            ),
            motions=tuple(view.agents[i]["motion"] for i in agents),
            trees={},
            guides={},
            prefixes={},
            warm={},
            seen=set(),
            calls=0,
            budget=max(n + 100, min(1350, 660 + 6 * n)),
            priority_budget=min(510, 245 + 7 * n),
        )

    areas = memory["areas"]
    domains = memory["domains"]
    footprints = memory["footprints"]
    guides = memory["guides"]
    prefixes = memory["prefixes"]
    warm = memory["warm"]

    def goal_tree(i, goal):
        key = i, goal
        trees = memory["trees"]
        if key in trees:
            return trees[key]

        motion = memory["motions"][i]
        tree = {goal: (0, None)}
        queue = deque([goal])
        while queue:
            pose = queue.popleft()
            depth = tree[pose][0]
            if depth == radius:
                continue
            x, y, h = pose
            if motion == "forward_rotate":
                dx, dy = directions[h]
                predecessors = (
                    (x - dx, y - dy, h),
                    (x, y, (h + 1) % 4),
                    (x, y, (h - 1) % 4),
                )
            elif motion == "translate4":
                predecessors = tuple((x - dx, y - dy, h) for dx, dy in directions)
            else:
                predecessors = ()
            for other in predecessors:
                if (
                    other not in tree and view.fits(i, other)
                    and pose in view.neighbours(i, other)
                ):
                    tree[other] = depth + 1, pose
                    queue.append(other)
        trees[key] = tree
        return tree

    def follow(target):
        if target is None or any(step.assigned(i) != target[i] for i in fixed):
            return False

        def commit(i, depth):
            chosen = step.assigned(i)
            if chosen is not None:
                return chosen == target[i]
            if depth >= 72:
                return False
            pose = target[i]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                return False
            step.assign(i, pose)
            for j in blockers:
                if not commit(j, depth + 1):
                    return False
            return True

        mark = step.mark()
        for i in fixed:
            for j in step.blockers_of(i):
                if not commit(j, 0):
                    step.undo(mark)
                    return False
        for i in order:
            if not commit(i, 0):
                step.undo(mark)
                return False
        return True

    target = guides.get(current, prefixes.get(current))
    if follow(target):
        return

    def plan(first, seed):
        distances = tuple(view.dist(i, current[i]) for i in agents)
        if any(distance >= view.INF for distance in distances):
            return

        if first:
            limit = max(n + 72, min(520, 180 + 4 * n))
            priority_limit = 145 + min(n, 65)
        else:
            limit = max(n + 35, min(280, 75 + 2 * n))
            priority_limit = 55 + min(n, 40)
        allowance = min(memory["budget"], limit)
        priority_left = min(memory["priority_budget"], priority_limit)

        toolbox = view.toolbox
        padding = memory["padding"]
        routes = []
        known = {}
        libraries = [[] for i in agents]
        single_tables = {}
        pair_cache = {}
        probe_cache = {}

        def query(i, table, cap, priority=False):
            nonlocal allowance, priority_left
            if priority:
                if priority_left <= 0:
                    return None
                priority_left -= 1
                memory["priority_budget"] -= 1
            else:
                if allowance <= 0:
                    return None
                allowance -= 1
                memory["budget"] -= 1
            path = table.path(i, current[i], cap)
            return tuple(path) if path else None

        def at(path, tick):
            return path[min(tick, len(path) - 1)]

        def intern(i, path):
            end = len(path) - 1
            while end and path[end - 1] == path[end]:
                end -= 1
            path = path[:end + 1]
            key = i, path
            if key in known:
                return known[key]

            margin = padding[i]
            box = (
                min(pose[0] for pose in path) - margin,
                max(pose[0] for pose in path) + margin,
                min(pose[1] for pose in path) - margin,
                max(pose[1] for pose in path) + margin,
            )
            terminal = footprints[i].get(path[-1])
            arrival = end
            if terminal is None:
                terminal = frozenset(view.cells(i, path[-1]))
            else:
                while arrival and view.dist(i, path[arrival - 1]) == 0:
                    arrival -= 1

            index = len(routes)
            known[key] = index
            routes.append((i, path, box, terminal, arrival))
            library = libraries[i]
            library.append(index)
            if len(library) > 8:
                del library[1]
            return index

        def collision(a, b):
            key = (a, b) if a < b else (b, a)
            if key in pair_cache:
                return pair_cache[key]

            i, path, bounds, finish, _ = routes[a]
            j, other, limits, other_finish, _ = routes[b]
            result = None
            if (
                bounds[0] <= limits[1] and limits[0] <= bounds[1]
                and bounds[2] <= limits[3] and limits[2] <= bounds[3]
            ):
                table = single_tables.get(b)
                if table is None:
                    table = toolbox.new_table()
                    table.add_path(j, other)
                    single_tables[b] = table
                for tick in range(max(len(path), len(other))):
                    if not table.step_ok(i, at(path, tick), at(path, tick + 1), tick):
                        result = tick, not finish.isdisjoint(other_finish)
                        break
            pair_cache[key] = result
            return result

        def endings(i, index, forbidden):
            path = routes[index][1]
            last = len(path) - 1
            for goal in domains[i]:
                if goal == path[-1] or not footprints[i][goal].isdisjoint(forbidden):
                    continue
                tree = goal_tree(i, goal)
                cuts = (
                    (cut + tree[path[cut]][0], -cut)
                    for cut in range(max(0, last - 14), last + 1)
                    if path[cut] in tree
                )
                finish, negative_cut = min(cuts, default=(last + 15, 0))
                if finish > last + radius:
                    continue
                cut = -negative_cut
                suffix = list(path[:cut + 1])
                while suffix[-1] != goal:
                    suffix.append(tree[suffix[-1]][1])
                yield intern(i, tuple(suffix))

        def shifted(i, index, tick, delay):
            path = routes[index][1]
            if len(path) < 2 or len(path) > distances[i] + 48:
                return index
            cut = min(tick, len(path) - 2)
            return intern(i, path[:cut + 1] + (path[cut],) * delay + path[cut + 1:])

        def probe(i, reserved, cap, priority=False):
            key = i, tuple(sorted(reserved)), cap
            if key in probe_cache:
                return probe_cache[key]
            available = priority_left if priority else allowance
            if available <= 0:
                return None

            table = toolbox.new_table()
            present = {i}
            for index in key[1]:
                j, path, _, _, _ = routes[index]
                table.add_path(j, path)
                present.add(j)
            for j in agents:
                if j not in present:
                    table.hold(j, current[j], 1)
            path = query(i, table, cap, priority)
            index = intern(i, path) if path is not None else None
            probe_cache[key] = index
            return index

        selected = []
        empty = toolbox.new_table()
        for i in agents:
            path = seed[i] if seed is not None else None
            if path is None or path[0] != current[i]:
                path = (current[i],) if distances[i] == 0 else query(i, empty, 4200)
                if path is None:
                    path = query(i, empty, 9500, True)
            if path is None:
                return
            index = intern(i, path)
            if path[-1] not in domains[i]:
                index = min(endings(i, index, ()), key=lambda k: routes[k][4], default=index)
            selected.append(index)
        original = tuple(selected)

        edges = {}
        links = [set() for i in agents]
        for i in agents:
            for j in range(i):
                hit = collision(selected[j], selected[i])
                if hit is not None:
                    edges[j, i] = hit
                    links[i].add(j)
                    links[j].add(i)
        initial_edges = tuple(edges.items())

        def chain(indices, ticks):
            paths = [routes[index][1] for index in indices]
            positions = [current]
            seen = {current: 0}
            for tick in range(1, ticks + 1):
                position = tuple(at(path, tick) for path in paths)
                spot = seen.get(position)
                if spot is None:
                    seen[position] = len(positions)
                    positions.append(position)
                elif spot + 1 < len(positions):
                    for removed in positions[spot + 1:]:
                        del seen[removed]
                    del positions[spot + 1:]
            return list(zip(positions, positions[1:]))

        def publish():
            late = sorted(
                agents, key=lambda i: (distances[i] - routes[selected[i]][4], i)
            )
            for i in late[:3]:
                old = selected[i]
                if allowance <= 0 or routes[old][4] - distances[i] < 2:
                    break
                reserved = tuple(selected[j] for j in agents if j != i)
                candidate = probe(i, reserved, 4600)
                if candidate is not None and routes[candidate][4] < routes[old][4]:
                    selected[i] = candidate

            ticks = max(len(routes[index][1]) for index in selected) - 1
            transitions = chain(selected, ticks)
            for before, after in transitions:
                guides[before] = after
            guides.pop(transitions[-1][1] if transitions else current, None)

        if not edges:
            publish()
            return

        best_prefix = None
        best_prefix_score = None

        def remember(indices, ticks):
            nonlocal best_prefix, best_prefix_score
            ticks = min(ticks, 15, max(len(routes[k][1]) for k in indices) - 1)
            if ticks <= 0:
                return
            poses = tuple(at(routes[k][1], ticks) for k in indices)
            if poses == current:
                return
            gain = sum(distances[i] - view.dist(i, poses[i]) for i in agents)
            if gain <= 0 and ticks < 4:
                return
            score = gain > 0, gain + min(7, ticks), gain, ticks
            if best_prefix_score is None or score > best_prefix_score:
                best_prefix = tuple(indices), ticks
                best_prefix_score = score

        weights = {}
        focus_time = {}
        focus_count = {}
        tabu = {}
        best_selection = original
        best_conflicts = len(edges)
        stalled = 0

        def penalty(hit, weight):
            if hit is None:
                return 0
            tick, terminal = hit
            return weight * (5 + 5 * terminal + 3 * (tick < 3))

        def evaluate(patch, iteration):
            changes = {}
            weighted = 0
            edge_delta = 0
            earliest = 16
            cost = 0
            blocked = False
            for i, index in patch.items():
                cost += routes[index][4] - routes[selected[i]][4]
                blocked = blocked or tabu.get((i, index), -1) > iteration
                for j in agents:
                    if j == i or (j < i and j in patch):
                        continue
                    key = (i, j) if i < j else (j, i)
                    before = edges.get(key)
                    after = collision(index, patch.get(j, selected[j]))
                    if after is not None:
                        earliest = min(earliest, after[0])
                    if before == after:
                        continue
                    weight = weights.get(key, 1)
                    weighted += penalty(after, weight) - penalty(before, weight)
                    edge_delta += (after is not None) - (before is not None)
                    changes[key] = after

            remaining = len(edges) + edge_delta
            if blocked and remaining and remaining >= best_conflicts:
                return None
            score = remaining != 0, weighted, edge_delta, -earliest, cost, len(patch)
            return score, changes, patch

        def pack(i, other, anchor, mode):
            reserved = [anchor]
            if mode == 2:
                return reserved
            candidates = sorted(
                (j for j in agents if j != i and j != other),
                key=lambda j: (j not in links[i], -areas[j], len(links[j]), j),
            )
            for j in candidates:
                index = selected[j]
                if all(collision(index, existing) is None for existing in reserved):
                    reserved.append(index)
                    if mode == 1 and len(reserved) >= 7:
                        break
            return reserved

        max_iterations = min(140, 75 + n) if first else min(72, 38 + n)
        for iteration in range(max_iterations):
            first_hit = min(tick for tick, _ in edges.values())
            remember(selected, first_hit)
            if allowance <= 0:
                break

            focus = max(
                edges,
                key=lambda key: (
                    iteration - focus_time.get(key, -5) >= 3,
                    min(5, weights.get(key, 1)) * 2
                    + 4 * edges[key][1] + 5 * (edges[key][0] < 3),
                    -focus_time.get(key, -5),
                    -edges[key][0],
                    -key[0],
                    -key[1],
                ),
            )
            tick, terminal = edges[focus]
            focus_time[focus] = iteration
            visit = focus_count.get(focus, 0)
            focus_count[focus] = visit + 1
            mode = visit % 3
            best = None
            offered = set()

            def offer(patch):
                nonlocal best
                patch = {i: index for i, index in patch.items() if index != selected[i]}
                if not patch:
                    return
                key = tuple(sorted(patch.items()))
                if key in offered:
                    return
                offered.add(key)
                candidate = evaluate(patch, iteration)
                if candidate is not None and (best is None or candidate[0] < best[0]):
                    best = candidate

            a, b = focus
            for i, j in ((a, b), (b, a)):
                old = selected[i]
                anchor = selected[j]
                for index in reversed(libraries[i]):
                    offer({i: index})

                reserved = pack(i, j, anchor, mode)
                index = probe(i, reserved, 6400 if mode == 2 else 4200)
                if index is not None:
                    offer({i: index})

                partner_variant = None
                if terminal:
                    for index in endings(i, old, routes[anchor][3]):
                        offer({i: index})
                    if visit >= 2 and visit % 3 == 2:
                        partner_variant = next(endings(j, anchor, routes[old][3]), None)
                elif tick < len(routes[old][1]) + 2:
                    cut = max(0, tick - visit % 3)
                    offer({i: shifted(i, old, cut, 1 + visit % 3)})
                    if visit >= 2 and visit % 3 == 2:
                        partner_variant = shifted(j, anchor, max(0, tick - 1), 3)

                if partner_variant is not None and partner_variant != anchor:
                    reserved = pack(i, j, partner_variant, 1)
                    index = probe(i, reserved, 5400)
                    if index is not None:
                        offer({i: index, j: partner_variant})

            accepted = best is not None and (
                not best[0][0] or best[0][1] <= 0
                or (stalled >= 2 and best[0][1] <= 15)
            )
            if not accepted:
                weights[focus] = min(12, weights.get(focus, 1) + 1)
                stalled += 1
                continue

            score, changes, patch = best
            for i, index in patch.items():
                tabu[i, selected[i]] = iteration + 6
                selected[i] = index
            for (i, j), hit in changes.items():
                if hit is None:
                    del edges[i, j]
                    links[i].discard(j)
                    links[j].discard(i)
                else:
                    edges[i, j] = hit
                    links[i].add(j)
                    links[j].add(i)

            if not edges:
                publish()
                return
            if len(edges) < best_conflicts:
                best_conflicts = len(edges)
                best_selection = tuple(selected)
                stalled = 0
            else:
                if focus in edges:
                    weights[focus] = min(12, weights.get(focus, 1) + 1)
                stalled = stalled + 1 if score[1] >= 0 else 0

        remember(selected, min(tick for tick, _ in edges.values()))

        def prioritize():
            park_bias = [0] * n
            degree = [0] * n
            for (i, j), (tick, terminal) in initial_edges:
                degree[i] += 1
                degree[j] += 1
                end_i = len(routes[original[i]][1]) - 1
                end_j = len(routes[original[j]][1]) - 1
                if end_i <= tick < end_j:
                    park_bias[j] += 2
                    park_bias[i] -= 1
                elif end_j <= tick < end_i:
                    park_bias[i] += 2
                    park_bias[j] -= 1

            seeds = deque()
            repairs = deque()
            tried = set()

            def enqueue(queue, permutation):
                if permutation not in tried:
                    tried.add(permutation)
                    queue.append(permutation)

            enqueue(seeds, tuple(sorted(
                agents, key=lambda i: (-park_bias[i], -areas[i], -distances[i], i)
            )))
            enqueue(seeds, tuple(sorted(
                agents, key=lambda i: (-areas[i], -degree[i], -distances[i], i)
            )))
            enqueue(seeds, tuple(sorted(
                agents, key=lambda i: (-distances[i], -areas[i], i)
            )))
            enqueue(seeds, tuple(order))

            start_tables = {}
            first_moves = {}
            chosen_prefixes = {}
            deepest = ()
            attempts = 12 if first else 6

            def compatible(i, index, reserved):
                path = routes[index][1]
                if path[-1] not in domains[i]:
                    return False
                if len(path) > 1 and path[0][2] != path[1][2]:
                    key = i, path[1]
                    if key not in first_moves:
                        table = start_tables.get(i)
                        if table is None:
                            table = toolbox.new_table()
                            for j in agents:
                                if j != i:
                                    table.hold(j, current[j], 1)
                            start_tables[i] = table
                        first_moves[key] = table.step_ok(i, path[0], path[1], 0)
                    if not first_moves[key]:
                        return False
                return all(collision(index, other) is None for other in reserved)

            for attempt in range(attempts):
                if not seeds and not repairs:
                    break
                if repairs and (not seeds or attempt % 3 != 0):
                    permutation = repairs.popleft()
                else:
                    permutation = seeds.popleft()

                reserved = []
                for place, i in enumerate(permutation):
                    key = tuple(reserved), i
                    index = chosen_prefixes.get(key)
                    if index is None:
                        candidates = dict.fromkeys(
                            (original[i], best_selection[i]) + tuple(libraries[i])
                        )
                        ranked = sorted(
                            candidates, key=lambda k: (routes[k][4], len(routes[k][1]), k)
                        )
                        index = next(
                            (k for k in ranked if compatible(i, k, reserved)), None
                        )

                    if index is None and priority_left > 0:
                        candidate = probe(i, reserved, 6500, True)
                        if candidate is not None:
                            if compatible(i, candidate, reserved):
                                index = candidate
                            else:
                                parked = frozenset().union(
                                    *(routes[k][3] for k in reserved)
                                )
                                index = min(
                                    (k for k in endings(i, candidate, parked)
                                     if compatible(i, k, reserved)),
                                    key=lambda k: routes[k][4],
                                    default=None,
                                )

                    if index is not None:
                        chosen_prefixes[key] = index
                        reserved.append(index)
                        continue

                    if len(reserved) > len(deepest):
                        deepest = tuple(reserved)

                    suspects = []
                    for earlier, other in enumerate(reserved):
                        hit = collision(original[i], other)
                        if hit is None and best_selection[i] != original[i]:
                            hit = collision(best_selection[i], other)
                        if hit is not None:
                            tick, terminal = hit
                            parked = tick >= len(routes[other][1]) - 1
                            suspects.append(
                                (not terminal, not parked, tick >= 3, tick, earlier)
                            )
                    suspects.sort()
                    positions = [item[-1] for item in suspects[:2]]
                    if place:
                        positions.append(0)
                    for before in positions:
                        revised = (
                            permutation[:before] + (i,) + permutation[before:place]
                            + permutation[place + 1:]
                        )
                        enqueue(repairs, revised)
                    break
                else:
                    solution = list(original)
                    for i, index in zip(permutation, reserved):
                        solution[i] = index
                    return solution

                if priority_left <= 0:
                    break

            if len(deepest) >= max(2, n // 2):
                partial = list(best_selection)
                for index in deepest:
                    partial[routes[index][0]] = index
                first_hit = 15
                for i in agents:
                    if first_hit == 0:
                        break
                    for j in range(i):
                        hit = collision(partial[i], partial[j])
                        if hit is not None:
                            first_hit = min(first_hit, hit[0])
                            if first_hit == 0:
                                break
                remember(partial, first_hit)
            return None

        if priority_left > 0:
            solution = prioritize()
            if solution is not None:
                selected[:] = solution
                publish()
                return

        if best_prefix is None:
            remaining = list(best_selection)
            conflicts = {}
            for i in agents:
                for j in range(i):
                    hit = collision(remaining[j], remaining[i])
                    if hit is not None and hit[0] < 10:
                        conflicts[j, i] = hit[0]

            for _ in range(min(n, 10)):
                if not conflicts:
                    remember(remaining, 10)
                    break
                pair = min(conflicts, key=lambda key: (conflicts[key], key))
                remember(remaining, conflicts[pair])
                movable = [i for i in pair if len(routes[remaining[i]][1]) > 1]
                if not movable:
                    break
                i = min(
                    movable,
                    key=lambda j: (
                        distances[j] - view.dist(j, at(routes[remaining[j]][1], 8)),
                        areas[j], j,
                    ),
                )
                remaining[i] = intern(i, (current[i],))
                for j in agents:
                    if j == i:
                        continue
                    key = (i, j) if i < j else (j, i)
                    hit = collision(remaining[i], remaining[j])
                    if hit is not None and hit[0] < 10:
                        conflicts[key] = hit[0]
                    else:
                        conflicts.pop(key, None)
            if not conflicts:
                remember(remaining, 10)

        if best_prefix is None:
            return
        indices, ticks = best_prefix
        transitions = chain(indices, ticks)
        if not transitions:
            return

        # A prefix may join an existing guide. Avoid joining another prefix
        # unless it is known to continue forward from this configuration.
        additions = []
        for before, after in transitions:
            if before in guides or before in prefixes:
                break
            if after in prefixes and after not in guides:
                break
            additions.append((before, after))
            if after in guides:
                break
        if not additions:
            return
        prefixes.update(additions)
        endpoint = additions[-1][1]
        if len(additions) == len(transitions) and endpoint not in guides:
            warm[endpoint] = tuple(
                path[min(ticks, len(path) - 1):] if path[-1] in footprints[i] else None
                for i, path, _, _, _ in (routes[index] for index in indices)
            )

    seen = memory["seen"]
    if (
        target is None and not fixed and domains is not None
        and memory["budget"] >= 22 and current not in seen
        and not step.exhausted()
    ):
        memory["calls"] += 1
        if not seen or current in warm or (len(seen) < 5 and memory["calls"] % 12 == 0):
            first = not seen
            seen.add(current)
            plan(first, warm.pop(current, None))
            target = guides.get(current, prefixes.get(current))
            if follow(target):
                return

    option_cache = {}

    def blocker_order(i):
        return -areas[i], i

    def resolve(pending, depth):
        for offset, i in enumerate(pending):
            if step.assigned(i) is None:
                if depth >= 72 or step.exhausted():
                    return False
                return push(i, pending[offset + 1:], True, depth)
        return True

    def push(i, rest, pushed, depth):
        options = option_cache.get(i)
        if options is None:
            options = step.options(i)
            option_cache[i] = options
        ranked = step.rank(i, options)
        desired = target[i] if target is not None else None
        allowed = None if domains is None else domains[i]
        restricted = allowed is not None and len(allowed) < len(footprints[i])
        local = ()
        if restricted and step.state(i)["dist"] <= radius + 1:
            local = tuple(goal_tree(i, goal) for goal in allowed)

        def distance(pose, nominal):
            if local:
                return min(
                    (tree[pose][0] for tree in local if pose in tree),
                    default=max(radius + 1, nominal),
                )
            if restricted and nominal == 0 and pose not in allowed:
                return 4
            return nominal

        if desired is not None or restricted:
            ranked = sorted(
                ranked,
                key=lambda k: (
                    options[k]["pose"] != desired,
                    distance(options[k]["pose"], options[k]["dist"]),
                ),
            )

        for k in ranked:
            if pushed and step.exhausted():
                return False
            option = options[k]
            if pushed and option["wait"]:
                continue
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if blockers and step.exhausted():
                    continue
                if not blockers and not rest:
                    step.assign(i, pose)
                    return True
                mark = step.mark()
                step.assign(i, pose)
            elif not pushed and option["turn"] and not step.exhausted():
                if pose != desired and distance(pose, option["dist"]) >= distance(
                    current[i], step.state(i)["dist"]
                ):
                    continue
                if not step.sweepers(i, pose):
                    continue
                mark = step.mark()
                blockers = step.clear(i, pose)
                if blockers is None:
                    step.undo(mark)
                    continue
            else:
                continue

            pending = tuple(sorted(blockers, key=blocker_order)) + rest
            if resolve(pending, depth + 1):
                return True
            step.undo(mark)
        return False

    pending = tuple(sorted(
        {j for i in fixed for j in step.blockers_of(i)}, key=blocker_order
    ))
    if not resolve(pending, 0):
        return

    roots = step.mark()
    progressed = False
    for i in order:
        if step.assigned(i) is not None:
            continue
        if push(i, (), False, 0):
            progressed = True
            continue
        if progressed and len(fixed) <= 2 and not step.exhausted():
            step.undo(roots)
            if push(i, (), False, 0):
                for j in order:
                    if step.assigned(j) is None and not push(j, (), False, 0):
                        return
        return
