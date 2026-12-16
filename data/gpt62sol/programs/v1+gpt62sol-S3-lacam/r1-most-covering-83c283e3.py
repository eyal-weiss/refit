from collections import deque
from heapq import heappop, heappush


memory = {}


def generate(order, step, view) -> None:
    if not order:
        return

    agents = range(view.n_agents)
    current = tuple(step.pose(i) for i in agents)
    fixed = tuple(sorted(step.constrained()))
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    radius = 12

    def propagate(domains, changed):
        queue = deque(changed)
        while queue:
            j = queue.popleft()
            for i in contacts[j]:
                old = domains[i]
                kept = tuple(
                    pose for pose in old
                    if any(
                        goal_cells[i][pose].isdisjoint(goal_cells[j][other])
                        for other in domains[j]
                    )
                )
                if not kept:
                    return None
                if kept != old:
                    domains[i] = kept
                    queue.append(i)
        return domains

    if not memory:
        goal_cells = []
        owners = {}
        for i in agents:
            x, y, heading = view.agents[i]["goal"]
            headings = range(4) if heading is None else (heading,)
            poses = ((x, y, h) for h in headings)
            cells = {
                pose: frozenset(view.cells(i, pose))
                for pose in poses
                if view.fits(i, pose) and view.dist(i, pose) == 0
            }
            goal_cells.append(cells)
            for cell in set().union(*cells.values()):
                owners.setdefault(cell, []).append(i)

        neighbors = [set() for i in agents]
        for ids in owners.values():
            for i in ids:
                neighbors[i].update(j for j in ids if j != i)
        contacts = tuple(tuple(sorted(ids)) for ids in neighbors)
        domains = [tuple(cells) for cells in goal_cells]
        domains = propagate(domains, agents) if all(domains) else None

        memory.update(
            goal_cells=goal_cells,
            goal_owners=owners,
            contacts=contacts,
            domains=domains,
            restricted={
                i: domains[i] for i in agents
                if domains is not None and len(domains[i]) < len(goal_cells[i])
            },
            areas=tuple(view.agents[i]["area"] for i in agents),
            extents=tuple(
                view.agents[i]["length"] + view.agents[i]["width"]
                for i in agents
            ),
            rotating=tuple(
                view.agents[i]["motion"] == "forward_rotate" for i in agents
            ),
            trees={},
            guides={},
            prefixes={},
            hints={},
            checkpoints=set(),
            seen=set(),
            queries=1450,
            conflict_queries=780,
            conflict_attempts=0,
            staging_queries=680,
            staging_attempts=0,
        )

    goal_cells = memory["goal_cells"]
    contacts = memory["contacts"]
    restricted = memory["restricted"]
    areas = memory["areas"]
    extents = memory["extents"]
    rotating = memory["rotating"]
    guides = memory["guides"]
    prefixes = memory["prefixes"]
    hints = memory["hints"]
    checkpoints = memory["checkpoints"]

    def reverse_distances(i, goals):
        key = (i, goals)
        trees = memory["trees"]
        if key in trees:
            return trees[key]

        distances = dict.fromkeys(goals, 0)
        queue = deque(goals)
        while queue:
            pose = queue.popleft()
            distance = distances[pose]
            if distance == radius:
                continue
            for other in view.neighbours(i, pose):
                if other[:2] == pose[:2] and other not in distances:
                    distances[other] = distance + 1
                    queue.append(other)
            x, y, h = pose
            dx, dy = directions[h]
            rear = (x - dx, y - dy, h)
            if (
                rear not in distances and view.fits(i, rear)
                and pose in view.neighbours(i, rear)
            ):
                distances[rear] = distance + 1
                queue.append(rear)
        trees[key] = distances
        return distances

    def follow(target):
        if target is None or any(step.assigned(i) != target[i] for i in fixed):
            return False

        def commit(i, depth):
            chosen = step.assigned(i)
            if chosen is not None:
                return chosen == target[i]
            if depth >= 100:
                return False
            pose = target[i]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                return False
            step.assign(i, pose)
            return all(commit(j, depth + 1) for j in blockers)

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

    def plan(first):
        toolbox = view.toolbox
        initial_domains = memory["domains"]
        distances = tuple(view.dist(i, current[i]) for i in agents)
        if any(d >= view.INF for d in distances):
            return

        budget = "queries"
        allowance = min(
            memory[budget],
            max(550, min(740, 4 * view.n_agents)) if first
            else max(115, min(195, 3 * view.n_agents + 35)),
        )
        points = tuple(i for i in agents if areas[i] == 1)
        trie = {}
        tried = {}
        probes = {}
        collisions = {}
        recorded = set()
        repaired = set()
        frontier = []
        serial = 0

        def query(i, start, table, cap):
            nonlocal allowance
            if allowance <= 0:
                return None
            allowance -= 1
            memory[budget] -= 1
            path = table.path(i, start, cap)
            return tuple(path) if path else None

        def horizon(paths, hold=0):
            return max(hold, max((len(path) for path in paths.values()), default=0))

        def table_for(paths, hold=0, skip=None, offset=0, markers=None):
            table = toolbox.new_table()
            for j, path in paths.items():
                if markers is None or j not in markers:
                    table.add_path(j, path[min(offset, len(path) - 1):])
            if hold > offset:
                for j in agents:
                    if j != skip and j not in paths and (markers is None or j not in markers):
                        table.hold(j, current[j], hold - offset)
            if markers:
                for j, pose in markers.items():
                    table.add_path(j, (pose,))
            return table

        def waits(i, pose, table, first_tick, last_tick):
            return all(
                table.step_ok(i, pose, pose, t)
                for t in range(first_tick, last_tick)
            )

        def compatible(i, path, table, end):
            last = len(path) - 1
            return all(
                table.step_ok(i, path[min(t, last)], path[min(t + 1, last)], t)
                for t in range(max(len(path), end))
            )

        def narrow(domains, i, pose):
            if pose not in domains[i]:
                return None
            if not contacts[i] or len(domains[i]) == 1:
                return domains
            revised = domains.copy()
            revised[i] = (pose,)
            return propagate(revised, (i,))

        def retained_domains(paths):
            domains = initial_domains
            for i, path in paths.items():
                domains = narrow(domains, i, path[-1])
                if domains is None:
                    break
            return domains

        def adjust_finish(i, path, table, goals, end):
            local = reverse_distances(i, goals)
            best = None
            last = len(path) - 1
            for back in (0, 1, 2, 4, 7, 10, 13):
                cut = last - back
                if cut < 0 or path[cut] not in local:
                    continue
                start = path[cut]
                remaining = local[start]
                for delay in (0, 2, 5):
                    finish = cut + delay + remaining
                    if best is not None and finish >= len(best) - 1:
                        continue
                    if not waits(i, start, table, cut, cut + delay):
                        continue
                    for choose in (min, max):
                        pose = start
                        suffix = []
                        for t in range(cut + delay, finish):
                            distance = local[pose] - 1
                            following = choose((
                                other for other in view.neighbours(i, pose)
                                if local.get(other) == distance
                                and table.step_ok(i, pose, other, t)
                            ), default=None)
                            if following is None:
                                break
                            suffix.append(following)
                            pose = following
                        else:
                            if waits(i, pose, table, finish, max(end, finish + 1)):
                                best = path[:cut + 1] + (start,) * delay + tuple(suffix)
                                break
            return best

        def guarded_route(i, start, paths, hold, offset, base, goals, cap):
            donors = tuple(j for j in points if j != i and j not in paths)
            donors += tuple(j for j in points if j != i and j in paths)
            if not donors:
                return None

            bad = [cells for pose, cells in goal_cells[i].items() if pose not in goals]
            good = tuple(dict.fromkeys(goal_cells[i][pose] for pose in goals))
            protected = (frozenset().union(*good),) + good
            start_cells = frozenset(view.cells(i, start))
            end = max(1, horizon(paths, hold) - offset)

            for safe in dict.fromkeys(protected):
                if allowance <= 0:
                    break
                uncovered = [cells - safe - start_cells for cells in bad]
                if not uncovered or any(not cells for cells in uncovered):
                    continue
                markers = {}
                for j in donors:
                    cells = sorted(
                        set().union(*uncovered),
                        key=lambda cell: (-sum(cell in group for group in uncovered), cell),
                    )
                    for x, y in cells:
                        pose = (x, y, current[j][2])
                        if view.fits(j, pose) and waits(j, pose, base, 0, end):
                            markers[j] = pose
                            uncovered = [
                                group for group in uncovered if (x, y) not in group
                            ]
                            break
                    if not uncovered:
                        break
                if uncovered:
                    continue
                guarded = table_for(paths, hold, i, offset, markers)
                path = query(i, start, guarded, cap)
                if path and path[-1] in goals and compatible(i, path, base, end):
                    return path
            return None

        def route(i, paths, hold, cap, domains, prefix=()):
            offset = len(prefix) - 1 if prefix else 0
            start = prefix[-1] if prefix else current[i]
            table = table_for(paths, hold, i, offset)
            path = query(i, start, table, cap)
            if path is None:
                return None, domains
            revised = narrow(domains, i, path[-1])
            if revised is None:
                choices = {}
                for pose in domains[i]:
                    supported = narrow(domains, i, pose)
                    if supported is not None:
                        choices[pose] = supported
                if not choices:
                    return None, domains
                adjusted = None
                if rotating[i]:
                    adjusted = adjust_finish(
                        i, path, table, tuple(choices), horizon(paths, hold) - offset
                    )
                if adjusted is None:
                    adjusted = guarded_route(i, start, paths, hold, offset, table, choices, cap)
                if adjusted is None:
                    return None, domains
                path = adjusted
                revised = choices[path[-1]]
            return prefix[:-1] + path, revised

        def build(priority, hold, cap, delay=0, retained=None, domains=None):
            if retained is None:
                paths = {}
                domains = initial_domains
                node = trie.setdefault((hold, cap, delay), {})
            else:
                paths = retained.copy()
                node = {}

            for i in priority:
                if i in paths:
                    continue
                entry = node.get(i)
                if entry is None:
                    if allowance <= 0:
                        return paths, i
                    path = None
                    if delay and areas[i] > 1 and 0 < distances[i] <= 16:
                        pose = current[i]
                        table = table_for(paths, hold, i)
                        if waits(i, pose, table, 0, delay):
                            path, revised = route(
                                i, paths, hold, cap, domains, (pose,) * (delay + 1)
                            )
                    if path is None:
                        path, revised = route(i, paths, hold, cap, domains)
                    entry = (path, revised, {})
                    node[i] = entry
                path, domains, node = entry
                if path is None:
                    return paths, i
                paths[i] = path
            return paths, None

        def arrival(i, path):
            t = len(path) - 1
            while t > 0 and view.dist(i, path[t - 1]) == 0:
                t -= 1
            return t

        def joint_chain(paths, last_tick):
            chain = [current]
            locations = {current: 0}
            for t in range(1, last_tick + 1):
                position = tuple(paths[i][min(t, len(paths[i]) - 1)] for i in agents)
                index = locations.get(position)
                if index is None:
                    locations[position] = len(chain)
                    chain.append(position)
                elif index + 1 < len(chain):
                    for removed in chain[index + 1:]:
                        del locations[removed]
                    del chain[index + 1:]
            return chain

        def publish(paths):
            if first and allowance > 0:
                late = sorted(
                    ((arrival(i, paths[i]) - distances[i], i) for i in agents),
                    reverse=True,
                )
                for excess, i in late[:2]:
                    if excess < 3 or allowance <= 0:
                        break
                    retained = {j: path for j, path in paths.items() if j != i}
                    domains = retained_domains(retained)
                    if domains is None:
                        continue
                    revised, _ = route(i, retained, 0, 3200, domains)
                    if revised and (arrival(i, revised), len(revised)) < (
                        arrival(i, paths[i]), len(paths[i])
                    ):
                        paths[i] = revised

            chain = joint_chain(paths, horizon(paths) - 1)
            for before, after in zip(chain, chain[1:]):
                guides[before] = after
            guides.pop(chain[-1], None)

        def record(priority, paths, failed, hold):
            nonlocal serial
            if failed is None:
                publish(paths)
                return True
            signature = (failed, hold, tuple(sorted(paths.items())))
            if paths and signature not in recorded:
                recorded.add(signature)
                serial += 1
                gain = sum(
                    distances[i] - view.dist(i, path[min(1, len(path) - 1)])
                    for i, path in paths.items()
                )
                heappush(frontier, (-len(paths), -gain, serial, priority, paths, failed, hold))
            return False

        def trial(priority, hold, cap, delay=0):
            key = (priority, hold, delay)
            if allowance <= 0 or tried.get(key, 0) >= cap:
                return False, None
            tried[key] = cap
            paths, failed = build(priority, hold, cap, delay)
            return record(priority, paths, failed, hold), failed

        def diagnose(paths, i):
            if i not in probes:
                probes[i], _ = route(i, {}, 1, 4400, initial_domains)
            solo = probes[i]
            hits = []
            if solo:
                last = len(solo) - 1
                for j, path in paths.items():
                    key = (i, j, path)
                    if key not in collisions:
                        table = table_for({j: path})
                        first_hit = None
                        parked = False
                        for t in range(max(len(solo), len(path))):
                            if table.step_ok(i, solo[min(t, last)], solo[min(t + 1, last)], t):
                                continue
                            if first_hit is None:
                                first_hit = t
                            if t >= len(path) - 1:
                                parked = True
                                break
                        collisions[key] = (first_hit, parked)
                    tick, parked = collisions[key]
                    if tick is not None:
                        hits.append((not parked, tick, -areas[j], j))
            hits.sort()
            blockers = [(j, t) for _, t, _, j in hits]
            found = {j for j, _ in blockers}
            suspects = blockers + [
                (j, len(paths[j]) - 1) for j in reversed(paths) if j not in found
            ]
            return solo, blockers, suspects[:3]

        def repair(priority, paths, failed, removed, stages, hold):
            retained = {j: path for j, path in paths.items() if j not in removed}
            domains = retained_domains(retained)
            if domains is None:
                return False
            reservations = retained.copy()
            for j, prefix in stages:
                table = table_for(reservations, hold, j)
                if not compatible(j, prefix, table, horizon(reservations, hold)):
                    return False
                reservations[j] = prefix

            path, domains = route(failed, reservations, hold, 6500, domains)
            if path is None:
                return False
            retained[failed] = path
            remaining_stages = dict(stages)
            for j, prefix in stages:
                del remaining_stages[j]
                reservations = retained.copy()
                reservations.update(remaining_stages)
                path, domains = route(j, reservations, hold, 6000, domains, prefix)
                if path is None:
                    return record(priority, retained, j, hold)
                retained[j] = path

            following = tuple(i for i in priority if i not in removed) + removed
            revised, missing = build(following, hold, 5300, retained=retained, domains=domains)
            return record(following, revised, missing, hold)

        def parking_prefixes(j, old, failed, solo, collision):
            traffic = {}
            for pose in set(solo):
                for cell in view.cells(failed, pose):
                    traffic[cell] = traffic.get(cell, 0) + 1
            goal = set(view.cells(failed, solo[-1]))
            last = len(old) - 1
            cut = min(last, max(0, collision - 1))
            roots = tuple(dict.fromkeys((cut, max(0, cut - 3), last)))
            candidates = []
            for root in roots:
                anchor = old[root]
                queue = deque([(anchor,)])
                visited = {anchor}
                while queue:
                    suffix = queue.popleft()
                    pose = suffix[-1]
                    if len(suffix) > 1 and pose != old[-1]:
                        cells = view.cells(j, pose)
                        back = view.dist(j, pose)
                        if back < view.INF:
                            prefix = old[:root] + suffix
                            score = (
                                any(cell in goal for cell in cells),
                                sum(traffic.get(cell, 0) for cell in cells),
                                max(0, len(prefix) - 1 - collision),
                                len(suffix) + back,
                                len(prefix),
                            )
                            candidates.append((score, prefix))
                    if len(suffix) >= 8 or len(visited) >= 56:
                        continue
                    for other in view.neighbours(j, pose):
                        if other not in visited:
                            visited.add(other)
                            queue.append(suffix + (other,))
            candidates.sort()
            return tuple(dict.fromkeys(prefix for _, prefix in candidates[:18]))

        def partial_chain(paths):
            selected = paths.copy()
            chain = []
            peak = 0
            for _ in range(3):
                stationary = table_for({i: (current[i],) for i in agents if i not in selected})
                previous = current
                visited = {current}
                chain = []
                peak = 0
                for t in range(min(14, horizon(selected) - 1)):
                    following = list(previous)
                    blocked = []
                    for i, path in selected.items():
                        pose = path[min(t + 1, len(path) - 1)]
                        if not stationary.step_ok(i, previous[i], pose, t):
                            blocked.append(i)
                        following[i] = pose
                    if blocked:
                        break
                    following = tuple(following)
                    if following == previous:
                        continue
                    if following in visited or following in prefixes:
                        break
                    chain.append((previous, following))
                    visited.add(following)
                    previous = following
                    gain = sum(distances[i] - view.dist(i, following[i]) for i in selected)
                    peak = max(peak, gain)
                    if following in guides:
                        break
                else:
                    break
                if len(chain) >= 3 or peak > 0 or not blocked:
                    break
                for i in blocked:
                    del selected[i]
            return chain, peak

        def search_priorities(seeds):
            path_ids = {}
            records = []
            pair_hits = {}
            routes = {}
            visited = set()
            queue = []
            counter = 0
            best_prefix = None
            best_prefix_score = None
            empty_priorities = (0,) * view.n_agents
            bits = tuple(1 << i for i in agents)

            def intern(i, path):
                key = (i, path)
                if key in path_ids:
                    return path_ids[key]
                pad = extents[i]
                bounds = (
                    min(pose[0] for pose in path) - pad,
                    max(pose[0] for pose in path) + pad,
                    min(pose[1] for pose in path) - pad,
                    max(pose[1] for pose in path) + pad,
                )
                index = len(records)
                path_ids[key] = index
                records.append((
                    i, path, table_for({i: path}), bounds, goal_cells[i][path[-1]]
                ))
                return index

            def hit(a, b):
                key = (a, b) if a < b else (b, a)
                if key in pair_hits:
                    return pair_hits[key]
                i, path, _, bounds, finish = records[key[0]]
                _, other, table, limits, other_finish = records[key[1]]
                result = None
                if (
                    bounds[0] <= limits[1] and limits[0] <= bounds[1]
                    and bounds[2] <= limits[3] and limits[2] <= bounds[3]
                ):
                    last = len(path) - 1
                    for t in range(max(len(path), len(other))):
                        if not table.step_ok(i, path[min(t, last)], path[min(t + 1, last)], t):
                            result = t, not finish.isdisjoint(other_finish)
                            break
                pair_hits[key] = result
                return result

            def reroute(i, required):
                key = i, tuple(sorted(required))
                if key not in routes:
                    if allowance <= 0:
                        return None
                    reserved = {
                        records[index][0]: records[index][1] for index in key[1]
                    }
                    domains = retained_domains(reserved)
                    result = None
                    if domains is not None:
                        path, _ = route(
                            i, reserved, 1, 4800 if reserved else 3600, domains
                        )
                        if path is not None:
                            result = intern(i, path)
                    routes[key] = result
                return routes[key]

            def consider(above, selected):
                nonlocal counter, best_prefix, best_prefix_score
                key = above, selected
                if key in visited:
                    return False
                visited.add(key)

                conflicts = []
                for i in agents:
                    for j in range(i):
                        collision = hit(selected[i], selected[j])
                        if collision is not None:
                            tick, terminal = collision
                            conflicts.append((not terminal, tick, -areas[i] - areas[j], j, i))

                if not conflicts:
                    publish({i: records[selected[i]][1] for i in agents})
                    return True

                safe_ticks = min(conflict[1] for conflict in conflicts)
                cost = sum(len(records[index][1]) - 1 for index in selected)
                score = min(safe_ticks, 16), -len(conflicts), -cost
                if safe_ticks and (best_prefix_score is None or score > best_prefix_score):
                    best_prefix = selected, min(safe_ticks, 16)
                    best_prefix_score = score

                counter += 1
                conflicts.sort()
                terminal_count = sum(not conflict[0] for conflict in conflicts)
                heappush(queue, (
                    len(conflicts) + terminal_count, cost, -safe_ticks, counter,
                    above, selected, conflicts,
                ))
                return False

            def prioritize(above, selected, higher, lower):
                if above[higher] & bits[lower] or above[lower] & bits[higher]:
                    return None

                revised = list(above)
                inherited = above[higher] | bits[higher]
                affected = [lower]
                affected.extend(i for i in agents if above[i] & bits[lower])
                for i in affected:
                    revised[i] |= inherited
                affected.sort(key=lambda i: (revised[i].bit_count(), -areas[i], i))
                chosen = list(selected)

                for i in affected:
                    ancestors = [
                        chosen[j] for j in agents if revised[i] & bits[j]
                    ]
                    old = chosen[i]
                    blocking = [
                        index for index in ancestors if hit(old, index) is not None
                    ]
                    if not blocking:
                        continue

                    remaining = [index for index in ancestors if index not in blocking]
                    reserved = []
                    for index in blocking + remaining:
                        if all(hit(index, other) is None for other in reserved):
                            reserved.append(index)

                    path = reroute(i, reserved)
                    if path is None or any(hit(path, index) is not None for index in ancestors):
                        return None
                    chosen[i] = path

                return tuple(revised), tuple(chosen)

            for seed in seeds:
                selected = []
                for i in agents:
                    path = seed.get(i)
                    index = intern(i, path) if path is not None else reroute(i, ())
                    if index is None:
                        break
                    selected.append(index)
                else:
                    if consider(empty_priorities, tuple(selected)):
                        return True, []

            for _ in range(120 if first else 48):
                if not queue or allowance <= 0:
                    break
                _, _, _, _, above, selected, conflicts = heappop(queue)
                for conflict_index, (_, tick, _, i, j) in enumerate(conflicts):
                    end_i = len(records[selected[i]][1]) - 1
                    end_j = len(records[selected[j]][1]) - 1
                    ranked = sorted(
                        ((i, end_i, j), (j, end_j, i)),
                        key=lambda entry: (tick >= entry[1], -areas[entry[0]], entry[0]),
                    )
                    added = False
                    for higher, _, lower in ranked:
                        if allowance <= 0:
                            break
                        branch = prioritize(above, selected, higher, lower)
                        if branch is not None:
                            added = True
                            if consider(*branch):
                                return True, []
                    if added or conflict_index == 2 or allowance <= 0:
                        break

            if best_prefix is None:
                return False, []
            selected, ticks = best_prefix
            paths = {i: records[selected[i]][1] for i in agents}
            chain = joint_chain(paths, ticks)
            return False, list(zip(chain, chain[1:]))

        def search_staging():
            goal_owners = memory["goal_owners"]
            refuges = {}
            single_tables = {}
            best_paths = None
            best_score = None

            def static_refuges(i, anchor):
                key = i, anchor
                if key in refuges:
                    return refuges[key]
                queue = deque([(anchor,)])
                visited = {anchor}
                candidates = []
                limit = 104 if areas[i] > 1 else 82
                while queue:
                    path = queue.popleft()
                    pose = path[-1]
                    distance = view.dist(i, pose)
                    if distance < view.INF:
                        traffic = sum(
                            sum(j != i for j in goal_owners.get(cell, ()))
                            for cell in view.cells(i, pose)
                        )
                        score = (
                            len(path) + 3 * traffic + max(0, distance - distances[i]),
                            len(path), distance,
                        )
                        candidates.append((score, path))
                    if len(path) >= 10:
                        continue
                    for other in view.neighbours(i, pose):
                        if len(visited) >= limit:
                            break
                        if other not in visited:
                            visited.add(other)
                            queue.append(path + (other,))
                candidates.sort()
                refuges[key] = tuple(path for _, path in candidates)
                return refuges[key]

            def park(i, old, hit_tick, reservations):
                table = table_for(reservations, 1, i)
                end = horizon(reservations, 1)
                late = min(len(old) - 1, hit_tick)
                roots = dict.fromkeys((late, max(0, late - 2), max(0, late - 5), 0))
                for root in roots:
                    if any(
                        not table.step_ok(i, old[t], old[t + 1], t)
                        for t in range(root)
                    ):
                        continue
                    anchor = old[root]
                    options = static_refuges(i, anchor)
                    for delay in (0, 1, 3):
                        leave = root + delay
                        if not waits(i, anchor, table, root, leave):
                            break
                        for suffix in options:
                            final = suffix[-1]
                            arrive = leave + len(suffix) - 1
                            parked = max(arrive, end - 1)
                            if not table.step_ok(i, final, final, parked):
                                continue
                            if any(
                                not table.step_ok(i, a, b, leave + offset)
                                for offset, (a, b) in enumerate(zip(suffix, suffix[1:]))
                            ):
                                continue
                            if waits(i, final, table, arrive, parked):
                                return old[:root] + (anchor,) * delay + suffix

                goals = {
                    j: path for j, path in reservations.items()
                    if path[-1] in goal_cells[j]
                }
                domains = retained_domains(goals)
                if domains is None:
                    return None
                path, _ = route(i, reservations, 1, 5900, domains)
                return path

            def first_contact(i, path, j, other):
                key = j, other
                table = single_tables.get(key)
                if table is None:
                    table = table_for({j: other})
                    single_tables[key] = table
                last = len(path) - 1
                for t in range(max(len(path), len(other))):
                    if not table.step_ok(i, path[min(t, last)], path[min(t + 1, last)], t):
                        return t
                return None

            def insert(i, paths, settled, released=(), delay=0, strict=False):
                hard = {
                    j: path for j, path in paths.items()
                    if j != i and (strict or (j in settled and j not in released))
                }
                domains = retained_domains({j: hard[j] for j in hard if j in settled})
                if domains is None:
                    return None

                prefix = ()
                if delay:
                    pose = current[i]
                    table = table_for(hard, 1, i)
                    if not waits(i, pose, table, 0, delay):
                        return None
                    prefix = (pose,) * (delay + 1)

                candidate, _ = route(i, hard, 1, 9300, domains, prefix)
                if candidate is None:
                    return None
                if strict:
                    revised = paths.copy()
                    revised[i] = candidate
                    return revised

                movable = {
                    j: path for j, path in paths.items()
                    if j != i and j not in hard
                }
                blockers = []
                if movable and not compatible(i, candidate, table_for(movable), horizon(movable)):
                    for j, path in movable.items():
                        tick = first_contact(i, candidate, j, path)
                        if tick is not None:
                            blockers.append((tick, -areas[j], j))
                blockers.sort()
                if len(blockers) > 9:
                    return None

                moving = {j for _, _, j in blockers}
                retained = {j: path for j, path in paths.items() if j not in moving}
                retained[i] = candidate
                orders = (blockers, blockers[::-1]) if 2 <= len(blockers) <= 5 else (blockers,)
                for parking_order in orders:
                    revised = retained.copy()
                    for tick, _, j in parking_order:
                        path = park(j, paths[j], tick, revised)
                        if path is None:
                            break
                        revised[j] = path
                    else:
                        return revised
                return None

            def remember(paths, settled):
                nonlocal best_paths, best_score
                ticks = min(18, horizon(paths) - 1)
                if ticks <= 0:
                    return
                peak = max(
                    sum(
                        distances[i] - view.dist(i, paths[i][min(t, len(paths[i]) - 1)])
                        for i in agents
                    )
                    for t in dict.fromkeys((min(5, ticks), min(11, ticks), ticks))
                )
                score = peak > 0, peak, len(settled), ticks
                if best_score is None or score > best_score:
                    best_score = score
                    best_paths = paths

            for attempt in range(2 if first else 1):
                if allowance <= 0:
                    break
                paths = {i: (current[i],) for i in agents}
                settled = {i for i in agents if current[i] in goal_cells[i]}
                pending = deque(sorted(
                    (i for i in agents if i not in settled),
                    key=lambda i: (
                        areas[i] == 1,
                        i not in restricted,
                        -areas[i],
                        distances[i] if attempt else -distances[i],
                        i,
                    ),
                ))
                reopen_count = {}
                failures = 0
                started_with = allowance
                attempt_limit = max(85, started_with * 3 // 5) if first and not attempt else started_with

                for _ in range(2 * view.n_agents + 12):
                    if len(settled) == view.n_agents:
                        publish(paths)
                        return True, []
                    if (
                        not pending or allowance <= 0 or failures >= min(9, len(pending))
                        or started_with - allowance >= attempt_limit
                    ):
                        break
                    i = pending.popleft()
                    if i in settled:
                        continue

                    revised = None
                    if areas[i] == 1 or attempt:
                        revised = insert(i, paths, settled, strict=True)
                    if revised is None:
                        revised = insert(i, paths, settled)
                    if revised is None and areas[i] > 1 and not attempt:
                        revised = insert(i, paths, settled, strict=True)
                    if revised is None and areas[i] > 1:
                        revised = insert(i, paths, settled, delay=3)

                    if revised is None and settled and allowance > 0:
                        locked = {j: paths[j] for j in paths if j in settled}
                        _, blockers, suspects = diagnose(locked, i)
                        choices = tuple(
                            j for j, _ in (blockers if blockers else suspects)
                            if reopen_count.get(j, 0) < 2
                        )[:3]
                        groups = [(j,) for j in choices[:2]]
                        if len(choices) > 1:
                            groups.append(choices)
                        for group in groups:
                            revised = insert(i, paths, settled, released=group)
                            if revised is not None or allowance <= 0:
                                break

                    if revised is None:
                        pending.append(i)
                        failures += 1
                        continue

                    paths = revised
                    finished = {j for j in agents if paths[j][-1] in goal_cells[j]}
                    for j in sorted(settled - finished):
                        reopen_count[j] = reopen_count.get(j, 0) + 1
                        pending.append(j)
                    settled = finished
                    failures = 0

                if len(settled) == view.n_agents:
                    publish(paths)
                    return True, []
                remember(paths, settled)

            if best_paths is None:
                return False, []
            chain = joint_chain(best_paths, min(18, horizon(best_paths) - 1))
            return False, list(zip(chain, chain[1:]))

        priority = tuple(sorted(
            agents, key=lambda i: (i not in restricted, -areas[i], -distances[i], i)
        ))
        holds = (2, 1, 4, 2, 6, 1, 3, 2) if first else (2, 1, 3)
        for index, hold in enumerate(holds):
            if allowance <= 0:
                break
            if first and index == 2:
                priority = tuple(sorted(
                    agents, key=lambda i: (i not in restricted, -areas[i], distances[i], i)
                ))
            elif index == 5:
                priority = tuple(sorted(
                    agents, key=lambda i: (i not in restricted, -distances[i], -areas[i], i)
                ))
            delay = 6 if index == 3 else 10 if index == 7 else 0
            solved, failed = trial(priority, hold, 3600 if index < 2 else 5900, delay)
            if solved:
                return
            if failed is not None:
                priority = (failed,) + tuple(i for i in priority if i != failed)

        archive = []
        for index in range(15 if first else 5):
            if not frontier or allowance <= 0:
                break
            entry = heappop(frontier)
            archive.append(entry)
            _, _, _, priority, paths, failed, hold = entry
            solo, blockers, suspects = diagnose(paths, failed)
            wait = min(hold, 2)
            variants = [(priority, 1 if hold != 1 else 3)]
            proposals = []
            established = []
            if len(blockers) >= 2:
                group = tuple(j for j, _ in blockers)
                proposals.append((group[:3], ()))
                if len(group) > 3:
                    proposals.append((group, ()))

            for j, collision in suspects[:2]:
                before = [i for i in priority if i != failed]
                before.insert(before.index(j), failed)
                after = [i for i in priority if i != j]
                after.insert(after.index(failed) + 1, j)
                variants.extend(((tuple(before), wait), (tuple(after), wait)))
                proposals.append(((j,), ()))

                last = len(paths[j]) - 1
                cut = min(last - 1, collision - 1)
                if 0 <= cut < last and paths[j][cut] != paths[j][-1]:
                    established.append((j, paths[j][:cut + 1]))
                for k in dict.fromkeys((cut, cut - 4, last - 5) if first else (cut,)):
                    if 0 <= k < last and paths[j][k] != paths[j][-1]:
                        proposals.append(((j,), ((j, paths[j][:k + 1]),)))

            pair = tuple(j for j, _ in suspects[:2])
            if len(pair) == 2:
                proposals.append((pair, ()))
            if len(established) == 2:
                proposals.append((tuple(j for j, _ in established), tuple(established)))

            for removed, stages in proposals:
                if allowance <= 0:
                    break
                key = (failed, wait, tuple(sorted(paths.items())), removed, stages)
                if key not in repaired:
                    repaired.add(key)
                    if repair(priority, paths, failed, removed, stages, wait):
                        return

            if solo and blockers and index < (5 if first else 2) and allowance >= 3:
                j, collision = blockers[0]
                spend_limit = allowance - (5 if first else 3)
                for prefix in parking_prefixes(j, paths[j], failed, solo, collision):
                    if allowance <= spend_limit or allowance < 2:
                        break
                    stages = ((j, prefix),)
                    key = (failed, 1, tuple(sorted(paths.items())), (j,), stages)
                    if key not in repaired:
                        repaired.add(key)
                        if repair(priority, paths, failed, (j,), stages, 1):
                            return

            for candidate, hold_time in variants:
                solved, _ = trial(candidate, hold_time, 5800 if index < 4 else 7800)
                if solved:
                    return

        entries = sorted(archive + frontier)[:8]
        best_chain = []
        best_score = None

        def consider_chain(chain, coverage, gain=None):
            nonlocal best_chain, best_score
            if not chain:
                return
            if gain is None:
                gain = max(
                    sum(distances[i] - view.dist(i, position[i]) for i in agents)
                    for _, position in chain
                )
            if gain <= 0 and len(chain) < 3:
                return
            score = (chain[-1][1] in guides, gain > 0, gain, coverage, len(chain))
            if best_score is None or score > best_score:
                best_score = score
                best_chain = chain

        if memory["conflict_queries"] > 0 and (
            first or current in checkpoints or memory["conflict_attempts"] < 2
        ):
            memory["conflict_attempts"] += 1
            budget = "conflict_queries"
            allowance = min(memory[budget], 520 if first else 185)
            seeds = [entry[4] for entry in entries[:3]] + [{}]
            solved, chain = search_priorities(seeds)
            if solved:
                return
            consider_chain(chain, view.n_agents)

        if memory["staging_queries"] > 0 and (
            first or current in checkpoints or memory["staging_attempts"] < 2
        ):
            memory["staging_attempts"] += 1
            budget = "staging_queries"
            allowance = min(memory[budget], 380 if first else 105)
            solved, chain = search_staging()
            if solved:
                return
            consider_chain(chain, view.n_agents)

        for _, _, _, _, paths, _, _ in entries:
            chain, gain = partial_chain(paths)
            optimistic = tuple(
                paths[i][1] if i in paths and len(paths[i]) > 1
                and paths[i][1] != current[i] else None
                for i in agents
            )
            if any(pose is not None for pose in optimistic):
                hints.setdefault(current, optimistic)
            consider_chain(chain, len(paths), gain)
        if best_chain:
            for before, after in best_chain:
                prefixes.setdefault(before, after)
            checkpoints.add(best_chain[-1][1])

    seen = memory["seen"]
    can_plan = memory["queries"] > 0 or (
        memory["conflict_queries"] > 0
        and (current in checkpoints or memory["conflict_attempts"] < 2)
    ) or (
        memory["staging_queries"] > 0
        and (current in checkpoints or memory["staging_attempts"] < 2)
    )
    if (
        target is None and not fixed and memory["domains"] is not None
        and can_plan and current not in seen and not step.exhausted()
    ):
        seen.add(current)
        count = len(seen)
        if count <= 3 or current in checkpoints or count % 4 == 0:
            plan(count == 1)
            target = guides.get(current, prefixes.get(current))
            if follow(target):
                return

    guide = target if target is not None else hints.get(current)

    def blocker_priority(i):
        return -areas[i], i

    def resolve(pending, depth):
        for index, i in enumerate(pending):
            if step.assigned(i) is None:
                if depth >= 100 or step.exhausted():
                    return False
                return push(i, pending[index + 1:], True, depth)
        return True

    def push(i, rest, pushed, depth):
        options = step.options(i)
        ranked = step.rank(i, options)
        desired = guide[i] if guide is not None else None
        allowed = restricted.get(i)
        local = None
        here = None
        if allowed is not None and rotating[i]:
            here = step.state(i)["dist"]
            if here <= radius + 1:
                local = reverse_distances(i, allowed)

        def distance(pose, nominal):
            if local is not None:
                return local.get(pose, max(radius + 1, nominal))
            if allowed is not None and nominal == 0 and pose not in allowed:
                return 4
            return nominal

        if desired is not None or allowed is not None:
            def preference(k):
                option = options[k]
                pose = option["pose"]
                score = distance(pose, option["dist"]) if allowed is not None else 0
                return pose != desired, score

            ranked = sorted(ranked, key=preference)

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
                mark = step.mark()
                step.assign(i, pose)
            elif not pushed and option["turn"] and not step.exhausted():
                if here is None:
                    here = step.state(i)["dist"]
                improves = distance(pose, option["dist"]) < distance(current[i], here)
                if (pose != desired and not improves) or not step.sweepers(i, pose):
                    continue
                mark = step.mark()
                blockers = step.clear(i, pose)
                if blockers is None:
                    step.undo(mark)
                    continue
            else:
                continue

            if not blockers and not rest:
                return True
            pending = tuple(sorted(blockers, key=blocker_priority)) + rest
            if resolve(pending, depth + 1):
                return True
            step.undo(mark)
        return False

    pending = tuple(sorted(
        {j for i in fixed for j in step.blockers_of(i)}, key=blocker_priority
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
