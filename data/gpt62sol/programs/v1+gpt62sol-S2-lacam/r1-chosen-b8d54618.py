import heapq


memory = {
    "calls": 0,
    "episodes": 0,
    "retry_at": 0,
    "origins": set(),
    "complete": {},
    "prefix": {},
    "endpoint": None,
    "areas": (),
}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    agents = range(n)
    here = tuple(step.pose(i) for i in agents)
    fixed = tuple(sorted(step.constrained()))
    if not memory["areas"]:
        memory["areas"] = tuple(view.agents[i]["area"] for i in agents)
    areas = memory["areas"]
    memory["calls"] += 1
    call = memory["calls"]

    def blocker_order(i):
        return -areas[i], i

    def replay(target):
        if any(step.assigned(i) != target[i] for i in fixed):
            return False

        mark = step.mark()
        pending = [(i, False) for i in reversed(order)]
        for i in fixed:
            pending.extend((j, True) for j in step.blockers_of(i))

        while pending:
            i, pushed = pending.pop()
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned != target[i]:
                    step.undo(mark)
                    return False
                continue
            if pushed and (step.exhausted() or target[i] == here[i]):
                step.undo(mark)
                return False

            ok, blockers = step.check(i, target[i])
            if not ok or (blockers and step.exhausted()):
                step.undo(mark)
                return False
            step.assign(i, target[i])
            pending.extend((j, True) for j in blockers)
        return True

    entry = memory["complete"].get(here)
    target = entry[1] if entry is not None else memory["prefix"].get(here)
    if target is not None and replay(target):
        return

    def repair_schedule(first_episode):
        distances = tuple(view.dist(i, here[i]) for i in agents)
        if max(distances) >= view.INF or not any(distances):
            return None, 0, False

        toolbox = view.toolbox
        route_ids = {}
        routes = []
        tables = {}
        pose_boxes = {}
        pair_results = {}
        queries = {}
        work = 0
        searches = 0
        work_limit = min(95000, 10000 + (2200 if first_episode else 1250) * n)
        search_limit = min(64, 18 + 3 * n) if first_episode else min(38, 12 + 2 * n)
        expansion_limit = min(30, 10 + n) if first_episode else min(17, 6 + n)

        def overlaps(a, b):
            return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]

        def pose_box(i, pose):
            key = (i, pose)
            box = pose_boxes.get(key)
            if box is None:
                cells = view.cells(i, pose)
                box = (
                    min(x for x, y in cells),
                    min(y for x, y in cells),
                    max(x for x, y in cells),
                    max(y for x, y in cells),
                )
                pose_boxes[key] = box
            return box

        def register(i, path):
            path = tuple(path)
            key = (i, path)
            existing = route_ids.get(key)
            if existing is not None:
                return existing

            boxes = [pose_box(i, pose) for pose in path]
            shape = view.agents[i]
            turn_pad = shape["length"] + shape["width"]
            frames = []
            for t, (a, b) in enumerate(zip(boxes, boxes[1:])):
                # Enclose the entire rotation before asking the toolbox for an exact check.
                pad = turn_pad if path[t][2] != path[t + 1][2] else 0
                frames.append((
                    min(a[0], b[0]) - pad,
                    min(a[1], b[1]) - pad,
                    max(a[2], b[2]) + pad,
                    max(a[3], b[3]) + pad,
                ))
            frames.append(boxes[-1])
            bounds = (
                min(box[0] for box in frames),
                min(box[1] for box in frames),
                max(box[2] for box in frames),
                max(box[3] for box in frames),
            )
            index = len(routes)
            route_ids[key] = index
            routes.append((i, path, frames, bounds))
            return index

        def route_table(index):
            table = tables.get(index)
            if table is None:
                i, path, _, _ = routes[index]
                table = toolbox.new_table()
                table.add_path(i, path)
                tables[index] = table
            return table

        def collision(a, b):
            nonlocal work
            key = (min(a, b), max(a, b))
            known = pair_results.get(key)
            if known is not None:
                return known
            if work >= work_limit:
                return None

            work += 1
            if b in tables and a not in tables:
                a, b = b, a
            _, path_a, frames_a, bounds_a = routes[a]
            j, path_b, frames_b, bounds_b = routes[b]
            result = -1
            if overlaps(bounds_a, bounds_b):
                end_a, end_b = len(path_a) - 1, len(path_b) - 1
                for t in range(max(end_a, end_b)):
                    work += 1
                    u, v = min(t, end_a), min(t, end_b)
                    if overlaps(frames_a[u], frames_b[v]):
                        if not route_table(a).step_ok(j, path_b[v], path_b[min(v + 1, end_b)], t):
                            result = t
                            break
            pair_results[key] = result
            return result

        def replan(i, guards):
            nonlocal searches
            key = (i, tuple(sorted(guards)))
            if key in queries:
                return queries[key]
            if searches >= search_limit or step.exhausted():
                return None

            searches += 1
            if len(guards) == 1:
                table = route_table(guards[0])
            else:
                table = toolbox.new_table()
                for index in guards:
                    j, path, _, _ = routes[index]
                    table.add_path(j, path)
            horizon = max(len(routes[index][1]) for index in guards)
            cap = min(4900, 480 + 24 * distances[i] + 12 * horizon + 75 * areas[i])
            path = table.path(i, here[i], cap=cap)
            result = register(i, path) if path else None
            queries[key] = result
            return result

        empty = toolbox.new_table()
        initial = []
        for i in agents:
            if step.exhausted():
                return None, 0, False
            if distances[i] == 0:
                path = (here[i],)
            else:
                cap = min(5400, 240 + 24 * distances[i] + 50 * areas[i])
                path = empty.path(i, here[i], cap=cap)
                if not path:
                    return None, 0, False
            initial.append(register(i, path))

        initial = tuple(initial)
        lower_bound = sum(distances)
        frontier = []
        seen = set()
        best_ids = initial
        best_key = (-1, 0, 0)
        best_prefix = 0

        def submit(ids, previous, changed):
            nonlocal best_ids, best_key, best_prefix
            if ids in seen:
                return None
            seen.add(ids)

            changed_set = set(changed)
            conflicts = [
                (t, a, b) for t, a, b in previous
                if a not in changed_set and b not in changed_set
            ]
            for i in changed:
                for j in agents:
                    if j == i or (j < i and j in changed_set):
                        continue
                    t = collision(ids[i], ids[j])
                    if t is None:
                        return None
                    if t >= 0:
                        conflicts.append((t, min(i, j), max(i, j)))

            if not conflicts:
                return ids

            conflicts.sort(key=lambda item: (
                item[0], -areas[item[1]] - areas[item[2]], item[1], item[2]
            ))
            cost = sum(len(routes[index][1]) - 1 for index in ids)
            safe = min(14, conflicts[0][0])
            score = (safe, -len(conflicts), -cost)
            if score > best_key:
                best_key, best_ids, best_prefix = score, ids, safe

            excess = max(0, cost - lower_bound)
            estimate = 6 * len(conflicts) + excess // max(5, n // 3)
            heapq.heappush(frontier, (estimate, -safe, cost, ids, conflicts))
            return None

        def revise(ids, conflicts, mover, anchor, delay):
            anchor_id = ids[anchor]
            candidate = list(ids)
            changed = []
            if delay:
                path = routes[anchor_id][1]
                if len(path) == 1:
                    return None
                t = min(len(path) - 2, max(0, conflicts[0][0] - 1))
                shifted = path[:t + 1] + (path[t],) * delay + path[t + 1:]
                anchor_id = register(anchor, shifted)
                candidate[anchor] = anchor_id
                changed.append(anchor)

                contact = collision(ids[mover], anchor_id)
                if contact is None:
                    return None
                if contact < 0:
                    return submit(tuple(candidate), conflicts, changed)

            guards = [anchor_id]
            for _, a, b in conflicts:
                if a == mover:
                    other = b
                elif b == mover:
                    other = a
                else:
                    continue
                if other != anchor and all(collision(ids[other], g) == -1 for g in guards):
                    guards.append(ids[other])
                    if len(guards) == 3:
                        break

            replacement = replan(mover, guards)
            if replacement is None and len(guards) > 1:
                replacement = replan(mover, guards[:1])
            if replacement is None:
                return None
            candidate[mover] = replacement
            changed.append(mover)
            return submit(tuple(candidate), conflicts, changed)

        solved = submit(initial, (), tuple(agents))
        for _ in range(expansion_limit):
            if solved is not None or not frontier or searches >= search_limit or work >= work_limit:
                break
            if step.exhausted():
                break

            _, _, _, ids, conflicts = heapq.heappop(frontier)
            t, a, b = conflicts[0]
            directions = sorted(
                ((a, b), (b, a)),
                key=lambda pair: (
                    t >= len(routes[ids[pair[0]]][1]) - 1,
                    areas[pair[0]],
                    pair[0],
                ),
            )
            for delay in (0, 2, 4):
                for mover, anchor in directions:
                    solved = revise(ids, conflicts, mover, anchor, delay)
                    if solved is not None or searches >= search_limit or work >= work_limit:
                        break
                if solved is not None or searches >= search_limit or work >= work_limit:
                    break

        if solved is not None:
            paths = tuple(routes[index][1] for index in solved)
            return paths, max(map(len, paths)) - 1, True
        return tuple(routes[index][1] for index in best_ids), best_prefix, False

    retry = (
        n > 1
        and not fixed
        and len(order) == n
        and memory["episodes"] < (6 if n <= 30 else 4)
        and here not in memory["origins"]
        and (call >= memory["retry_at"] or here == memory["endpoint"])
        and not step.exhausted()
    )
    if retry:
        memory["origins"].add(here)
        memory["episodes"] += 1
        episode = memory["episodes"]
        memory["retry_at"] = call + min(160, 14 * (1 << (episode - 1)))
        paths, horizon, complete = repair_schedule(episode == 1)
        if paths is not None:
            previous = here
            if complete:
                cache = memory["complete"]
                if len(cache) + horizon > 4096:
                    cache.clear()
            else:
                cache = memory["prefix"]
                cache.clear()

            for t in range(1, horizon + 1):
                following = tuple(path[min(t, len(path) - 1)] for path in paths)
                if following == previous:
                    continue
                if complete:
                    remaining = horizon - t + 1
                    old = cache.get(previous)
                    if old is None or remaining < old[0]:
                        cache[previous] = (remaining, following)
                else:
                    cache[previous] = following
                previous = following

            if not complete:
                cache.pop(previous, None)
                memory["endpoint"] = previous if previous != here else None

            entry = memory["complete"].get(here)
            planned = entry[1] if entry is not None else memory["prefix"].get(here)
            if planned is not None:
                if replay(planned):
                    return
                target = planned
            elif target is None:
                target = tuple(path[min(1, len(path) - 1)] for path in paths)

    choices = {}
    fuel = 0

    def options_for(i):
        cached = choices.get(i)
        if cached is not None:
            return cached

        options = step.options(i)
        baseline = [options[k] for k in step.rank(i, options)]
        hint = target[i] if target is not None else here[i]
        if hint != here[i]:
            baseline.sort(key=lambda option: option["pose"] != hint)

        pushed = [
            (rank, option) for rank, option in enumerate(baseline)
            if not option["wait"]
        ]
        pushed.sort(key=lambda item: (
            item[1]["pose"] != hint,
            item[0] + min(4, 2 * item[1]["blockers"]),
            item[0],
        ))
        cached = baseline, [option for _, option in pushed]
        choices[i] = cached
        return cached

    def settle(pending, depth=0):
        nonlocal fuel
        while pending and step.assigned(pending[0]) is not None:
            pending = pending[1:]
        if not pending:
            return True
        if depth >= 26 or fuel <= 0 or step.exhausted():
            return False

        i, rest = pending[0], pending[1:]
        for option in options_for(i)[1]:
            if fuel <= 0 or step.exhausted():
                break
            fuel -= 1
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                continue

            mark = step.mark()
            step.assign(i, pose)
            children = tuple(sorted(blockers, key=blocker_order))
            if settle(children + rest, depth + 1):
                return True
            step.undo(mark)
        return False

    def place_root(i):
        distance = step.state(i)["dist"]
        if distance == 0 and (target is None or target[i] == here[i]):
            ok, blockers = step.check(i, here[i])
            if ok and not blockers:
                return True

        for option in options_for(i)[0]:
            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if option["wait"]:
                    if not blockers:
                        return True
                    continue
                if not blockers:
                    step.assign(i, pose)
                    return True
                if fuel > 0 and not step.exhausted():
                    mark = step.mark()
                    step.assign(i, pose)
                    if settle(tuple(sorted(blockers, key=blocker_order))):
                        return True
                    step.undo(mark)
            elif (
                option["turn"]
                and (option["dist"] < distance or (target is not None and pose == target[i]))
                and fuel > 0
                and not step.exhausted()
                and step.sweepers(i, pose)
            ):
                wait_ok, wait_blockers = step.check(i, here[i])
                if wait_ok and not wait_blockers:
                    mark = step.mark()
                    displaced = step.clear(i, pose)
                    if displaced is not None and settle(tuple(sorted(displaced, key=blocker_order))):
                        return True
                    step.undo(mark)
        return False

    mark = step.mark()
    required = set()
    for i in fixed:
        required.update(step.blockers_of(i))
    fuel = 96
    if not settle(tuple(sorted(required, key=blocker_order))):
        step.undo(mark)
        return

    for i in order:
        if step.assigned(i) is None:
            fuel = 36
            if not place_root(i):
                step.undo(mark)
                return
