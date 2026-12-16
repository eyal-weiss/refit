import random
from collections import deque
from heapq import heappop, heappush


memory = {}


def generate(order, step, view) -> None:
    order = tuple(order)
    n = step.n_agents
    now = step.time
    inf = view.INF
    poses = tuple(step.pose(i) for i in range(n))
    distances = tuple(min(inf, view.dist(i, poses[i])) for i in range(n))
    fixed = {i: step.assigned(i) for i in step.constrained()}
    done = distances.count(0)
    if done == n and not fixed:
        return

    total = sum(d for d in distances if d < inf)
    if now != memory.get("time", now - 1) + 1:
        memory.clear()
    if not memory:
        memory.update(
            areas=tuple(view.agents[i]["area"] for i in range(n)),
            visits=[{} for _ in range(n)],
            best=list(distances),
            improved=[now] * n,
            configurations={},
            total=total,
            done=done,
            progress=now,
            yielded={},
            cooldown={},
        )

    previous = memory.get("poses", poses)
    previous_distances = memory.get("distances", distances)
    memory.update(time=now, poses=poses, distances=distances)
    if total < memory["total"] or done > memory["done"]:
        memory["progress"] = now
    memory["total"] = min(total, memory["total"])
    memory["done"] = max(done, memory["done"])
    stalled = now - memory["progress"]

    configurations = memory["configurations"]
    repeated = now - configurations.pop(poses, now - 25) <= 12
    configurations[poses] = now
    if len(configurations) > 24:
        del configurations[next(iter(configurations))]

    areas = memory["areas"]
    visits = memory["visits"]
    improved = memory["improved"]
    position = {i: k for k, i in enumerate(order)}
    active = [i for i in order if 0 < distances[i] < inf]
    for i in order:
        if distances[i] < memory["best"][i] or previous_distances[i] == 0:
            memory["best"][i] = distances[i]
            improved[i] = now
        history = visits[i]
        history.pop(poses[i], None)
        history[poses[i]] = now
        if len(history) > 24:
            del history[next(iter(history))]

    toolbox = view.toolbox
    footprints = {}
    occupied = {}

    def cells(i, pose):
        key = (i, pose)
        if key not in footprints:
            footprints[key] = frozenset(view.cells(i, pose))
        return footprints[key]

    def owners():
        if not occupied:
            for i in order:
                for cell in cells(i, poses[i]):
                    occupied[cell] = i
        return occupied

    def install(targets):
        if any(targets.get(i, target) != target for i, target in fixed.items()):
            return False
        mark = step.mark()
        pending = [(i, False) for i in reversed(tuple(targets))]
        for i in fixed:
            pending.extend((j, True) for j in step.blockers_of(i))
        while pending:
            i, pushed = pending.pop()
            target = targets.get(i)
            assigned = step.assigned(i)
            if assigned is not None and (target is None or target == assigned):
                continue
            if target is None or assigned is not None or (pushed and step.exhausted()):
                step.undo(mark)
                return False
            ok, blockers = step.check(i, target)
            if not ok or (blockers and step.exhausted()):
                step.undo(mark)
                return False
            step.assign(i, target)
            pending.extend((j, True) for j in blockers)
        return True

    def at(path, age):
        return path[min(age, len(path) - 1)]

    def install_routes(candidate):
        return install({i: at(path, now - start + 1)
                        for i, (start, path) in candidate.items()})

    routes = {}
    for i, (start, path) in memory.get("routes", {}).items():
        age = now - start
        if age >= 0 and at(path, age) == poses[i]:
            if i not in fixed or at(path, age + 1) == fixed[i]:
                routes[i] = (start, path)

    def use_maneuver(maneuver):
        start, paths, fence, duration = maneuver
        age = now - start
        if fixed or not 0 <= age < duration:
            return None
        if any(at(path, age) != poses[i] for i, path in paths.items()):
            return None
        if any(i not in paths and cells(i, poses[i]) & fence for i in order):
            return None
        if install({i: at(path, age + 1) for i, path in paths.items()}):
            return fence
        return None

    fence = None
    maneuver = memory.pop("maneuver", None)
    if maneuver is not None:
        fence = use_maneuver(maneuver)
        if fence is not None:
            memory["maneuver"] = maneuver

    if fence is None and len(routes) == n and install_routes(routes):
        memory["routes"] = routes
        memory.pop("focus", None)
        return

    phase = memory.get("focus")
    cooldown = memory["cooldown"]
    if phase is not None:
        i, until, edges, old_line = phase
        if fixed or now >= until or distances[i] in (0, inf):
            cooldown[i] = now + 16
            memory.pop("focus")
            phase = None
    if (
        phase is None and fence is None and not fixed and active
        and now >= memory.get("focus_after", 0)
        and (stalled >= 20 or (repeated and stalled >= 10))
    ):
        i = min(active, key=lambda j: (
            cooldown.get(j, 0) > now,
            now - improved[j] < 6,
            position[j] // 4 - 3 * (areas[j] - 1)
            - min(12, (now - improved[j]) // 3),
            distances[j],
            position[j],
        ))
        phase = (i, now + 9, {}, ())
        memory["focus"] = phase
        memory["focus_after"] = now + 14
    focus = phase[0] if phase is not None else None

    def parking_order():
        goals = {}
        parked = {}
        for i in order:
            x, y, heading = view.agents[i]["goal"]
            goal = (x, y, poses[i][2] if heading is None else heading)
            if view.fits(i, goal):
                goals[i] = goal
                for cell in cells(i, goal):
                    parked.setdefault(cell, set()).add(i)
        result = [(0, 0)] * n
        for i, goal in goals.items():
            counts = []
            for p in view.neighbours(i, goal):
                if p != goal:
                    hits = set()
                    for cell in cells(i, p):
                        hits.update(parked.get(cell, ()))
                    counts.append(len(hits - {i}))
            result[i] = (-min(counts, default=0), counts.count(0))
        return result

    def route_score(candidate):
        coverage = excess = 0
        for i, (start, path) in candidate.items():
            age = now - start
            coverage += 3 if distances[i] else 1
            coverage += at(path, age + 1) != poses[i]
            excess += max(0, len(path) - 1 - age - distances[i])
        return coverage, -excess

    def route_contacts(i, table):
        pose = poses[i]
        distance = distances[i]
        counts = {}
        for t in range(1, 9):
            if distance:
                options = [
                    p for p in view.neighbours(i, pose)
                    if view.dist(i, p) < distance
                ]
                if options:
                    pose = min(options, key=lambda p: (
                        sum(cell in occupied for cell in cells(i, p)), p
                    ))
                    distance = view.dist(i, pose)
            hits = {table.occupant(t, x, y) for x, y in cells(i, pose)}
            for j in hits - {None, i}:
                counts[j] = counts.get(j, 0) + 1
        return sorted(counts, key=lambda j: (-counts[j], position[j]))[:5]

    if (
        fence is None and active and now >= memory.get("retry", 0)
        and not step.exhausted()
    ):
        memory["retry"] = now + max(3, 6 + n // 15 - 3 * (stalled >= 6))
        if "parking" not in memory:
            memory["parking"] = parking_order()
        parking = memory["parking"]
        best_routes = routes
        best_score = route_score(routes)
        for _ in range(2 if n <= 26 else 1):
            if step.exhausted():
                break
            trial = memory.get("trial", 0)
            memory["trial"] = trial + 1
            mode = trial % 6
            priority = list(order)
            proposal = memory.get("proposal")

            if mode == 4:
                rng = random.Random(n * 1000003 + now * 9176 + trial * 131 + total)
                rng.shuffle(priority)
                priority.sort(key=lambda i: distances[i] == 0)
            elif mode == 2:
                priority.sort(key=lambda i: (distances[i] == 0, distances[i], -areas[i]))
            elif mode in (3, 5) and proposal is not None:
                priority = list(proposal)
            else:
                priority.sort(key=lambda i: (
                    distances[i] == 0, parking[i], -areas[i], -distances[i]
                ))

            if mode in (1, 2, 4):
                limit = max(3, min(12, n // 8))
                promoted = {i: k for k, i in enumerate(memory.get("failed", ())[:limit])}
                priority.sort(key=lambda i: promoted.get(i, n))
            if focus is not None and mode in (0, 3, 5):
                priority.remove(focus)
                priority.insert(0, focus)

            table = toolbox.new_table()
            candidate = {}
            if mode == 1 or (mode == 3 and focus is None and stalled < 8):
                reopen = memory.get("reopen", ()) if stalled >= 8 else ()
                for i in priority:
                    if i in routes and i not in reopen:
                        start, path = routes[i]
                        age = now - start
                        if age + 1 < len(path):
                            table.add_path(i, path[age:])
                            candidate[i] = (start, path)

            staged = mode == 5 and stalled >= 6 and not fixed
            failed = []
            for index, i in enumerate(priority):
                if step.exhausted():
                    break
                if i in candidate or distances[i] >= inf:
                    continue
                cap = min(
                    9500,
                    (650 if n >= 80 else 1100)
                    + 28 * min(distances[i], 220) + 100 * min(stalled, 16),
                )
                path = None
                delay = 0
                if staged and not candidate and distances[i]:
                    staged = False
                    hold_steps = 2 + (trial // 6) % 2
                    staging = toolbox.new_table()
                    x, y, _ = poses[i]
                    for j in order:
                        jx, jy, _ = poses[j]
                        if j != i and abs(jx - x) + abs(jy - y) <= 7:
                            staging.hold(j, poses[j], hold_steps)
                    path = staging.path(i, poses[i], min(cap, 2000))
                    if not path:
                        delay = hold_steps
                if not path and not step.exhausted():
                    path = table.path(i, poses[i], cap)
                    if path and delay and len(path) > 1:
                        path = [poses[i]] * delay + list(path)
                if path:
                    table.add_path(i, path)
                    candidate[i] = (now, path)
                else:
                    failed.append(i)
                    if n >= 60 and index >= n // 2 and len(failed) >= max(10, n // 8):
                        break

            if len(candidate) == n and install_routes(candidate):
                memory["failed"] = ()
                memory["routes"] = candidate
                memory.pop("focus", None)
                return
            if failed:
                first = failed[0]
                index = priority.index(first)
                priority.pop(index)
                priority.insert(0 if index else len(priority), first)
                memory["proposal"] = tuple(priority)
                memory["failed"] = tuple(failed[1:] + failed[:1])
                if stalled >= 7 and not step.exhausted():
                    blocked = next((i for i in failed if distances[i]), first)
                    owners()
                    memory["reopen"] = tuple(failed[:4] + route_contacts(blocked, table))

            score = route_score(candidate)
            if score > best_score:
                best_routes, best_score = candidate, score
        routes = best_routes
    memory["routes"] = routes

    def detour(i, edges):
        current = owners()
        start = poses[i]
        distance = distances[i]
        frontier = [(15 * distance, distance, 0, start)]
        costs = {start: 0}
        parent = {}
        best = start
        best_key = (distance, 0)
        for _ in range(120):
            if not frontier or step.exhausted():
                break
            _, remaining, cost, pose = heappop(frontier)
            if costs[pose] != cost:
                continue
            if (remaining, cost) < best_key:
                best, best_key = pose, (remaining, cost)
            if remaining == 0:
                break
            for target in view.neighbours(i, pose):
                if target == pose:
                    continue
                left = view.dist(i, target)
                if left >= inf:
                    continue
                hits = {current[cell] for cell in cells(i, target) if cell in current}
                hits.discard(i)
                price = 10 + sum(9 if distances[j] == 0 else 5 for j in hits)
                price += 13 * edges.get((pose, target), 0)
                if pose == start:
                    price += max(0, 7 - now + visits[i].get(target, now - 7))
                cost_to_target = cost + price
                if target not in costs or cost_to_target < costs[target]:
                    costs[target] = cost_to_target
                    parent[target] = pose
                    heappush(frontier, (
                        cost_to_target + 15 * left, left, cost_to_target, target
                    ))
        path = [best]
        while path[-1] != start:
            path.append(parent[path[-1]])
        return tuple(reversed(path))[:8]

    def shelter_choices(i, members, corridor, beyond):
        current = owners()
        start = poses[i]
        queue = deque([(start, ())])
        seen = {start}
        choices = []
        outside_hits = {}
        while queue and len(choices) < 48 and not step.exhausted():
            pose, trail = queue.popleft()
            if trail:
                footprint = cells(i, pose)
                price = (
                    4 * len(trail) + 2 * len(footprint & corridor)
                    + 6 * len(footprint & beyond)
                    + 2 * min(5, max(0, view.dist(i, pose) - distances[i]))
                )
                choices.append((price, trail))
            if len(trail) >= 5:
                continue
            for target in view.neighbours(i, pose):
                if target in seen:
                    continue
                seen.add(target)
                hits = {current[cell] for cell in cells(i, target) if cell in current}
                outside = hits - members
                if outside:
                    for j in outside:
                        outside_hits[j] = outside_hits.get(j, 0) + 5 - len(trail)
                else:
                    queue.append((target, trail + (target,)))
        choices.sort(key=lambda item: item[0])
        return choices, outside_hits

    def reserve_shelter(table, i, choices, horizon):
        for _, trail in choices[:22]:
            if step.exhausted():
                return None
            for delay in range(min(3, horizon - len(trail) + 1)):
                path = (poses[i],) * (delay + 1) + trail
                if not all(table.step_ok(i, a, b, t)
                           for t, (a, b) in enumerate(zip(path, path[1:]))):
                    continue
                end = path[-1]
                if all(table.step_ok(i, end, end, t)
                       for t in range(len(path) - 1, horizon)):
                    table.add_path(i, list(path))
                    return path
        return None

    def make_maneuver(lead, reference):
        current = owners()
        entry = {}
        ends = []
        for t, pose in enumerate(reference[1:], 1):
            hits = {current[c] for c in cells(lead, pose) if c in current}
            hits.discard(lead)
            if len(entry.keys() | hits) > 8:
                break
            for j in hits:
                entry.setdefault(j, t)
            if entry and view.dist(lead, pose) < distances[lead]:
                ends.append(t)
        if not ends:
            return None

        recruited = set()
        for attempt, end in enumerate((ends[-1], ends[-1], ends[(len(ends) - 1) // 2])):
            if step.exhausted():
                break
            members = {lead} | recruited | {j for j in entry if entry[j] <= end}
            prefix = reference[:end + 1]
            corridor = set().union(*(cells(lead, p) for p in prefix[1:]))
            beyond = set()
            frontier = prefix[-1]
            for target in reference[end + 1:end + 3]:
                beyond.update(cells(lead, target))
            if not beyond:
                exits = [
                    p for p in view.neighbours(lead, frontier)
                    if view.dist(lead, p) < view.dist(lead, frontier)
                ]
                if exits:
                    beyond.update(cells(lead, min(exits)))

            lead_path = (prefix[0],) * (2 + (attempt == 2)) + prefix
            horizon = len(lead_path) - 1
            table = toolbox.new_table()
            table.add_path(lead, list(lead_path))
            for j in order:
                if j not in members:
                    table.add_path(j, [poses[j]])
            paths = {lead: lead_path}
            shelters = sorted(members - {lead}, key=lambda j: (
                -entry.get(j, end + 1) if attempt == 1 else entry.get(j, end + 1),
                -areas[j],
                position[j],
            ))
            outside = {}
            for j in shelters:
                choices, outside = shelter_choices(j, members, corridor, beyond)
                path = reserve_shelter(table, j, choices, horizon)
                if path is None:
                    break
                paths[j] = path

            if len(paths) == len(members):
                first_move = min(t for path in paths.values()
                                 for t in range(1, len(path)) if path[t] != path[0])
                trim = first_move - 1
                paths = {j: path[min(trim, len(path) - 1):] for j, path in paths.items()}
                fence = set()
                for j, path in paths.items():
                    for p in path:
                        fence.update(cells(j, p))
                return now, paths, fence, horizon - trim

            extras = sorted(outside, key=lambda j: (-outside[j], areas[j], position[j]))
            recruited.update(extras[:min(2, max(0, 11 - len(members)))])
        return None

    line = ()
    corridor = {}
    if phase is not None and fence is None and not step.exhausted():
        _, until, edges, old_line = phase
        source = poses[focus]
        if len(old_line) > 1:
            if source == old_line[1]:
                line = old_line[1:]
            elif source == old_line[0]:
                edge = (old_line[0], old_line[1])
                edges[edge] = min(5, edges.get(edge, 0) + 1)

        if focus in routes:
            start, path = routes[focus]
            age = now - start
            if (age + 1 < len(path) and path[age + 1] != source
                    and edges.get((source, path[age + 1]), 0) < 2):
                end = age + 1
                while end < min(age + 8, len(path)) and path[end] != path[end - 1]:
                    end += 1
                line = tuple(path[age:end])
        if len(line) <= 1:
            line = detour(focus, edges)
        memory["focus"] = (focus, until, edges, line)

        if len(line) > 1:
            failures = edges.get((source, line[1]), 0)
            if (
                now >= memory.get("next_maneuver", 0)
                and (failures or (repeated and stalled >= 13) or stalled >= 23)
                and not step.exhausted()
            ):
                memory["next_maneuver"] = now + 4
                maneuver = make_maneuver(focus, line)
                if maneuver is not None:
                    fence = use_maneuver(maneuver)
                    if fence is not None:
                        memory["maneuver"] = maneuver
                        memory.pop("focus", None)
            if fence is None:
                own = cells(focus, source)
                for weight, p in zip((5, 4, 3, 2, 1), line[1:]):
                    for cell in cells(focus, p) - own:
                        corridor[cell] = max(weight, corridor.get(cell, 0))

    focus_target = line[1] if len(line) > 1 and fence is None else None
    hints = {}
    ahead = {}
    covered = sum(0 < distances[i] < inf for i in routes)
    coordinated = covered > 0 and 3 * covered >= 2 * len(active)
    for i, (start, path) in routes.items():
        k = now - start + 1
        if k >= len(path):
            continue
        if path[k] != poses[i]:
            hints[i] = path[k]
            if k + 1 < len(path):
                ahead[i] = path[k + 1]
        elif coordinated or stalled < 5:
            if any(p != path[k] for p in path[k + 1:k + 4]):
                hints[i] = path[k]

    requests = {
        i: request for i, request in memory.get("requests", {}).items()
        if request[3] >= now and poses[request[0]] == request[1]
    }
    memory["requests"] = requests
    intended = {request[0]: request[2] for request in requests.values()}
    request_limit = max(6, min(20, n // 4))
    yielded = memory["yielded"]
    base = {}
    rankings = {}
    shadows = {}
    rectangles = {}
    loads = {}

    def bounds(i, pose):
        key = (i, pose)
        if key not in rectangles:
            xs, ys = zip(*cells(i, pose))
            rectangles[key] = (min(xs), min(ys), max(xs), max(ys))
        return rectangles[key]

    def clearance(rect, other):
        x0, y0, x1, y1 = rect
        a0, b0, a1, b1 = other
        horizontal = min(x1 - a0 + 1, a1 - x0 + 1)
        vertical = min(y1 - b0 + 1, b1 - y0 + 1)
        if horizontal <= 0 or vertical <= 0:
            return 0
        return 12 * (horizontal + vertical) + 14 * min(horizontal, vertical)

    def request_room(i, target, blockers):
        changed = False
        for j in blockers:
            old = requests.get(j)
            if old is None and len(requests) >= request_limit:
                continue
            if old is not None and old[0] != i and i != focus:
                if old[0] == focus or position[old[0]] < position[i]:
                    continue
            requests[j] = (i, poses[i], target, now + 4)
            changed = True
        if changed:
            intended[i] = target
            rankings.clear()

    def options(i):
        if i not in base:
            raw = step.options(i)
            base[i] = tuple(
                raw[k] for k in step.rank(i, raw)
                if fence is None or not cells(i, raw[k]["pose"]) & fence
            )
        return base[i]

    def corridor_load(i, pose):
        key = (i, pose)
        if key not in loads:
            loads[key] = sum(corridor.get(cell, 0) for cell in cells(i, pose))
        return loads[key]

    window = 12 if repeated and stalled >= 4 else 8

    def ranked(i, inherited, dx=0, dy=0, shadow=None):
        key = (i, inherited, dx, dy, shadow)
        if key in rankings:
            return rankings[key]
        age = now - improved[i]
        explore = min(3, max(0, (age - 2) // 3) + (stalled >= 8))
        distance = distances[i]
        hint = hints.get(i)
        request = requests.get(i)
        request_rect = bounds(request[0], request[2]) if request is not None else None
        vacated = yielded.get(i)
        x, y, _ = poses[i]
        use_corridor = bool(corridor) and i != focus
        old_load = corridor_load(i, poses[i]) if use_corridor else 0

        def preference(option):
            p = option["pose"]
            delta = min(inf, option["dist"]) - distance
            score = (12 - 2 * explore) * delta + 2 * option["blockers"]
            if option["wait"]:
                score += 3 + 2 * explore
                if distance == 0 and request is None and hint is None:
                    score -= 28
            else:
                last = visits[i].get(p, now - window)
                score += explore * max(0, window - (now - last)) // 2
                if p == previous[i]:
                    score += 3
                if vacated is not None and p == vacated[0] and now < vacated[1]:
                    score += 2 * (vacated[1] - now)
                if inherited and (dx or dy) and p[:2] == (x + dx, y + dy):
                    score -= 6 if old_load else 4

            if request_rect is not None:
                score += clearance(bounds(i, p), request_rect)
            if shadow is not None:
                score += 2 * len(cells(i, p) & shadow)
            if use_corridor:
                score += (4 if old_load else 2) * min(16, corridor_load(i, p))
            if request is None and p == hint:
                if option["wait"]:
                    score -= 20 if coordinated else 8
                else:
                    score -= 23 if coordinated else 18
            if p == intended.get(i):
                score -= 5
            return i == focus and focus_target is not None and p != focus_target, score

        eligible = (option for option in options(i) if not inherited or not option["wait"])
        rankings[key] = sorted(eligible, key=preference)
        return rankings[key]

    def inherit(i, target, blockers):
        x, y, heading = target
        dx = x - poses[i][0]
        dy = y - poses[i][1]
        key = (i, target)
        if key not in shadows:
            next_pose = ahead.get(i) if target == hints.get(i) else None
            if i == focus and target == focus_target and len(line) > 2:
                next_pose = line[2]
            if next_pose is None and (dx or dy):
                straight = (x + dx, y + dy, heading)
                if view.fits(i, straight):
                    next_pose = straight
            shadows[key] = None if next_pose is None else cells(i, next_pose)
        blockers = sorted(blockers, key=lambda j: (len(options(j)), -areas[j], position[j]))
        return tuple((j, dx, dy, shadows[key]) for j in blockers)

    work = min(2400, 100 + 10 * n)
    effort = 0

    def resolve(pending, depth):
        nonlocal work, effort
        index = 0
        while index < len(pending) and step.assigned(pending[index][0]) is not None:
            index += 1
        if index == len(pending):
            return True
        if depth >= 160 or work <= 0 or effort <= 0 or step.exhausted():
            return False

        i, dx, dy, shadow = pending[index]
        tail = pending[index + 1:]
        for option in ranked(i, True, dx, dy, shadow):
            if work <= 0 or effort <= 0 or step.exhausted():
                return False
            work -= 1
            effort -= 1
            target = option["pose"]
            ok, blockers = step.check(i, target)
            if not ok or (blockers and step.exhausted()):
                continue
            mark = step.mark()
            step.assign(i, target)
            added = inherit(i, target, blockers) if blockers else ()
            if resolve(added + tail, depth + 1):
                yielded[i] = (poses[i], now + 4)
                return True
            step.undo(mark)
        return False

    if fixed:
        pending = ()
        for i, target in fixed.items():
            blockers = step.blockers_of(i)
            if blockers:
                pending += inherit(i, target, blockers)
        mark = step.mark()
        effort = min(work, max(100, 6 * len(pending) + 40))
        if not resolve(pending, 0):
            step.undo(mark)
            return

    roots = order
    if focus_target is not None:
        roots = (focus,) + tuple(i for i in order if i != focus)
    extra_effort = 3 * min(stalled, 12) if repeated else 0
    for i in roots:
        if step.assigned(i) is not None:
            continue
        blocked = None
        for option in ranked(i, False):
            target = option["pose"]
            ok, blockers = step.check(i, target)
            if blocked is None and not option["wait"] and (
                option["dist"] <= distances[i] or target == hints.get(i)
                or (i == focus and target == focus_target) or i in requests
            ):
                if ok and blockers:
                    blocked = (target, tuple(blockers))
                elif not ok and stalled >= 4:
                    occupancy = []
                    footprint = cells(i, target)
                    for j in option["blocker_ids"]:
                        assigned = step.assigned(j)
                        if j != i and assigned is not None and cells(j, assigned) & footprint:
                            occupancy.append(j)
                    if occupancy:
                        blocked = (target, occupancy)

            if not ok or (blockers and (work <= 0 or step.exhausted())):
                continue
            mark = step.mark()
            step.assign(i, target)
            bonus = 40 if i == focus and target == focus_target else 0
            effort = min(
                120 + extra_effort + bonus,
                18 + n // 3 + 5 * len(blockers) + extra_effort + bonus,
            )
            if not blockers or resolve(inherit(i, target, blockers), 0):
                if option["wait"] and blocked is not None:
                    request_room(i, *blocked)
                break
            step.undo(mark)
        else:
            if blocked is not None:
                request_room(i, *blocked)
