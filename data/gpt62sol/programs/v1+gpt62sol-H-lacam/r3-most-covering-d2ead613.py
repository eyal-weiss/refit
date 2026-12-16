import math
import random


memory = {
    "calls": 0,
    "attempts": 0,
    "searches": 0,
    "next_plan": 0,
    "frontier": None,
    "planned": {},
    "schedule": {},
    "hints": {},
    "uses": {},
}


def generate(order, step, view):
    if not order:
        return

    n = step.n_agents
    ids = range(n)
    fixed = tuple(sorted(step.constrained()))
    schedule = memory["schedule"]
    memory["calls"] += 1

    if "areas" not in memory:
        memory["areas"] = tuple(agent["area"] for agent in view.agents)
    areas = memory["areas"]
    search_budget = min(3300, max(550, 55 * n))

    def replay(destination):
        if any(step.assigned(i) != destination[i] for i in fixed):
            return False

        mark = step.mark()
        pending = [j for i in fixed for j in step.blockers_of(i)]
        roots = iter(order)
        while True:
            pushed = bool(pending)
            i = pending.pop() if pushed else next(roots, None)
            if i is None:
                return True
            if step.assigned(i) is not None:
                continue
            if pushed and step.exhausted():
                break
            pose = destination[i]
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                break
            step.assign(i, pose)
            pending.extend(blockers)
        step.undo(mark)
        return False

    def coordinate(start, attempt):
        distances = [view.dist(i, start[i]) for i in ids]
        base_cost = sum(distances)
        if base_cost > 16000 or any(d >= view.INF for d in distances):
            return None

        budget = min(300, 5 * n + 60, search_budget - memory["searches"])
        if budget < min(n, 8):
            return None
        searches = 0
        cap = min(
            7200,
            max(1500, 4 * view.width * view.height + 450 * min(attempt, 5)),
        )
        toolbox = view.toolbox
        seed = attempt
        for x, y, h in start:
            seed = (1000003 * seed + 4 * (x * view.height + y) + h + 1)
            seed &= 0xFFFFFFFFFFFFFFFF
        rng = random.Random(seed)

        footprints = [{} for i in ids]
        solo_routes = [None] * n
        radii = []
        goal_headings = []
        for i, agent in enumerate(view.agents):
            px, py = agent["pivot"]
            dx = max(abs(px), abs(agent["length"] - px))
            dy = max(abs(py), abs(agent["width"] - py))
            radii.append(math.ceil(math.hypot(dx, dy)) + 1)
            gx, gy, gh = agent["goal"]
            goal_headings.append(
                sum(view.fits(i, (gx, gy, h)) for h in range(4))
                if gh is None else 1
            )

        def footprint(i, pose):
            cache = footprints[i]
            if pose not in cache:
                xs, ys = zip(*view.cells(i, pose))
                cache[pose] = (min(xs), max(xs), min(ys), max(ys))
            return cache[pose]

        def union(a, b):
            return min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])

        def disjoint(a, b):
            return a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]

        def record(i, path):
            path = tuple(path)
            boxes = []
            previous = envelope = footprint(i, path[0])
            for a, b in zip(path, path[1:]):
                following = footprint(i, b)
                box = union(previous, following)
                if a[2] != b[2]:
                    x, y, _ = a
                    r = radii[i]
                    box = union(box, (x - r, x + r, y - r, y + r))
                boxes.append(box)
                envelope = union(envelope, box)
                previous = following
            boxes.append(previous)
            return path, boxes, envelope

        def solo(i):
            if solo_routes[i] is not None:
                return solo_routes[i]
            pose = start[i]
            path = [pose]
            heading = (i + attempt) % 4
            sign = 1 if (i + attempt) % 2 else -1
            for distance in range(distances[i] - 1, -1, -1):
                candidates = [
                    p for p in view.neighbours(i, pose) if view.dist(i, p) == distance
                ]
                if not candidates:
                    return None
                pose = min(
                    candidates,
                    key=lambda p: (
                        p[2] != pose[2], (p[2] - heading) % 4, sign * p[0], sign * p[1]
                    ),
                )
                path.append(pose)
            solo_routes[i] = record(i, path)
            return solo_routes[i]

        def find_conflicts(routes, missed):
            # All pairs outside this set were admitted to the same reservations.
            conflicts = {}
            missed_set = set(missed)
            for i in missed:
                path, boxes, envelope = routes[i]
                candidates = [
                    j for j in ids
                    if i != j and (j > i or j not in missed_set)
                    and not disjoint(envelope, routes[j][2])
                ]
                if not candidates:
                    continue
                table = toolbox.new_table()
                table.add_path(i, path)
                end = len(path) - 1
                for j in candidates:
                    other, other_boxes, _ = routes[j]
                    other_end = len(other) - 1
                    for t in range(max(end, other_end) + 1):
                        a, b = min(t, end), min(t, other_end)
                        if not disjoint(boxes[a], other_boxes[b]) and not table.step_ok(
                            j, other[b], other[min(b + 1, other_end)], t
                        ):
                            conflicts[min(i, j), max(i, j)] = t
                            break
            return conflicts

        def build(base, selected, hold):
            nonlocal searches
            routes = base.copy()
            selected_set = set(selected)
            accepted = {i for i in ids if i not in selected_set}
            missed = []
            table = None
            if not hold:
                table = toolbox.new_table()
                for i in ids:
                    if i in accepted:
                        table.add_path(i, routes[i][0])

            for i in selected:
                path = None
                if searches < budget and not step.exhausted():
                    if hold:
                        table = toolbox.new_table()
                        for j in ids:
                            if j in accepted:
                                table.add_path(j, routes[j][0])
                            elif j != i:
                                table.hold(j, start[j], hold)
                    searches += 1
                    memory["searches"] += 1
                    path = table.path(i, start[i], cap)
                if path is None:
                    missed.append(i)
                    if routes[i] is None:
                        routes[i] = solo(i)
                        if routes[i] is None:
                            return None, missed
                else:
                    routes[i] = record(i, path)
                    accepted.add(i)
                    if not hold:
                        table.add_path(i, routes[i][0])
            return routes, missed

        def horizon(routes):
            return max(len(route[0]) for route in routes) - 1

        best_prefix = None
        best_prefix_key = None
        best_steps = 0
        guide_routes = None
        guide_key = None

        def consider(routes, conflicts, use_as_guide=True):
            nonlocal best_prefix, best_prefix_key, best_steps, guide_routes, guide_key
            first = min(conflicts.values()) if conflicts else horizon(routes)
            key = (len(conflicts), -first, sum(len(route[0]) for route in routes))
            if use_as_guide and (guide_key is None or key < guide_key):
                guide_routes, guide_key = routes, key

            steps = min(32, first)
            if steps:
                gain = base_cost - sum(
                    view.dist(i, path[min(steps, len(path) - 1)])
                    for i, (path, _, _) in enumerate(routes)
                )
                prefix_key = (gain + min(steps, 12), gain, steps, -len(conflicts))
                if best_prefix_key is None or prefix_key > best_prefix_key:
                    best_prefix, best_steps, best_prefix_key = routes, steps, prefix_key
            return key

        hot = set()
        for phase in range(3):
            if searches + min(n, 8) > budget or step.exhausted():
                break
            selected = sorted(
                ids,
                key=lambda i: (
                    i not in hot,
                    distances[i] == 0,
                    -distances[i] - (3 + 2 * phase) * areas[i]
                    + 2 * goal_headings[i] + rng.randrange(8 + 10 * phase),
                    i,
                ),
            )
            routes, missed = build([None] * n, selected, 2 + (phase + attempt - 1) % 3)
            if routes is None:
                break
            conflicts = find_conflicts(routes, missed)
            if not conflicts:
                return routes, horizon(routes), True
            key = consider(routes, conflicts)
            champion = (routes, conflicts, key)
            hot = set(missed)

            if min(conflicts.values()) < 8:
                parked = routes.copy()
                for i in missed:
                    parked[i] = record(i, (start[i],))
                consider(parked, find_conflicts(parked, missed), False)

            for round_index in range(10):
                if searches >= budget or step.exhausted():
                    break
                a, b = min(
                    conflicts,
                    key=lambda pair: (conflicts[pair] - rng.randrange(8), pair),
                )
                if (round_index + phase + attempt) % 2:
                    a, b = b, a

                degree = [0] * n
                for i, j in conflicts:
                    degree[i] += 1
                    degree[j] += 1

                # Cover every conflicting pair so the retained routes are consistent.
                removed = {a}
                if round_index % 3 != 0:
                    removed.add(b)
                for i, j in sorted(conflicts, key=conflicts.get):
                    if i not in removed and j not in removed:
                        removed.add(i if degree[i] + rng.randrange(3) >= degree[j] else j)

                extra = (0, 2, 4, 1, 6)[round_index % 5]
                if extra:
                    path = routes[a][0]
                    last = len(path) - 1
                    collision = min(conflicts.get((min(a, b), max(a, b)), last), last)
                    samples = (0, collision, (last + collision) // 2, last)

                    def proximity(i):
                        other = routes[i][0]
                        end = other[-1]
                        score = view.width + view.height
                        for t in samples:
                            x, y, _ = path[t]
                            near = other[min(t, len(other) - 1)]
                            score = min(
                                score,
                                abs(x - near[0]) + abs(y - near[1]),
                                abs(x - end[0]) + abs(y - end[1]),
                            )
                        return score + rng.randrange(5), i

                    nearby = sorted((i for i in ids if i not in removed), key=proximity)
                    removed.update(nearby[:extra])

                selected = sorted(
                    removed,
                    key=lambda i: (i != a, -degree[i], -areas[i], -distances[i], i),
                )
                trial, missed = build(routes, selected, 0)
                trial_conflicts = find_conflicts(trial, missed)
                if not trial_conflicts:
                    return trial, horizon(trial), True

                hot = set(missed) | {a}
                trial_key = consider(trial, trial_conflicts)
                if trial_key < champion[2]:
                    champion = trial, trial_conflicts, trial_key
                if trial_key <= key or (
                    round_index % 4 == 3 and len(trial_conflicts) <= len(conflicts) + 2
                ):
                    routes, conflicts, key = trial, trial_conflicts, trial_key
                if round_index == 6:
                    routes, conflicts, key = champion

        if best_prefix is not None:
            return best_prefix, best_steps, False
        if guide_routes is not None:
            return guide_routes, 0, False
        return None

    can_plan = (
        not fixed and not step.exhausted() and memory["attempts"] < 18
        and memory["searches"] + min(n, 8) <= search_budget
    )
    current = destination = None
    if schedule or can_plan:
        current = tuple(step.pose(i) for i in ids)
        destination = schedule.get(current)
        if destination is not None:
            if replay(destination):
                return
            if not fixed and not step.exhausted():
                schedule.pop(current, None)

    if (
        can_plan and not step.exhausted()
        and memory["planned"].get(current, 0) < 2
        and (memory["calls"] >= memory["next_plan"] or current == memory["frontier"])
    ):
        memory["planned"][current] = memory["planned"].get(current, 0) + 1
        memory["attempts"] += 1
        attempt = memory["attempts"]
        memory["next_plan"] = memory["calls"] + min(650, 90 + 55 * attempt)
        memory["frontier"] = None
        result = coordinate(current, attempt)
        if result is not None:
            routes, steps, complete = result
            paths = [route[0] for route in routes]
            hints = {}
            for i, path in enumerate(paths):
                for a, b in zip(path, path[1:]):
                    if a != b:
                        hints.setdefault((i, a), b)
            memory["hints"] = hints

            if complete or len(schedule) + steps > 4096:
                schedule.clear()
            here = current
            moved = False
            for t in range(1, steps + 1):
                following = tuple(path[min(t, len(path) - 1)] for path in paths)
                if following != here:
                    schedule[here] = following
                    here = following
                    moved = True
            if moved:
                schedule.pop(here, None)
                if not complete and here != current:
                    memory["frontier"] = here
                destination = schedule.get(current)
                if destination is not None and replay(destination):
                    return

    hints = memory["hints"]
    uses = memory["uses"]
    choices = {}

    def ordered_blockers(blockers):
        return tuple(sorted(blockers, key=lambda i: (-areas[i], i)))

    def ranked_options(i, pushed):
        key = i, pushed
        if key in choices:
            return choices[key]

        here = step.pose(i)
        distance = view.dist(i, here)
        options = step.options(i)
        counts = uses.get((i, here), {})
        guide = hints.get((i, here))
        planned = destination[i] if destination is not None else None

        def score(k):
            option = options[k]
            pose = option["pose"]
            delta = max(-3, min(3, option["dist"] - distance))
            cost = 12 * delta + (5 if pushed else 3) * min(4, option["blockers"])
            if option["wait"] and distance == 0:
                cost -= 7
            else:
                cost += 4 if option["wait"] else int(option["turn"])
                cost += min(9, 3 * counts.get(pose, 0))
            if pose == planned:
                cost -= 18
            elif pose == guide:
                cost -= 8
            return cost

        ranked = []
        for k in sorted(step.rank(i, options), key=score):
            option = options[k]
            if pushed and option["wait"]:
                continue
            pose = option["pose"]
            clear = (
                not pushed and option["turn"]
                and (option["dist"] < distance or pose == guide or pose == planned)
            )
            ranked.append((pose, clear))
        choices[key] = ranked
        return ranked

    def push(pending, pushed, depth):
        while pending and step.assigned(pending[0]) is not None:
            pending = pending[1:]
        if not pending:
            return True
        if pushed and (depth >= 64 or step.exhausted()):
            return False

        i, rest = pending[0], pending[1:]
        for pose, can_clear in ranked_options(i, pushed):
            if pushed and step.exhausted():
                break
            ok, blockers = step.check(i, pose)
            if ok:
                if blockers and step.exhausted():
                    continue
                mark = step.mark()
                step.assign(i, pose)
            else:
                if not can_clear or step.exhausted() or step.sweepers(i, pose) is None:
                    continue
                wait_ok, wait_blockers = step.check(i, step.pose(i))
                if not wait_ok or wait_blockers or step.exhausted():
                    continue
                mark = step.mark()
                blockers = step.clear(i, pose)

            if blockers is not None and push(ordered_blockers(blockers) + rest, True, depth + 1):
                return True
            step.undo(mark)
        return False

    forced = {j for i in fixed for j in step.blockers_of(i)}
    if forced and not push(ordered_blockers(forced), True, 0):
        return
    for i in order:
        if step.assigned(i) is None and not push((i,), False, 0):
            return

    if len(uses) > 24000:
        uses.clear()
    for i in order:
        pose, here = step.assigned(i), step.pose(i)
        if pose is not None and (pose != here or view.dist(i, here) != 0):
            counts = uses.setdefault((i, here), {})
            counts[pose] = min(4, counts.get(pose, 0) + 1)
