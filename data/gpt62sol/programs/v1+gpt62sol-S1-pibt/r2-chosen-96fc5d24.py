import random
from collections import deque


memory = {}
layout_cache = {}


def generate(order, step, view) -> None:
    order = tuple(order)
    n = step.n_agents
    now = step.time
    current = tuple(step.pose(i) for i in range(n))
    constrained = tuple(step.constrained())
    required = tuple(dict.fromkeys(
        j for i in constrained for j in step.blockers_of(i)
    ))
    tb = view.toolbox

    observation = (now, current)
    previous = memory.get("observation")
    if previous is not None and (
        now < previous[0] or (now == previous[0] and current != previous[1])
    ):
        memory.clear()
        previous = None

    advanced = previous != observation
    history = memory.setdefault("history", deque(maxlen=16))
    idle = memory.setdefault("idle", [0] * n)
    if advanced:
        if previous is not None:
            for i in order:
                idle[i] = idle[i] + 1 if current[i] == previous[1][i] else 0
        history.append(current)
    memory["observation"] = observation

    def at(path, t):
        return path[min(t, len(path) - 1)]

    def install(targets):
        if any(targets.get(i) != step.assigned(i) for i in constrained):
            return False
        start = step.mark()
        pending = [(i, False) for i in reversed(order) if i in targets]
        pending.extend((i, True) for i in reversed(required))
        while pending:
            i, pushed = pending.pop()
            if step.assigned(i) is not None:
                continue
            pose = targets.get(i)
            if pose is None or (pushed and (pose == current[i] or step.exhausted())):
                step.undo(start)
                return False
            ok, blockers = step.check(i, pose)
            if not ok or (blockers and step.exhausted()):
                step.undo(start)
                return False
            step.assign(i, pose)
            pending.extend((j, True) for j in reversed(tuple(blockers)))
        return True

    complete = memory.get("complete")
    if complete is not None:
        origin, paths = complete
        offset = now - origin
        if offset >= 0 and all(current[i] == at(paths[i], offset) for i in order):
            if install({i: at(paths[i], offset + 1) for i in order}):
                return
        memory.pop("complete", None)

    distances = tuple(view.dist(i, current[i]) for i in range(n))
    total = sum(distances)
    if total == 0 and not constrained:
        return
    active = tuple(i for i in order if 0 < distances[i] < view.INF)
    areas = tuple(a["area"] for a in view.agents)
    ranks = {i: rank for rank, i in enumerate(order)}
    recent = tuple(history)[:-1]
    repeats = recent.count(current)
    done = distances.count(0)
    best_total, best_done, progress_time = memory.get("progress", (total, done, now))
    if total < best_total or done > best_done:
        progress_time = now
    memory["progress"] = (min(best_total, total), max(best_done, done), progress_time)
    quiet = now - progress_time
    personal_best, improved = memory.setdefault(
        "individual_progress", (list(distances), [now] * n)
    )
    for i in active:
        if distances[i] < personal_best[i]:
            personal_best[i] = distances[i]
            improved[i] = now
    for i in order:
        if distances[i] == 0:
            personal_best[i] = 0
            improved[i] = now

    if "translate" not in layout_cache:
        layout_cache["translate"] = all(a["motion"] == "translate4" for a in view.agents)
    translate = layout_cache["translate"]

    def parking_order():
        if n < 64 or not translate:
            return None
        starts = [a["start"] for a in view.agents]
        goals = []
        for i, agent in enumerate(view.agents):
            x, y, heading = agent["goal"]
            h = starts[i][2]
            if heading is not None and heading != h:
                return None
            goals.append((x, y, h))

        net = [sum(g[k] - s[k] for s, g in zip(starts, goals)) for k in (0, 1)]
        axis = max((0, 1), key=lambda k: abs(net[k]))
        direction = 1 if net[axis] >= 0 else -1
        source = sorted(direction * p[axis] for p in starts)[n // 2]
        destination = sorted(direction * p[axis] for p in goals)[n // 2]
        forward = sum(direction * (g[axis] - s[axis]) > 0 for s, g in zip(starts, goals))
        if destination - source < 6 or 4 * forward < 3 * n:
            return None
        gate = (source + destination) // 2

        occupied = set()
        footprints = []
        profiles = []
        representatives = {}
        for i, pose in enumerate(goals):
            x, y, h = pose
            footprint = view.cells(i, pose)
            if not occupied.isdisjoint(footprint):
                return None
            occupied.update(footprint)
            footprints.append(footprint)
            shape = tuple(sorted((a - x, b - y) for a, b in footprint))
            profiles.append(shape)
            representatives.setdefault(shape, (i, h))
        if len(representatives) * view.width * view.height > 18000:
            return None

        moves = ((1, 0), (0, 1), (-1, 0), (0, -1))

        def flood(counts, reachable, seeds):
            queue = deque()
            for p in seeds:
                if p not in reachable:
                    reachable.add(p)
                    queue.append(p)
            while queue:
                x, y = queue.popleft()
                for dx, dy in moves:
                    p = (x + dx, y + dy)
                    if p not in reachable and counts.get(p) == 0:
                        reachable.add(p)
                        queue.append(p)

        coverage = {}
        reached = {}
        for shape, (i, h) in representatives.items():
            counts = {}
            for y in range(view.height):
                for x in range(view.width):
                    if view.fits(i, (x, y, h)):
                        counts[x, y] = sum((x + dx, y + dy) in occupied for dx, dy in shape)
            reachable = set()
            flood(counts, reachable, (
                p for p, count in counts.items() if count == 0 and direction * p[axis] <= gate
            ))
            coverage[shape] = counts
            reached[shape] = reachable

        own_overlap = []
        for i, footprint in enumerate(footprints):
            overlaps = {}
            for x, y in footprint:
                for dx, dy in profiles[i]:
                    p = (x - dx, y - dy)
                    overlaps[p] = overlaps.get(p, 0) + 1
            own_overlap.append(overlaps)

        def can_leave(i):
            counts = coverage[profiles[i]]
            reachable = reached[profiles[i]]
            own = own_overlap[i]
            queue = [goals[i][:2]]
            seen = set(queue)
            for x, y in queue:
                if direction * (x, y)[axis] <= gate:
                    return True
                for dx, dy in moves:
                    p = (x + dx, y + dy)
                    if p in reachable:
                        return True
                    if p not in seen and p in own and counts.get(p) == own[p]:
                        seen.add(p)
                        queue.append(p)
            return False

        levels = [0] * n
        remaining = list(range(n))
        level = 0
        while remaining:
            level += 1
            batch = [i for i in remaining if can_leave(i)]
            if not batch:
                batch = [min(remaining, key=lambda i: direction * goals[i][axis])]
            for i in batch:
                levels[i] = level
            remaining = [i for i in remaining if levels[i] == 0]

            for shape, counts in coverage.items():
                opened = []
                for i in batch:
                    for x, y in footprints[i]:
                        for dx, dy in shape:
                            p = (x - dx, y - dy)
                            if p in counts:
                                counts[p] -= 1
                                if counts[p] == 0:
                                    opened.append(p)
                reachable = reached[shape]
                flood(counts, reachable, (
                    (x, y) for x, y in opened
                    if direction * (x, y)[axis] <= gate
                    or any((x + dx, y + dy) in reachable for dx, dy in moves)
                ))
        return levels, axis, direction, gate

    dense = None
    if active and not constrained:
        if "parking_order" not in layout_cache:
            layout_cache["parking_order"] = parking_order()
        dense = layout_cache["parking_order"]

    parked = set()
    releasing = False
    if dense is not None:
        levels, axis, direction, gate = dense
        releasing = quiet >= 18 and (quiet - 18) % 29 < 8
        if not releasing:
            frontier = max(levels[i] for i in active)
            parked = {i for i in order if distances[i] == 0 and levels[i] >= frontier}
    parking_key = tuple((i, current[i]) for i in range(n) if i in parked)

    def parking_table():
        saved = memory.get("parking_table")
        if saved is not None and saved[0] == parking_key:
            return saved[1]
        table = tb.new_table()
        for i, pose in parking_key:
            table.add_path(i, [pose])
        memory["parking_table"] = (parking_key, table)
        return table

    cell_cache = {}
    option_cache = {}

    def cells(i, pose):
        key = (i, pose)
        if key not in cell_cache:
            cell_cache[key] = tuple(view.cells(i, pose))
        return cell_cache[key]

    def ranked(i):
        if i not in option_cache:
            opts = step.options(i)
            option_cache[i] = tuple(opts[k] for k in step.rank(i, opts))
        return option_cache[i]

    def follow(episode):
        origin, paths, footprints = episode
        offset = now - origin
        if constrained or not 0 <= offset < len(footprints):
            return None
        if any(current[i] != at(path, offset) for i, path in paths.items()):
            return None
        protected = footprints[offset]
        if any(
            not protected.isdisjoint(cells(i, current[i]))
            for i in order if i not in paths
        ):
            return None
        if not install({i: at(path, offset + 1) for i, path in paths.items()}):
            return None
        return protected

    protected = None
    episode = memory.get("episode")
    if episode is not None:
        protected = follow(episode)
        if protected is None:
            memory.pop("episode", None)

    if (
        protected is None and active and not constrained and not step.exhausted()
        and (dense is None or len(active) <= 22)
        and now >= memory.get("full_retry", 0)
    ):
        memory["full_retry"] = now + (5 if n <= 20 else 9)
        base = tuple(sorted(order, key=lambda i: (
            distances[i] == 0, -levels[i] if dense is not None else 0
        )))
        promoted = memory.get("promoted")
        priority = base if promoted is None else (
            (promoted,) + tuple(i for i in base if i != promoted)
        )
        seed = now + n
        for x, y, h in current:
            seed = (1000003 * seed + 31 * x + 131 * y + h) & 0xFFFFFFFFFFFFFFFF
        rng = random.Random(seed)
        tried = set()
        best_plan = partial = None
        best_delay = float("inf")
        best_coverage = (-1, -1, 0)

        for attempt in range(4 if n <= 12 else 2):
            if step.exhausted():
                break
            if priority in tried:
                shuffled = list(base)
                rng.shuffle(shuffled)
                shuffled.sort(key=lambda i: distances[i] == 0)
                priority = tuple(shuffled)
                if priority in tried:
                    continue
            tried.add(priority)
            table = tb.new_table()
            paths = {}
            routed_active = delay = 0
            for i in priority:
                d = distances[i]
                cap = min(4400, max(600, 240 + 32 * (d + n)))
                path = table.path(i, current[i], cap) if d < view.INF else None
                if not path:
                    promoted = i
                    memory["promoted"] = i
                    break
                table.add_path(i, path)
                paths[i] = path
                routed_active += d > 0
                delay += len(path) - 1 - d
            else:
                if delay < best_delay:
                    best_plan, best_delay = paths, delay
                if delay <= 1:
                    break
                promoted = max(base, key=lambda i: len(paths[i]) - 1 - distances[i])
            coverage = (routed_active, len(paths), -delay)
            if paths and coverage > best_coverage:
                partial, best_coverage = paths, coverage
            priority = (promoted,) + tuple(i for i in priority if i != promoted)

        if best_plan is not None:
            if install({i: at(path, 1) for i, path in best_plan.items()}):
                memory["complete"] = (now, best_plan)
                memory.pop("partial", None)
                return
            partial = best_plan
        if partial is not None:
            memory["partial"] = (now, partial)

    def plan_episode():
        attempts = memory.setdefault("episode_attempts", [-100] * n)
        candidates = [
            i for i in active
            if now - attempts[i] >= 6
            and (idle[i] >= 3 or now - improved[i] >= 5 or quiet >= 5 or repeats)
        ]
        if not candidates:
            return None

        def lead_key(i):
            pressure = min(
                (o["blockers"] for o in ranked(i) if o["dist"] < distances[i]),
                default=0,
            )
            return (
                pressure == 0, attempts[i], -min(12, idle[i]),
                -levels[i] if dense is not None else 0, ranks[i],
            )

        candidates.sort(key=lead_key)
        owners = {cell: i for i in order for cell in cells(i, current[i])}
        group_limit = 12 if n < 48 else 16
        searches = 38 if n < 48 else 42
        best_prefix = None
        best_score = None

        def route(table, i, extra=0):
            nonlocal searches
            d = distances[i]
            if searches <= 0 or step.exhausted() or d >= view.INF:
                return None
            searches -= 1
            return table.path(i, current[i], min(1950, 540 + 22 * d + extra))

        def contacts(i, path, horizon):
            deadlines = {}
            for t in range(1, min(horizon, len(path) - 1) + 1):
                if path[t] == path[t - 1]:
                    continue
                for cell in cells(i, path[t]):
                    j = owners.get(cell)
                    if j is not None and j != i:
                        deadlines.setdefault(j, t)
            return deadlines

        def package(paths, end):
            suffix = set()
            footprints = [None] * end
            for t in range(end, 0, -1):
                for i, path in paths.items():
                    suffix.update(cells(i, at(path, t)))
                footprints[t - 1] = frozenset(suffix)
            return now, paths.copy(), footprints

        def prefer_prefix(lead, paths, horizon, delay, first_contact):
            nonlocal best_prefix, best_score
            end = horizon
            for i, path in paths.items():
                for j, t in contacts(i, path, end).items():
                    if j not in paths:
                        end = min(end, t - 1)
            if end <= delay:
                return
            gain = distances[lead] - view.dist(lead, at(paths[lead], end))
            if gain <= 0 or (end < first_contact and (gain < 2 or delay)):
                return
            support = 0
            for i, path in paths.items():
                if i != lead:
                    delta = distances[i] - view.dist(i, at(path, end))
                    support += max(-3, min(3, delta))
            score = ((4 * gain + 0.5 * support) / (end + 2), gain, -len(paths))
            if best_score is None or score > best_score:
                best_prefix = (paths.copy(), end)
                best_score = score

        def seed_table(paths):
            table = tb.new_table()
            for i, pose in parking_key:
                table.add_path(i, [pose])
            for i, path in paths.items():
                table.add_path(i, path)
            return table

        def coordinate(lead, direct, delay, strict):
            crossing = [current[lead]] * delay + list(direct)
            horizon = min(9, len(crossing) + 1)
            demands = contacts(lead, crossing, horizon)
            if not demands:
                return None
            if len(demands) >= group_limit:
                horizon = sorted(demands.values())[group_limit - 1] - 1
                demands = {i: t for i, t in demands.items() if t <= horizon}
            if not demands or view.dist(lead, at(crossing, horizon)) >= distances[lead]:
                return None
            first_contact = min(demands.values())
            lead_path = {lead: crossing}

            if not strict:
                table = seed_table(lead_path)
                paths = lead_path.copy()
                deadlines = demands.copy()
                rejected = set(parked)
                for _ in range(min(7, group_limit - 1)):
                    first = min(deadlines.values(), default=horizon + 1)
                    i = min(
                        (j for j in deadlines if j not in rejected),
                        key=lambda j: (deadlines[j], -areas[j], ranks[j]),
                        default=None,
                    )
                    if i is None or deadlines[i] > first + 1:
                        break
                    path = route(table, i, 80)
                    if not path:
                        rejected.add(i)
                        continue
                    paths[i] = path
                    table.add_path(i, path)
                    del deadlines[i]
                    for j, t in contacts(i, path, horizon).items():
                        if j not in paths and t < deadlines.get(j, horizon + 1):
                            deadlines[j] = t
                    prefer_prefix(lead, paths, horizon, delay, first_contact)
                    if not deadlines:
                        break
                return None

            group = set(demands)
            group.add(lead)
            promoted = None
            retried = set()
            for expansion in range(3):
                if searches <= 0 or step.exhausted():
                    break
                table = seed_table(lead_path)
                for i in order:
                    if i not in group and i not in parked:
                        table.hold(i, current[i], horizon + 1)

                paths = lead_path.copy()
                deadlines = demands.copy()
                pending = group - {lead}
                while pending:
                    i = min(pending, key=lambda j: (
                        j != promoted, deadlines[j], -areas[j], ranks[j]
                    ))
                    path = route(table, i, 90 * expansion)
                    if not path:
                        break
                    pending.remove(i)
                    paths[i] = path
                    table.add_path(i, path)
                    for j, t in contacts(i, path, horizon).items():
                        if j in pending:
                            deadlines[j] = min(deadlines[j], t)
                else:
                    return package(paths, horizon)

                prefer_prefix(lead, paths, horizon, delay, first_contact)
                if expansion == 2 or searches <= 0 or step.exhausted():
                    break
                relaxed = seed_table(paths)
                detour = route(relaxed, i, 150)
                extra = {} if not detour else {
                    j: t for j, t in contacts(i, detour, horizon).items()
                    if j not in group and j not in parked
                }
                room = group_limit - len(group)
                if extra and room:
                    for j in sorted(extra, key=lambda j: (extra[j], ranks[j]))[:room]:
                        group.add(j)
                        demands[j] = extra[j]
                elif i not in retried and len(paths) > 1:
                    promoted = i
                    retried.add(i)
                else:
                    break
            return None

        solo = parking_table()
        for lead in candidates[:2 if dense is not None else 3]:
            if searches <= 0 or step.exhausted():
                break
            attempts[lead] = now
            direct = route(solo, lead)
            if not direct or len(direct) < 2:
                continue
            first = min(contacts(lead, direct, 9).values(), default=10)
            if first == 10:
                continue
            for delay in ((1, 3) if first <= 3 else (0, 2)):
                plan = coordinate(lead, direct, delay, True)
                if plan is not None:
                    return plan
                if searches <= 8 or step.exhausted():
                    break
            if searches > 0 and not step.exhausted():
                coordinate(lead, direct, 0, False)
        if best_prefix is not None:
            return package(*best_prefix)
        return None

    if protected is None and active and translate and not constrained and not step.exhausted():
        if dense is not None and len(active) > 22:
            needs_episode = quiet >= 14 or (quiet >= 8 and repeats >= 2)
        else:
            needs_episode = quiet >= 5 or repeats or any(idle[i] >= 6 for i in active)
        if needs_episode and now >= memory.get("episode_retry", 0):
            memory["episode_retry"] = now + (4 if dense is None else 7)
            episode = plan_episode()
            if episode is not None:
                protected = follow(episode)
                if protected is not None:
                    memory["episode"] = episode

    hints = {}
    partial = memory.get("partial")
    if partial is not None:
        origin, paths = partial
        offset = now - origin
        if 0 <= offset < 5:
            for i, path in paths.items():
                if offset + 1 < len(path) and current[i] == path[offset]:
                    hints[i] = path[offset + 1]

    routes = {}
    pressure = {}
    own_pressure = {}
    if dense is not None and protected is None:
        table = parking_table()
        attempts = memory.setdefault("lead_attempts", {})
        for i, (path, index, blocked, expiry) in memory.get("routes", {}).items():
            if not 0 < distances[i] < view.INF or now >= expiry:
                continue
            if advanced and current[i] == path[index + 1]:
                index += 1
                blocked = 0
            elif current[i] == path[index]:
                blocked += advanced
            else:
                continue
            if (
                index + 1 < len(path) and blocked < 3
                and table.step_ok(i, current[i], path[index + 1], 0)
            ):
                routes[i] = (path, index, blocked, expiry)
            elif blocked >= 3:
                attempts[i] = now

        def lead_score(i):
            x, y, _ = current[i]
            separation = min((
                abs(x - current[j][0]) + abs(y - current[j][1]) for j in routes
            ), default=10)
            return (
                (0.85 if releasing else 1.45) * levels[i] + 1.05 * areas[i]
                + 0.55 * min(13, idle[i]) + 0.32 * min(12, separation)
                - 0.07 * distances[i]
            )

        slots = min(len(active), 4 if n >= 120 else 3)
        for _ in range(min(2, slots - len(routes))):
            if step.exhausted():
                break
            lead = max(
                (i for i in active if i not in routes and now - attempts.get(i, -40) >= 7),
                key=lead_score,
                default=None,
            )
            if lead is None:
                break
            attempts[lead] = now
            cap = min(2500, 480 + 28 * distances[lead] + 10 * len(parked))
            path = table.path(lead, current[lead], cap)
            if not path or len(path) < 2:
                continue
            if idle[lead] >= 4 and not step.exhausted():
                blockers = next(
                    (o["blocker_ids"] for o in ranked(lead) if o["pose"] == path[1]), ()
                )
                if blockers:
                    detour_table = tb.new_table()
                    for j, pose in parking_key:
                        detour_table.add_path(j, [pose])
                    for j in [j for j in blockers if j not in parked][:2]:
                        detour_table.hold(j, current[j], 5)
                    detour = detour_table.path(lead, current[lead], cap)
                    if (
                        detour and 1 < len(detour) <= len(path) + 8
                        and detour[1] != current[lead] and detour[1] != path[1]
                    ):
                        path = detour
            routes[lead] = (path, 0, 0, now + min(38, 12 + len(path)))
        memory["routes"] = routes

        for i, (path, index, _, _) in routes.items():
            hints[i] = path[index + 1]
            footprint = {}
            for offset, weight in enumerate((3.8, 2.0, 0.9, 0.45), 1):
                if index + offset >= len(path):
                    break
                for cell in cells(i, path[index + offset]):
                    footprint.setdefault(cell, weight)
            own_pressure[i] = footprint
            for cell, weight in footprint.items():
                pressure[cell] = pressure.get(cell, 0) + weight

    preferences = {}

    def choices(i, pushed):
        key = (i, pushed)
        if key in preferences:
            return preferences[key]

        opts = [
            o for o in ranked(i)
            if (not pushed or not o["wait"])
            and (not parked or not any(j in parked for j in o["blocker_ids"]))
            and (protected is None or o["wait"] or protected.isdisjoint(cells(i, o["pose"])))
        ]
        hint = hints.get(i)
        exploring = bool(repeats or idle[i] >= 5 or quiet >= 7 or now - improved[i] >= 10)
        if distances[i] == 0 and not pushed:
            opts.sort(key=lambda o: not o["wait"])
        elif dense is not None or exploring:
            visits = {}
            if exploring and distances[i]:
                for config in recent:
                    pose = config[i]
                    visits[pose] = visits.get(pose, 0) + 1
            weight = min(1.15, 0.40 + 0.10 * repeats + 0.045 * idle[i])
            own = own_pressure.get(i, {})
            pulse = i not in routes and distances[i] and (releasing or repeats >= 2)
            if pulse:
                rng = random.Random((i + 1) * 19373 + (now // 3) * 36109)
            source_side = (
                dense is not None and distances[i] and direction * current[i][axis] <= gate
            )

            def score(o):
                pose = o["pose"]
                value = o["dist"] + weight * min(5, visits.get(pose, 0))
                value += (0.34 if pushed else 0.16) * o["blockers"] + 0.35 * o["wait"]
                if pressure:
                    crowd = sum(
                        pressure.get(c, 0) - own.get(c, 0) for c in cells(i, pose)
                    ) / areas[i]
                    value += (0.44 if i in routes else 1.0) * crowd
                if source_side:
                    value -= 0.29 * direction * (pose[axis] - current[i][axis])
                if pose == hint:
                    value -= 4.2 if i in routes else 0.85
                if pulse:
                    value += 1.4 * rng.random()
                return value

            opts.sort(key=score)
        elif hint is not None:
            opts.sort(key=lambda o: o["pose"] != hint)

        preferences[key] = tuple(o["pose"] for o in opts)
        return preferences[key]

    def resolve(roots, allow_wait, limit):
        start = step.mark()
        pending = tuple((i, not allow_wait) for i in reversed(roots))
        frames = []
        candidates = None
        while True:
            while pending and step.assigned(pending[-1][0]) is not None:
                pending = pending[:-1]
            if not pending:
                return True

            i, pushed = pending[-1]
            if i in parked or (pushed and step.exhausted()):
                candidates = iter(())
            elif candidates is None:
                candidates = iter(choices(i, pushed))

            for pose in candidates:
                if limit <= 0:
                    step.undo(start)
                    return False
                limit -= 1
                ok, blockers = step.check(i, pose)
                if not ok or (blockers and step.exhausted()):
                    continue
                if parked and any(j in parked for j in blockers):
                    continue
                if pose == current[i]:
                    if not blockers:
                        return True
                    continue

                mark = step.mark()
                step.assign(i, pose)
                frames.append((pending, candidates, mark))
                pending = pending[:-1] + tuple(
                    (j, True) for j in reversed(tuple(blockers))
                )
                candidates = None
                break
            else:
                if not frames:
                    step.undo(start)
                    return False
                pending, candidates, mark = frames.pop()
                step.undo(mark)

    if required and not resolve(required, False, max(72, 5 * len(required))):
        return
    for i in order:
        if i not in parked and step.assigned(i) is None:
            limit = 66 if i in routes else 50 if n < 48 else 34 if areas[i] > 1 else 26
            resolve((i,), True, limit)
