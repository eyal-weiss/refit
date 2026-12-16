import random
from collections import deque


memory = {}


def generate(order, step, view) -> None:
    n = step.n_agents
    if not n:
        return

    fixed = tuple(step.constrained())
    if not memory:
        memory.update(
            areas=tuple(agent["area"] for agent in view.agents),
            square=tuple(
                agent["length"] == agent["width"] for agent in view.agents
            ),
            paths={},
            tape={},
            anchor=-1,
            epoch=0,
            calls=0,
            next_plan=0,
            failed=set(),
            recent=deque(),
            visits={},
        )

    areas = memory["areas"]
    tape = memory["tape"]
    visits = memory["visits"]
    starts = tuple(step.pose(i) for i in range(n)) if not fixed or tape else None

    def replay(target):
        if any(step.assigned(i) != target[i] for i in fixed):
            return False

        mark = step.mark()
        pending = [(i, False) for i in reversed(order)]
        for i in reversed(fixed):
            pending.extend(
                (j, True) for j in reversed(tuple(step.blockers_of(i)))
            )

        while pending:
            i, required = pending.pop()
            assigned = step.assigned(i)
            if assigned is not None:
                if assigned == target[i]:
                    continue
                break
            if required and step.exhausted():
                break
            ok, blockers = step.check(i, target[i])
            if not ok or (blockers and step.exhausted()):
                break
            step.assign(i, target[i])
            pending.extend((j, True) for j in reversed(tuple(blockers)))
        else:
            return True

        step.undo(mark)
        return False

    target = tape.get(starts)
    if target is not None and replay(target):
        return

    if not fixed:
        recent = memory["recent"]
        if len(recent) == 14:
            for key in enumerate(recent.popleft()):
                visits[key] -= 1
                if not visits[key]:
                    del visits[key]
        recent.append(starts)
        for key in enumerate(starts):
            visits[key] = visits.get(key, 0) + 1

        memory["calls"] += 1
        calls = memory["calls"]
        epoch = memory["epoch"]
        due = calls >= memory["next_plan"] and (
            epoch == 0
            or step.time >= memory["anchor"] + 5
            or calls >= memory["next_plan"] + 24
        )

        if due and epoch < 19 and not step.exhausted():
            memory["epoch"] += 1
            if epoch < 5:
                cooldown = 24 + 8 * epoch
            else:
                cooldown = min(900, 48 * (1 << ((epoch - 5) // 2)))
            memory["next_plan"] = calls + cooldown
            distances = tuple(view.dist(i, pose) for i, pose in enumerate(starts))

            if all(distance < view.INF for distance in distances):
                toolbox = view.toolbox
                cap = max(350, min(4500, 140000 // n))
                failed = memory["failed"]
                priority = sorted(
                    range(n),
                    key=lambda i: (
                        distances[i] == 0,
                        epoch % 2 == 1 and i not in failed,
                        -areas[i],
                        -distances[i],
                        i,
                    ),
                )
                priority_index = {i: k for k, i in enumerate(priority)}
                solo_routes = {}
                solo_table = toolbox.new_table()

                def reservations(paths):
                    table = toolbox.new_table()
                    for j, path in paths.items():
                        table.add_path(j, path)
                    return table

                def fill(sequence, kept, hold=0, limit=cap):
                    paths = kept.copy()
                    if not hold:
                        table = reservations(paths)
                    for i in sequence:
                        if step.exhausted():
                            break
                        if hold:
                            table = reservations(paths)
                            for j in priority:
                                if j != i and j not in paths:
                                    table.hold(j, starts[j], hold)
                        path = table.path(i, starts[i], cap=limit)
                        if path is not None:
                            paths[i] = path
                            if not hold:
                                table.add_path(i, path)
                    return paths

                def solo_route(i):
                    if i not in solo_routes:
                        solo_routes[i] = solo_table.path(i, starts[i], cap=cap)
                    return solo_routes[i]

                def score(paths):
                    return (
                        len(paths),
                        sum(areas[i] for i in paths),
                        -sum(len(path) - 1 for path in paths.values()),
                    )

                def corridor_repair(paths, variant):
                    missing = [i for i in priority if i not in paths]
                    focus = missing[variant % min(3, len(missing))]
                    trace = solo_route(focus)
                    if trace is None:
                        return paths

                    footprints = [set(view.cells(focus, pose)) for pose in trace]
                    corridor = set().union(*footprints)
                    gx, gy, _ = trace[-1]

                    def interference(j):
                        path = paths[j]
                        parked = not corridor.isdisjoint(view.cells(j, path[-1]))
                        departure = sum(
                            not footprints[0].isdisjoint(view.cells(j, pose))
                            for pose in path[1:6]
                        )
                        crossing = sum(
                            not footprints[min(t, len(trace) - 1)].isdisjoint(
                                view.cells(j, path[t])
                            )
                            for t in range(1, min(len(path), 13))
                        )
                        x, y, _ = path[-1]
                        return (
                            -parked, -departure, -crossing,
                            abs(x - gx) + abs(y - gy), j,
                        )

                    count = 2 + 2 * (variant % 2)
                    victims = set(sorted(paths, key=interference)[:count])
                    kept = {j: path for j, path in paths.items() if j not in victims}
                    sequence = [focus] + [i for i in missing if i != focus]
                    sequence.extend(i for i in priority if i in victims)
                    return fill(sequence, kept)

                def first_conflicts(i, route, paths, agents, single_tables):
                    conflicts = {}
                    last = len(route) - 1
                    for j in agents:
                        if step.exhausted():
                            return None
                        path = paths[j]
                        table = single_tables.get(j)
                        if table is None:
                            table = toolbox.new_table()
                            table.add_path(j, path)
                            single_tables[j] = table
                        for t in range(max(1, last, len(path) - 1)):
                            if not table.step_ok(
                                i,
                                route[min(t, last)],
                                route[min(t + 1, last)],
                                t,
                            ):
                                conflicts[j] = t
                                break
                    return conflicts

                def route_repair(paths, focus, variant):
                    hold = (3, 5, 2, 4)[variant % 4]
                    seed = toolbox.new_table()
                    for j in priority:
                        if j != focus:
                            seed.hold(j, starts[j], hold)
                    limit = min(8000, 2 * cap)
                    route = seed.path(focus, starts[focus], cap=limit)
                    if route is None:
                        route = solo_route(focus)
                    if route is None:
                        return paths

                    single_tables = {}
                    hits = first_conflicts(focus, route, paths, paths, single_tables)
                    if hits is None:
                        return paths
                    victims = set(hits)

                    if victims and variant % 3 != 0 and not step.exhausted():
                        protected = sorted(
                            victims, key=lambda j: (-areas[j], -distances[j], j)
                        )
                        released = victims.difference(
                            protected[:max(1, len(protected) // 2)]
                        )
                        detour_table = reservations(
                            {j: path for j, path in paths.items() if j not in released}
                        )
                        for j in priority:
                            if j != focus and (j in released or j not in paths):
                                if all(
                                    detour_table.step_ok(j, starts[j], starts[j], t)
                                    for t in range(hold - 1)
                                ):
                                    detour_table.hold(j, starts[j], hold)
                        detour = detour_table.path(focus, starts[focus], cap=limit)
                        if detour is not None:
                            remaining = first_conflicts(
                                focus, detour, paths, sorted(released), single_tables
                            )
                            if remaining is not None:
                                route, victims = detour, remaining

                    kept = {j: path for j, path in paths.items() if j not in victims}
                    kept[focus] = route
                    sequence = [j for j in priority if j not in kept]
                    if variant % 2:
                        sequence.sort(key=lambda j: j not in victims)
                    else:
                        sequence.sort(key=lambda j: j in victims)
                    return fill(sequence, kept, limit=limit if len(sequence) <= 8 else cap)

                def repack(incumbent):
                    best_pack = incumbent
                    missing = [i for i in priority if i not in incumbent]
                    quota = min(32, 14 + 3 * len(missing))
                    limit = min(6400, 2 * cap)
                    probes = min(2, len(missing))
                    for probe in range(probes):
                        if quota <= 0 or step.exhausted():
                            break
                        focus = missing[(epoch + probe) % len(missing)]
                        base = best_pack
                        if focus in base:
                            continue
                        route = solo_route(focus)
                        if route is None:
                            continue
                        hits = first_conflicts(focus, route, base, base, {})
                        if hits is None:
                            break

                        if not hits:
                            base = base.copy()
                            base[focus] = route
                            best_pack = base
                            if len(base) == n:
                                return base
                            continue

                        def release_rank(j):
                            if (epoch + probe) % 2:
                                return hits[j] < len(base[j]) - 1, hits[j], areas[j], j
                            return hits[j], areas[j], priority_index[j], j

                        released = set(sorted(hits, key=release_rank)[:6])
                        kept = {j: path for j, path in base.items() if j not in released}
                        group = [j for j in priority if j not in kept]
                        retained = reservations(kept)
                        deadline = {}
                        for j in group:
                            pose = starts[j]
                            t = 0
                            while t < 6 and retained.step_ok(j, pose, pose, t):
                                t += 1
                            deadline[j] = t

                        urgent = sorted(
                            group,
                            key=lambda j: (deadline[j], -areas[j], priority_index[j]),
                        )
                        sequence = tuple(urgent)
                        tried = set()
                        promoted = {focus}
                        for trial in range(3):
                            if quota <= 0 or step.exhausted():
                                break
                            guarded = trial == 0
                            key = sequence, guarded
                            if key in tried:
                                break
                            tried.add(key)
                            paths = kept.copy()
                            table = reservations(paths)
                            for k, i in enumerate(sequence):
                                if quota <= 0 or step.exhausted():
                                    break
                                planning = table
                                if guarded and k < 2:
                                    planning = reservations(paths)
                                    for j in sequence[k + 1:]:
                                        pose = starts[j]
                                        lease = 4 if areas[j] > 1 else 3
                                        waits = 0
                                        while (
                                            waits < min(lease - 1, deadline[j])
                                            and planning.step_ok(j, pose, pose, waits)
                                        ):
                                            waits += 1
                                        if waits:
                                            planning.hold(j, pose, waits + 1)

                                quota -= 1
                                path = planning.path(i, starts[i], cap=limit)
                                if path is not None:
                                    paths[i] = path
                                    table.add_path(i, path)

                            if score(paths) > score(best_pack):
                                best_pack = paths
                            if len(best_pack) == n:
                                return best_pack

                            if trial == 0:
                                first = focus
                            else:
                                first = next(
                                    (j for j in urgent if j not in paths and j not in promoted),
                                    None,
                                )
                                if first is None:
                                    break
                            promoted.add(first)
                            sequence = (first,) + tuple(j for j in urgent if j != first)
                    return best_pack

                hold = (4, 2, 6)[epoch % 3] if n <= 96 else 0
                best = fill(priority, {}, hold)

                if hold and 0 < n - len(best) <= 6 and not step.exhausted():
                    best = fill([i for i in priority if i not in best], best)

                if epoch < 3:
                    working = best
                    for trial in range(3 if epoch == 0 else 2):
                        if len(best) == n or step.exhausted():
                            break
                        if trial == 1 or not working:
                            promoted = sorted(priority, key=lambda i: i in best)
                            candidate = fill(promoted, {}, 2 if hold and hold != 2 else 0)
                        else:
                            candidate = corridor_repair(working, epoch + trial // 2)
                        if len(candidate) >= len(working):
                            working = candidate
                        if score(candidate) > score(best):
                            best = candidate

                if len(best) < n and not step.exhausted():
                    offset = step.time - memory["anchor"]
                    tails = {}
                    if offset >= 0:
                        for i, path in memory["paths"].items():
                            k = min(offset, len(path) - 1)
                            if path[k] == starts[i]:
                                tails[i] = path[k:]
                    if tails:
                        candidate = fill([i for i in priority if i not in tails], tails)
                        if score(candidate) > score(best):
                            best = candidate

                if epoch >= 3 and len(best) < n and not step.exhausted():
                    seed_value = 1000003 * epoch + sum(
                        (i + 1) * (4099 * x + 67 * y + h)
                        for i, (x, y, h) in enumerate(starts)
                    )
                    rng = random.Random(seed_value)
                    alternative = priority.copy()
                    rng.shuffle(alternative)
                    alternative.sort(
                        key=lambda i: (
                            distances[i] == 0,
                            i in best,
                            -areas[i] if epoch % 3 else 0,
                        )
                    )
                    alternate_hold = (2, 5, 3, 7)[epoch % 4] if n <= 96 else 0
                    candidate = fill(alternative, {}, alternate_hold)
                    if score(candidate) > score(best):
                        best = candidate

                working = best
                attempts = {}
                for trial in range(6 if n <= 96 else 4):
                    if len(best) == n or step.exhausted():
                        break
                    source = best if trial in (0, 3) else working
                    focus = min(
                        (i for i in priority if i not in source),
                        key=lambda i: attempts.get(i, 0),
                    )
                    attempts[focus] = attempts.get(focus, 0) + 1
                    candidate = route_repair(source, focus, epoch + trial)
                    if score(candidate) > score(best):
                        best = candidate
                    working = candidate if len(candidate) + 2 >= len(best) else best

                if (
                    n <= 96
                    and 0 < n - len(best) <= 10
                    and (epoch < 4 or epoch % 2 == 0)
                    and not step.exhausted()
                ):
                    best = repack(best)

                memory["failed"] = set(priority).difference(best)
                if best:
                    memory.update(paths=best, anchor=step.time)
                if len(best) == n:
                    paths = [best[i] for i in range(n)]
                    following = tuple(path[-1] for path in paths)
                    for t in range(max(map(len, paths)) - 2, -1, -1):
                        current = tuple(path[min(t, len(path) - 1)] for path in paths)
                        if current != following:
                            tape.setdefault(current, following)
                        following = current
                    target = tape.get(starts)
                    if target is not None and replay(target):
                        return

    paths = memory["paths"]
    offset = step.time - memory["anchor"]
    options_cache = [None] * n
    rank_cache = {}

    def options_for(i):
        if options_cache[i] is None:
            options_cache[i] = step.options(i)
        return options_cache[i]

    def ranked_options(i, required):
        key = i, required
        if key in rank_cache:
            return rank_cache[key]

        options = options_for(i)
        wait = next(option for option in options if option["wait"])
        here, distance = wait["pose"], wait["dist"]
        explore = distance > 0 and visits.get((i, here), 0) >= 4
        hint = None
        path = paths.get(i)
        if path and 0 <= offset < len(path) - 1:
            if path[offset] == here:
                hint = path[offset + 1]
                if hint == here and (explore or (len(paths) < n and offset >= 6)):
                    hint = None
            elif not explore and distance > 0:
                for shift in (-1, 1, -2, 2):
                    k = offset + shift
                    if 0 <= k < len(path) - 1 and path[k] == here and path[k + 1] != here:
                        hint = path[k + 1]
                        break

        def preference(k):
            option = options[k]
            pose = option["pose"]
            cost = (5 if required else 9) * (option["dist"] - distance)
            cost += (4 if required else 2) * min(5, option["blockers"])
            if explore:
                cost += min(15, 3 * visits.get((i, pose), 0))
                if option["wait"]:
                    cost += 4
            if distance == 0 and not required and not option["wait"]:
                cost += 2
            return pose != hint, cost

        ranked = step.rank(i, options)
        if required:
            square = memory["square"][i]
            ranked = [
                k for k in ranked
                if not options[k]["wait"]
                and not (square and options[k]["pose"][:2] == here[:2])
            ]
        result = [options[k] for k in sorted(ranked, key=preference)]
        rank_cache[key] = result, distance, hint, explore
        return rank_cache[key]

    def ordered_blockers(blockers):
        ids = tuple(blockers)
        if len(ids) > 1:
            return tuple(sorted(ids, key=lambda j: (len(options_for(j)), -areas[j], j)))
        return ids

    def finish(pending, fuel):
        for k, j in enumerate(pending):
            if step.assigned(j) is None:
                return place(j, True, pending[k + 1:], fuel)
        return True

    def place(i, required, pending, fuel):
        if required and (fuel[0] <= 0 or step.exhausted()):
            return False

        options, distance, hint, explore = ranked_options(i, required)
        for option in options:
            if required:
                if fuel[0] <= 0 or step.exhausted():
                    break
                fuel[0] -= 1

            pose = option["pose"]
            ok, blockers = step.check(i, pose)
            if ok:
                if not blockers and not pending:
                    step.assign(i, pose)
                    return True
                if blockers and (fuel[0] <= 0 or step.exhausted()):
                    continue
                mark = step.mark()
                step.assign(i, pose)
                if finish(ordered_blockers(blockers) + pending, fuel):
                    return True
                step.undo(mark)
                continue

            if required or not option["turn"] or not (
                option["dist"] < distance
                or pose == hint
                or (explore and option["dist"] == distance)
            ):
                continue
            if fuel[0] <= 0 or step.exhausted() or step.sweepers(i, pose) is None:
                continue
            mark = step.mark()
            displaced = step.clear(i, pose)
            if displaced is not None and finish(ordered_blockers(displaced), fuel):
                return True
            step.undo(mark)
        return False

    if fixed:
        forced = dict.fromkeys(j for i in fixed for j in step.blockers_of(i))
        if forced and not finish(ordered_blockers(forced), [max(72, min(256, 4 * n))]):
            return

    for i in order:
        if step.assigned(i) is None and not place(
            i, False, (), [max(32, min(104, n + 16))]
        ):
            return
