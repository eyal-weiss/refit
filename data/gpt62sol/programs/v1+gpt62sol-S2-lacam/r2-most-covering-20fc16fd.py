from heapq import heapify, heappop, heappush


planning = {"calls": 0, "builds": 0, "next_call": 1, "areas": ()}
planned_from = set()
full_frames = {}
partial_guides = []
carried = {}
visits = {}


def generate(order, step, view) -> None:
    if not order:
        return

    n = step.n_agents
    ids = range(n)
    here = tuple(step.pose(i) for i in ids)
    fixed = tuple(step.constrained())
    tb = view.toolbox
    planning["calls"] += 1
    if not planning["areas"]:
        planning["areas"] = tuple(view.agents[i]["area"] for i in ids)
    areas = planning["areas"]

    def is_turn(a, b):
        return a[0] == b[0] and a[1] == b[1] and a[2] != b[2]

    def replay(frame):
        paths, t = frame
        targets = tuple(paths[i][min(t + 1, len(paths[i]) - 1)] for i in ids)
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False
        mark = step.mark()
        for i in order:
            if step.exhausted():
                step.undo(mark)
                return False
            ok, _ = step.check(i, targets[i])
            if not ok:
                step.undo(mark)
                return False
            step.assign(i, targets[i])
        return True

    frame = full_frames.get(here)
    if frame is not None and replay(frame):
        return

    repeat = visits.get(here, 0)
    if here not in visits and len(visits) >= 1024:
        visits.pop(next(iter(visits)))
    visits[here] = min(15, repeat + 1)

    def bundle_score(bundle):
        return (
            len(bundle),
            sum(areas[i] for i in bundle),
            -sum(len(path) - index - 1 for path, index in bundle.values()),
        )

    def select_bundle():
        if frame is not None:
            paths, t = frame
            return {i: (paths[i], min(t, len(paths[i]) - 1)) for i in ids}

        best = carried.get(here, {})
        best_score = bundle_score(best)
        for members, paths, frames in reversed(partial_guides):
            if len(members) < best_score[0]:
                continue
            t = frames.get(tuple(here[i] for i in members))
            if t is None:
                continue
            bundle = {i: (paths[i], min(t, len(paths[i]) - 1)) for i in members}
            score = bundle_score(bundle)
            if score > best_score:
                best, best_score = bundle, score
        return best

    def save_guide(paths):
        if not paths:
            return
        members = tuple(sorted(paths))
        ends = tuple(len(paths[i]) - 1 for i in members)
        horizon = max(ends)
        if len(members) == n:
            for t in range(horizon):
                config = tuple(paths[i][min(t, end)] for i, end in zip(members, ends))
                if config not in full_frames and len(full_frames) >= 4096:
                    full_frames.pop(next(iter(full_frames)))
                full_frames[config] = (paths, t)
        else:
            frames = {}
            for t in range(horizon + 1):
                config = tuple(paths[i][min(t, end)] for i, end in zip(members, ends))
                frames[config] = t
            partial_guides.append((members, paths, frames))
            if len(partial_guides) > 5:
                partial_guides.pop(0)

    def build(seed, attempt):
        distances = tuple(view.dist(i, here[i]) for i in ids)
        budget = (
            min(720000, 80000 + 9400 * n)
            if attempt == 0
            else min(430000, 42000 + 6200 * n)
        )
        checks_left = min(110000, 14000 + 1800 * n)

        def find(table, i, limit):
            nonlocal budget
            distance = distances[i]
            if distance >= view.INF or step.exhausted():
                return None
            cap = min(budget, max(limit, distance + 48))
            if cap < max(96, distance + 1):
                return None
            budget -= cap
            path = table.path(i, here[i], cap)
            return tuple(path) if path is not None else None

        def reserve(paths):
            table = tb.new_table()
            for i, path in paths.items():
                table.add_path(i, list(path))
            return table

        def score(paths):
            return (
                len(paths),
                sum(areas[i] for i in paths),
                -sum(len(path) - 1 for path in paths.values()),
            )

        def improve(paths):
            delayed = sorted(ids, key=lambda i: (distances[i] - len(paths[i]), i))
            for i in delayed[:4]:
                old = paths[i]
                if len(old) == distances[i] + 1:
                    break
                others = {j: path for j, path in paths.items() if j != i}
                path = find(reserve(others), i, 1200 + 25 * min(distances[i], 120))
                if path is not None and len(path) < len(old):
                    paths[i] = path
            return paths

        empty = tb.new_table()
        solo = [
            (here[i],) if distances[i] == 0
            else find(empty, i, 320 + 9 * min(distances[i], 120))
            for i in ids
        ]
        base = sorted(ids, key=lambda i: (distances[i] == 0, -areas[i], -distances[i], i))
        base_position = {i: k for k, i in enumerate(base)}
        starts = {}
        goals = {}
        for i in ids:
            for cell in view.cells(i, here[i]):
                starts[cell] = i
            if solo[i] is not None:
                for cell in view.cells(i, solo[i][-1]):
                    goals.setdefault(cell, []).append(i)

        incoming = [0] * n
        outgoing = [set() for _ in ids]
        nearby = [set() for _ in ids]
        for i, path in enumerate(solo):
            if path is None:
                continue
            for t, pose in enumerate(path):
                for cell in view.cells(i, pose):
                    if 0 < t <= 3:
                        j = starts.get(cell)
                        if j is not None and j != i:
                            nearby[i].add(j)
                    for j in goals.get(cell, ()):
                        if j != i and t + 3 >= distances[j]:
                            outgoing[i].add(j)
            for j in outgoing[i]:
                incoming[j] += 1

        queue = [(incoming[i], base_position[i], i) for i in ids]
        heapify(queue)
        pending = set(ids)
        traffic = []
        while pending:
            degree, _, i = heappop(queue)
            if i not in pending or degree != incoming[i]:
                continue
            pending.remove(i)
            traffic.append(i)
            for j in outgoing[i]:
                if j in pending:
                    incoming[j] -= 1
                    heappush(queue, (incoming[j], base_position[j], j))

        def fill(paths, priority, guard=False):
            table = reserve(paths)
            guards_left = min(14, 3 + n // 3)
            for i in priority:
                if budget < 96 or step.exhausted():
                    break
                if i in paths:
                    continue
                limit = 750 + 23 * min(distances[i], 120) + 90 * areas[i]
                path = find(table, i, limit)
                if guard and guards_left and path is not None and len(path) > 1:
                    guards = nearby[i].difference(paths)
                    if is_turn(here[i], path[1]):
                        sweepers = step.sweepers(i, path[1])
                        if sweepers:
                            guards.update(j for j in sweepers if j not in paths)
                    if guards:
                        guards_left -= 1
                        protected = reserve(paths)
                        held = False
                        for j in sorted(guards):
                            if protected.step_ok(j, here[j], here[j], 0):
                                protected.hold(j, here[j], 2)
                                held = True
                        if held:
                            alternate = find(protected, i, limit)
                            if alternate is not None:
                                path = alternate
                if path is not None:
                    paths[i] = path
                    table.add_path(i, list(path))
            return paths

        def conflicts(i, route, others):
            nonlocal checks_left
            table = tb.new_table()
            table.add_path(i, list(route))
            parked, moving = [], []
            for j, path in others.items():
                end = len(path) - 1
                horizon = max(end, len(route) - 1)
                if checks_left < horizon + 1 or step.exhausted():
                    return None
                checks_left -= horizon + 1
                if any(
                    not table.step_ok(j, path[-1], path[-1], t)
                    for t in range(end, horizon + 1)
                ):
                    parked.append(j)
                elif any(
                    not table.step_ok(j, path[t], path[t + 1], t)
                    for t in range(end)
                ):
                    moving.append(j)
            return parked, moving

        first, second = (traffic, base) if attempt % 2 == 0 else (base, traffic)
        best = {}
        if seed:
            best = fill({i: path[k:] for i, (path, k) in seed.items()}, first)
            if len(best) == n:
                return improve(best)

        for priority, guard in ((first, False), (second, True)):
            trial = fill({}, sorted(priority, key=lambda i: i in best), guard)
            if score(trial) > score(best):
                best = trial
            if len(best) == n:
                return improve(best)

        position = {i: k for k, i in enumerate(first)}
        working = best
        tries = [0] * n
        for iteration in range(20 if attempt == 0 else 13):
            if budget < 1600 or checks_left < 256 or step.exhausted():
                break
            missing = [i for i in first if i not in working and solo[i] is not None]
            if not missing:
                break

            if iteration in (6, 13):
                trial = fill({}, sorted(second, key=lambda i: i in working), True)
            else:
                i = min(missing, key=lambda j: (tries[j], position[j]))
                tried = tries[i]
                tries[i] += 1

                route = None
                if tried == 0 or len(missing) <= 2:
                    limit = 4200 + 45 * min(distances[i], 120) + 250 * areas[i]
                    route = find(reserve(working), i, limit)

                displaced = []
                if route is None:
                    route = solo[i]
                    if tried % 3 and len(route) > 1:
                        delay = (2, 5, 9, 14)[(tried - 1) % 4]
                        at = 0 if tried % 2 else (len(route) - 1) // 3
                        route = route[:at + 1] + (route[at],) * delay + route[at + 1:]

                    conflict = conflicts(i, route, working)
                    if conflict is None:
                        break
                    parked, moving = conflict
                    displaced = parked + moving

                    if len(displaced) > 1:
                        if parked and moving:
                            ejections = (parked, moving) if tried % 2 == 0 else (moving, parked)
                        else:
                            half = (len(displaced) + 1) // 2
                            ejections = (displaced[:half], displaced[half:])
                        for drop in ejections:
                            removed = {j: working[j] for j in drop}
                            keep = {j: path for j, path in working.items() if j not in removed}
                            alternate = find(reserve(keep), i, 2800 + 260 * areas[i])
                            if alternate is None:
                                continue
                            remaining = conflicts(i, alternate, removed)
                            if remaining is None:
                                break
                            route = alternate
                            displaced = remaining[0] + remaining[1]
                            break

                drop = set(displaced)
                trial = {j: path for j, path in working.items() if j not in drop}
                trial[i] = route
                priority = first if iteration % 3 == 2 else sorted(first, key=lambda j: j not in drop)
                trial = fill(trial, priority)

            if score(trial) > score(best):
                best = trial
                if len(best) == n:
                    return improve(best)
            working = trial if len(trial) + 1 >= len(best) and iteration % 5 != 4 else best

        return best

    bundle = select_bundle()
    attempt = planning["builds"]
    gaps = (30, 80, 180, 420, 900, 1800, 3600)
    if (
        n > 1
        and not fixed
        and len(bundle) < n
        and attempt < len(gaps)
        and planning["calls"] >= planning["next_call"]
        and here not in planned_from
        and not step.exhausted()
    ):
        planned_from.add(here)
        planning["builds"] += 1
        planning["next_call"] = planning["calls"] + gaps[attempt]
        save_guide(build(bundle, attempt))
        frame = full_frames.get(here)
        if frame is not None and replay(frame):
            return
        bundle = select_bundle()

    guides = bundle.copy()
    for i in fixed:
        if i in guides:
            path, index = guides[i]
            if step.assigned(i) != path[min(index + 1, len(path) - 1)]:
                del guides[i]
    complete = len(guides) == n
    active = []
    if not fixed and repeat < 2 and not complete:
        for i, (path, index) in guides.items():
            if index + 1 < len(path):
                active.append((i, path[index:index + 3]))
                if len(active) == 6:
                    break

    priority = {i: k for k, i in enumerate(order)}
    raw_options = {}
    ranked = {}
    forecast = None
    work_left = min(530, 90 + 8 * n)
    allowance = min(work_left, 48 + 3 * n)

    def options_for(i):
        if i not in raw_options:
            raw_options[i] = step.options(i)
        return raw_options[i]

    def preference(i, forced):
        nonlocal forecast
        key = (i, forced)
        if key in ranked:
            return ranked[key]
        options = options_for(i)
        indices = step.rank(i, options)
        distance = view.dist(i, here[i])
        nudge = 0 < distance < view.INF and repeat >= 2 and (i + repeat) % 3 != 0
        use_forecast = active and i not in guides
        if use_forecast and forecast is None:
            forecast = tb.new_table()
            for j, prefix in active:
                forecast.add_path(j, list(prefix))

        def cost(k):
            option = options[k]
            pose = option["pose"]
            value = (
                8 * option["dist"]
                + (4 if forced else 2) * min(4, option["blockers"])
                + int(option["turn"])
                + 11 * (nudge and option["wait"])
            )
            if nudge and not option["wait"]:
                value += (37 * k + 11 * i + 7 * repeat) % 4
            if use_forecast:
                if not forecast.step_ok(i, here[i], pose, 0):
                    value += 12
                elif not forecast.step_ok(i, pose, pose, 1):
                    value += 3
            return value

        ranked[key] = (options, sorted(indices, key=cost), distance)
        return ranked[key]

    def ordered(blockers):
        blockers = tuple(blockers)
        if len(blockers) > 1:
            return tuple(sorted(
                blockers, key=lambda j: (len(options_for(j)), -areas[j], priority.get(j, n), j)
            ))
        return blockers

    def resolve(pending):
        for k, i in enumerate(pending):
            if step.assigned(i) is None:
                if allowance == 0 or work_left == 0 or step.exhausted():
                    return False
                return push(i, pending[k + 1:], True)
        return True

    def commit(i, pose, blockers, pending):
        if not blockers and not pending:
            step.assign(i, pose)
            return True
        mark = step.mark()
        step.assign(i, pose)
        if resolve(ordered(blockers) + pending):
            return True
        step.undo(mark)
        return False

    def clear_turn(i, pose):
        if allowance == 0 or work_left == 0 or step.exhausted():
            return False
        if not step.sweepers(i, pose):
            return False
        ok, blockers = step.check(i, here[i])
        if not ok or blockers:
            return False
        mark = step.mark()
        displaced = step.clear(i, pose)
        if resolve(ordered(displaced)):
            return True
        step.undo(mark)
        return False

    def push(i, pending, forced):
        nonlocal work_left, allowance
        target = None
        if i in guides:
            path, index = guides[i]
            following = min(index + 1, len(path) - 1)
            if following > index or complete:
                target = path[following]
            if (
                not forced
                and not complete
                and target == here[i]
                and following + 1 < len(path)
                and is_turn(target, path[following + 1])
                and clear_turn(i, path[following + 1])
            ):
                return True

        def try_pose(pose):
            nonlocal work_left, allowance
            if step.exhausted():
                return False
            if forced:
                if work_left == 0 or allowance == 0:
                    return False
                work_left -= 1
                allowance -= 1
            ok, blockers = step.check(i, pose)
            return ok and commit(i, pose, blockers, pending)

        if target is not None and (not forced or target != here[i]):
            if try_pose(target):
                return True
            if not forced and is_turn(here[i], target) and clear_turn(i, target):
                return True

        options, indices, distance = preference(i, forced)
        for k in indices:
            if step.exhausted() or (forced and (work_left == 0 or allowance == 0)):
                return False
            option = options[k]
            pose = option["pose"]
            if pose == target or (forced and option["wait"]):
                continue
            if try_pose(pose):
                return True
            if (
                not forced
                and option["turn"]
                and (option["dist"] < distance or (repeat >= 3 and option["dist"] == distance))
                and clear_turn(i, pose)
            ):
                return True
        return False

    required = {j for i in fixed for j in step.blockers_of(i)}
    if required and not resolve(ordered(required)):
        return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is None:
            allowance = min(work_left, min(72, 22 + n // 2))
            push(i, (), False)

    if guides:
        after = tuple(step.assigned(i) or here[i] for i in ids)
        retained = {}
        for i, (path, index) in guides.items():
            following = min(index + 1, len(path) - 1)
            if after[i] == path[following]:
                retained[i] = (path, following)
        if any(index + 1 < len(path) for path, index in retained.values()):
            previous = carried.get(after)
            if previous is None or bundle_score(retained) > bundle_score(previous):
                if previous is None and len(carried) >= 384:
                    carried.pop(next(iter(carried)))
                carried[after] = retained
