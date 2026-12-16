memory = {
    "calls": 0,
    "last_plan": -100,
    "goal_counts": [],
    "successors": {},
    "partial": [],
    "visits": {},
    "stalls": {},
}


def generate(order, step, view):
    n = step.n_agents
    poses = tuple(step.pose(i) for i in range(n))
    fixed = tuple(step.constrained())
    memory["calls"] += 1
    call = memory["calls"]
    successors = memory["successors"]

    def follow(targets):
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        mark = step.mark()
        pending = list(reversed(order))
        for i in fixed:
            pending.extend(step.blockers_of(i))

        while pending:
            i = pending.pop()
            if step.assigned(i) is not None:
                continue
            target = targets[i]
            ok, blockers = step.check(i, target)
            if not ok or (blockers and step.exhausted()):
                step.undo(mark)
                return False
            step.assign(i, target)
            pending.extend(reversed(tuple(blockers)))

        return True

    complete = successors.get(poses)
    if complete is not None and follow(complete):
        return

    distances = tuple(view.dist(i, poses[i]) for i in range(n))
    rank = {i: k for k, i in enumerate(order)}
    guide = {}
    warm = {}
    age = -1
    partial = memory["partial"]
    if partial:
        epoch, paths = partial
        age = step.time - epoch
        if 0 <= age <= 12:
            for i, path in paths.items():
                t = min(age, len(path) - 1)
                if path[t] == poses[i]:
                    guide[i] = path[min(t + 1, len(path) - 1)]
                    warm[i] = path[t:]

    interval = 14
    if len(warm) * 2 >= n:
        interval = 6 if age >= 5 else 18

    def plan():
        tb = view.toolbox
        goal_counts = memory["goal_counts"]
        if not goal_counts:
            for i in range(n):
                x, y, h = view.agents[i]["goal"]
                headings = range(4) if h is None else (h,)
                goal_counts.append(sum(view.fits(i, (x, y, d)) for d in headings))

        sequence = sorted(
            range(n),
            key=lambda i: (
                distances[i] == 0,
                -view.agents[i]["area"],
                goal_counts[i],
                -distances[i],
                rank.get(i, n + i),
            ),
        )
        normal_cap = max(720, min(2200, 60000 // max(1, n)))
        remaining = min(190000, max(50000, 3 * n * normal_cap))

        def route(table, i, cap):
            nonlocal remaining
            cap = min(cap, remaining)
            if cap < 300 or step.exhausted():
                return None
            remaining -= cap
            return table.path(i, poses[i], cap)

        def delay_turn(table, i, path, reserved_end):
            if len(path) < 2 or path[0][2] == path[1][2]:
                return path
            if step.sweepers(i, path[1]) is None:
                return path

            # The sweep must be empty before the turn starts.
            for delay in (1, 2):
                delayed = [path[0]] * delay + path
                last = len(delayed) - 1
                if all(
                    table.step_ok(i, delayed[min(t, last)], delayed[min(t + 1, last)], t)
                    for t in range(max(last, reserved_end))
                ):
                    return delayed
            return path

        def fill(kept, queue, focus=None):
            table = tb.new_table()
            paths = dict(kept)
            reserved_end = 0
            for i, path in paths.items():
                table.add_path(i, path)
                reserved_end = max(reserved_end, len(path) - 1)

            for i in queue:
                if remaining < 300 or step.exhausted():
                    break
                if i in paths:
                    continue
                cap = min(7200, max(3000, 3 * normal_cap)) if i == focus else normal_cap
                path = route(table, i, cap)
                if path is None:
                    continue
                path = delay_turn(table, i, path, reserved_end)
                table.add_path(i, path)
                paths[i] = path
                reserved_end = max(reserved_end, len(path) - 1)

            return paths, table

        solo_paths = {}

        def conflicting_paths(i, paths, table):
            if i not in solo_paths:
                solo_paths[i] = route(tb.new_table(), i, max(1800, normal_cap))
            solo = solo_paths[i]
            if not solo:
                return []

            last = len(solo) - 1
            end = max(last, max((len(path) - 1 for path in paths.values()), default=0))
            bad_times = [
                t for t in range(end)
                if not table.step_ok(i, solo[min(t, last)], solo[min(t + 1, last)], t)
            ]
            if len(bad_times) > 18:
                middle = bad_times[5:-5]
                stride = (len(middle) + 7) // 8
                bad_times = bad_times[:5] + middle[::stride] + bad_times[-5:]

            goal_cells = set(view.cells(i, solo[-1]))
            conflicts = []
            for j, path in paths.items():
                score = 32 * bool(goal_cells.intersection(view.cells(j, path[-1])))
                if bad_times:
                    single = tb.new_table()
                    single.add_path(j, path)
                    parked = len(path) - 1
                    for t in bad_times:
                        if not single.step_ok(
                            i, solo[min(t, last)], solo[min(t + 1, last)], t
                        ):
                            score += 1 + 3 * (t >= parked) + 2 * (t < 3)
                if score:
                    conflicts.append((score, j))
            conflicts.sort(reverse=True)
            return [j for _, j in conflicts]

        def quality(paths):
            return len(paths), -sum(len(path) - 1 for path in paths.values())

        current, table = fill(warm, sequence)
        best = current
        best_quality = quality(best)
        attempts = {}

        for repair in range(5):
            if len(best) == n or remaining < 2200 or step.exhausted():
                break

            missing = [i for i in sequence if i not in current]
            focus = min(missing, key=lambda i: attempts.get(i, 0))
            previous = attempts.get(focus, 0)
            attempts[focus] = previous + 1
            if repair == 3 or (repair == 1 and len(missing) * 3 > n):
                # A new order can release several interacting routes at once.
                kept = {}
                queue = [focus] + [i for i in missing if i != focus]
                queue.extend(i for i in sequence if i in current)
            else:
                conflicts = conflicting_paths(focus, current, table)
                released = set(conflicts[:3 + 3 * previous])
                kept = {i: path for i, path in current.items() if i not in released}
                queue = [focus] + [i for i in sequence if i != focus and i not in kept]

            trial, trial_table = fill(kept, queue, focus)
            trial_quality = quality(trial)
            if trial_quality > best_quality:
                best = trial
                best_quality = trial_quality
            if focus in trial and len(trial) + 2 >= len(current):
                current, table = trial, trial_table

        return best

    if (
        complete is None
        and not fixed
        and not step.exhausted()
        and any(0 < d < view.INF for d in distances)
        and call - memory["last_plan"] >= interval
    ):
        memory["last_plan"] = call
        paths = plan()

        if len(paths) == n:
            partial.clear()
            horizon = max((len(path) - 1 for path in paths.values()), default=0)
            by_agent = [paths[i] for i in range(n)]
            last = [len(path) - 1 for path in by_agent]
            before = poses
            for t in range(1, horizon + 1):
                after = tuple(path[min(t, last[i])] for i, path in enumerate(by_agent))
                if after != before:
                    if before not in successors and len(successors) >= 768:
                        del successors[next(iter(successors))]
                    successors[before] = after
                before = after

            complete = successors.get(poses)
            if complete is not None and follow(complete):
                return
        elif len(paths) >= 2:
            partial[:] = [step.time, paths]
            guide = {i: path[min(1, len(path) - 1)] for i, path in paths.items()}

    if complete is not None:
        guide = dict(enumerate(complete))

    visits = memory["visits"]
    if poses not in visits:
        if len(visits) >= 384:
            del visits[next(iter(visits))]
        visits[poses] = {}
    used = visits[poses]
    stalls = memory["stalls"]
    option_cache = {}
    preference_cache = {}

    def options(i):
        if i not in option_cache:
            option_cache[i] = step.options(i)
        return option_cache[i]

    def preferences(i, forced):
        key = (i, forced)
        if key not in preference_cache:
            target = guide.get(i)
            active = distances[i] != 0
            last_call, repeats = stalls.get((i, poses[i]), (-100, 0))
            wait_cost = 4 + 3 * min(3, repeats) if call - last_call <= 40 else 4

            def score(option):
                pose = option["pose"]
                value = 8 * option["dist"]
                value += 2 * min(4, option["blockers"]) + int(option["turn"])
                if active and not forced:
                    if option["wait"]:
                        value += wait_cost
                    value += min(20, 4 * used.get((i, pose), 0))
                return pose != target, value

            preference_cache[key] = sorted(
                (option for option in options(i) if not forced or not option["wait"]),
                key=score,
            )
        return preference_cache[key]

    budget = 0

    def resolve(pending, depth):
        pending = frozenset(j for j in pending if step.assigned(j) is None)
        if not pending:
            return True
        if depth >= 28 or budget <= 0 or step.exhausted():
            return False
        i = min(pending, key=lambda j: (len(options(j)), rank.get(j, n + j), j))
        return choose(i, pending - {i}, True, depth)

    def choose(i, pending, forced, depth):
        nonlocal budget
        for option in preferences(i, forced):
            if forced:
                if budget <= 0 or step.exhausted():
                    return False
                budget -= 1

            target = option["pose"]
            ok, blockers = step.check(i, target)
            if ok:
                if blockers and (budget <= 0 or step.exhausted()):
                    continue
                mark = step.mark()
                step.assign(i, target)
                if resolve(pending.union(blockers), depth + 1):
                    if not forced:
                        key = (i, target)
                        used[key] = used.get(key, 0) + 1
                    return True
                step.undo(mark)
                continue

            if forced or not option["turn"] or budget <= 0 or step.exhausted():
                continue
            if step.sweepers(i, target) is None:
                continue
            wait_ok, wait_blockers = step.check(i, poses[i])
            if not wait_ok or wait_blockers:
                continue

            mark = step.mark()
            displaced = step.clear(i, target)
            if displaced is not None and resolve(pending.union(displaced), depth + 1):
                key = (i, target)
                used[key] = used.get(key, 0) + 1
                return True
            step.undo(mark)

        return False

    limit = min(64, max(22, 2 * n))
    budget = limit
    pending = frozenset(j for i in fixed for j in step.blockers_of(i))
    if not resolve(pending, 0):
        return

    for i in order:
        if step.assigned(i) is not None:
            continue
        budget = limit
        if not choose(i, frozenset(), False, 0):
            return
        if distances[i] != 0 and step.assigned(i) == poses[i]:
            key = (i, poses[i])
            last_call, repeats = stalls.get(key, (-100, 0))
            if key not in stalls and len(stalls) >= 2048:
                del stalls[next(iter(stalls))]
            stalls[key] = (call, min(3, repeats + 1) if call - last_call <= 40 else 1)
