routes = {}
attempted = {}
departures = {}
planning = {"calls": 0, "next_call": 1, "misses": 0, "priority": ()}


def generate(order, step, view) -> None:
    agents = range(step.n_agents)
    poses = tuple(step.pose(i) for i in agents)
    fixed = tuple(sorted(step.constrained()))
    required = tuple(dict.fromkeys(
        j for i in fixed for j in step.blockers_of(i)
    ))
    planning["calls"] += 1
    call = planning["calls"]
    inf = view.INF

    def commit_route(targets):
        if any(step.assigned(i) != targets[i] for i in fixed):
            return False

        def commit(i, depth):
            if step.assigned(i) is not None:
                return True
            if depth >= 80 or step.exhausted():
                return False
            target = targets[i]
            ok, blockers = step.check(i, target)
            if not ok or (blockers and step.exhausted()):
                return False
            step.assign(i, target)
            return all(commit(j, depth + 1) for j in blockers)

        mark = step.mark()
        for group in (required, order):
            for i in group:
                if not commit(i, 0):
                    step.undo(mark)
                    return False
        return True

    def plan_paths(priority, hold_ticks, cap):
        toolbox = view.toolbox
        paths = {}
        table = None if hold_ticks else toolbox.new_table()
        for index, i in enumerate(priority):
            if hold_ticks:
                table = toolbox.new_table()
                for j, path in paths.items():
                    table.add_path(j, path)
                for j in priority[index + 1:]:
                    table.hold(j, poses[j], hold_ticks)

            path = table.path(i, poses[i], cap)
            if path is None:
                return paths, i
            paths[i] = path
            if not hold_ticks:
                table.add_path(i, path)
        return paths, None

    def joint_pose(paths, t):
        joint = list(poses)
        for i, path in paths.items():
            joint[i] = path[min(t, len(path) - 1)]
        return tuple(joint)

    def cache_route(paths, horizon, complete):
        transitions = {}
        source = poses
        for t in range(1, horizon + 1):
            target = joint_pose(paths, t)
            if target != source:
                transitions[source] = target
                source = target

        # The last exit from a repeated configuration skips the loop.
        transitions.pop(source, None)
        for source, target in transitions.items():
            previous = routes.get(source)
            if complete or previous is None or not previous[1]:
                routes.pop(source, None)
                routes[source] = (target, complete)
        while len(routes) > 512:
            routes.pop(next(iter(routes)))

    proposal = routes.get(poses)
    preferred = None
    if proposal is not None:
        preferred, complete = proposal
        if commit_route(preferred):
            if not complete:
                routes.pop(poses, None)
            return
        if not fixed:
            routes.pop(poses, None)

    if (
        proposal is None
        and (not fixed or call == 1)
        and not step.exhausted()
        and call >= planning["next_call"]
        and call - attempted.get(poses, -64) >= 64
    ):
        first_attempt = not planning["priority"]
        attempted.pop(poses, None)
        attempted[poses] = call
        if len(attempted) > 256:
            attempted.pop(next(iter(attempted)))

        distances = tuple(view.dist(i, poses[i]) for i in agents)
        if first_attempt:
            priority = sorted(
                agents,
                key=lambda i: (-view.agents[i]["area"], -distances[i], i),
            )
            trials = ((0, 4000), (1, 6000), (4, 6500), (6, 8000))
        else:
            priority = list(planning["priority"])
            trials = ((0, 4500), (4, 6500))

        best_prefix = None
        best_score = None
        largest_partial = {}
        complete = False
        for hold_ticks, cap in trials:
            paths, failed = plan_paths(priority, hold_ticks, cap)
            if failed is None:
                horizon = min(192, max((len(p) - 1 for p in paths.values()), default=0))
                cache_route(paths, horizon, True)
                complete = True
                break

            if len(paths) > len(largest_partial):
                largest_partial = paths
            if hold_ticks > 1 and paths:
                horizon = hold_ticks - 1
                endpoint = joint_pose(paths, horizon)
                if endpoint != poses:
                    gain = sum(
                        min(distances[i], inf) - min(view.dist(i, endpoint[i]), inf)
                        for i in paths
                    )
                    score = (gain, len(paths))
                    if best_score is None or score > best_score:
                        best_prefix = (paths, horizon)
                        best_score = score

            priority.remove(failed)
            priority.insert(0, failed)

        planning["priority"] = tuple(priority)
        if not complete and best_prefix is not None:
            paths, horizon = best_prefix
            cache_route(paths, horizon, False)

        proposal = routes.get(poses)
        if proposal is not None:
            preferred, complete = proposal
            planning["misses"] = 0
            planning["next_call"] = call + 3
            if commit_route(preferred):
                if not complete:
                    routes.pop(poses, None)
                return
            if not fixed:
                routes.pop(poses, None)
        else:
            planning["misses"] = min(planning["misses"] + 1, 5)
            planning["next_call"] = call + 6 * planning["misses"]
            if largest_partial:
                preferred = joint_pose(largest_partial, 1)

    profiles = {}
    chosen = []
    checks_left = 0

    def profile(i):
        if i not in profiles:
            options = step.options(i)
            ranked = [options[k] for k in step.rank(i, options)]
            nearby = {j for option in options for j in option["blocker_ids"]}
            context = (i, poses[i], tuple((j, poses[j]) for j in sorted(nearby)))
            profiles[i] = (view.dist(i, poses[i]), ranked, context)
        return profiles[i]

    def candidates(i, displaced):
        distance, ranked, context = profile(i)
        recent = departures.get((context, displaced), ())
        desired = None if preferred is None else preferred[i]
        if desired == poses[i] and distance != 0:
            desired = None

        def cost(option):
            target = option["pose"]
            pending = sum(step.assigned(j) is None for j in option["blocker_ids"])
            repeats = max(0, recent.count(target) - 1)
            return (
                option["dist"] >= inf,
                target != desired,
                distance == 0 and not displaced and not option["wait"],
                5 * min(option["dist"], inf)
                + (3 if displaced else 2) * min(pending, 4)
                + 4 * repeats
                + 2 * option["wait"],
            )

        return sorted(
            (option for option in ranked if not displaced or not option["wait"]),
            key=cost,
        )

    def push(pending):
        nonlocal checks_left
        index = 0
        while index < len(pending) and step.assigned(pending[index]) is not None:
            index += 1
        if index == len(pending):
            return True
        if checks_left == 0 or step.exhausted():
            return False

        i = pending[index]
        remaining = pending[index + 1:]
        for option in candidates(i, True):
            if checks_left == 0 or step.exhausted():
                break
            checks_left -= 1
            target = option["pose"]
            ok, blockers = step.check(i, target)
            if not ok:
                continue
            mark = step.mark()
            step.assign(i, target)
            if push(tuple(blockers) + remaining):
                chosen.append((i, target, True))
                return True
            step.undo(mark)
        return False

    if required:
        checks_left = 80
        if not push(required):
            return

    for i in order:
        if step.assigned(i) is not None:
            continue
        distance, _, context = profile(i)
        revisited = len(departures.get((context, False), ())) >= 2
        desired = None if preferred is None else preferred[i]
        checks_left = 36

        for option in candidates(i, False):
            target = option["pose"]
            ok, blockers = step.check(i, target)
            if ok:
                if blockers and (checks_left == 0 or step.exhausted()):
                    continue
                mark = step.mark()
                step.assign(i, target)
                if push(tuple(blockers)):
                    if distance != 0 or target != poses[i]:
                        chosen.append((i, target, False))
                    break
                step.undo(mark)
                continue

            if (
                not option["turn"]
                or option["dist"] >= inf
                or checks_left == 0
                or step.exhausted()
                or (
                    target != desired
                    and (distance == 0 or (option["dist"] >= distance and not revisited))
                )
            ):
                continue
            if not step.sweepers(i, target):
                continue
            wait_ok, wait_blockers = step.check(i, poses[i])
            if not wait_ok or wait_blockers:
                continue
            mark = step.mark()
            outgoing = step.clear(i, target)
            if outgoing is not None and push(tuple(outgoing)):
                chosen.append((i, target, False))
                break
            step.undo(mark)
        else:
            return

    for i, target, displaced in chosen:
        key = (profile(i)[2], displaced)
        recent = departures.pop(key, [])
        recent.append(target)
        del recent[:-8]
        departures[key] = recent
        if len(departures) > 4096:
            departures.pop(next(iter(departures)))
