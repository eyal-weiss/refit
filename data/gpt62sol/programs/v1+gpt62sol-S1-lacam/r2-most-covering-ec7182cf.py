pair_hints = {}
pair_trials = {}
joint_hints = {}
detour_hints = {}
detour_trials = {}
endgame_trials = {}
traffic_hints = {}
traffic_trials = {}

calls = [0]
next_joint_attempt = [96]
next_detour_attempt = [512]
next_relief_attempt = [0]
next_fixed_pair_attempt = [0]
next_traffic_attempt = [0]
dense_progress = [0, None, 0]
endgame_schedule = [15, 0, 48]
crowd_profile = []


def generate(order, step, view) -> None:
    calls[0] += 1
    call = calls[0]
    n = step.n_agents
    fixed = sorted(step.constrained())
    dense = n >= 32
    large = n >= 64
    first_agent = order[0] if order else None

    if n >= 80 and not crowd_profile:
        agents = tuple(view.agents[i] for i in range(n))
        areas = tuple(agent["area"] for agent in agents)
        eligible = (
            all(agent["motion"] == "translate4" for agent in agents)
            and 1 in areas
            and sum(area > 1 for area in areas) >= 12
        )
        crowd_profile.append(areas if eligible else ())
    crowd_areas = crowd_profile[0] if crowd_profile else ()

    starts = None
    distances = None
    active = ()
    if large and not fixed:
        starts = tuple(step.pose(i) for i in range(n))
        distances = tuple(view.dist(i, pose) for i, pose in enumerate(starts))
        active = tuple(i for i, distance in enumerate(distances) if distance > 0)
        dense_progress[0] += 1
        progress = (sum(distances), len(active))
        if dense_progress[1] is None or progress < dense_progress[1]:
            dense_progress[1] = progress
            dense_progress[2] = dense_progress[0]

    stalled = large and dense_progress[0] - dense_progress[2] >= 48
    crowd_recovery = bool(crowd_areas) and stalled
    focus = set(order[:4]) if stalled and not fixed and dense_progress[0] % 4 else ()
    traffic_focus = tuple(order[:2]) if crowd_recovery and focus else ()
    planned_pair = bool(stalled and fixed and call < next_fixed_pair_attempt[0])
    repair_available = bool(focus)
    tried_hints = set() if crowd_areas else None
    splits = 0

    def put(cache, key, value, limit):
        if key not in cache and len(cache) >= limit:
            cache.pop(next(iter(cache)))
        cache[key] = value

    def pose_at(path, t):
        return path[min(t, len(path) - 1)]

    def push_blockers(blockers, depth):
        nonlocal splits
        pushed = False
        for j in blockers:
            if step.assigned(j) is None:
                if not push(j, depth):
                    if pushed:
                        splits += 1
                    return False
                pushed = True
        return True

    def retry_forced(pending, checks_left, clearance=False):
        def search(required, depth):
            nonlocal checks_left
            for k, i in enumerate(required):
                if step.assigned(i) is None:
                    break
            else:
                return True

            if depth >= 64 or checks_left == 0 or step.exhausted():
                return False

            tail = required[k + 1:]
            options = step.options(i)
            ranking = step.rank(i, options)
            if clearance:
                ranking = sorted(
                    (index for index in ranking if not options[index]["wait"]),
                    key=lambda index: (
                        sum(
                            step.assigned(j) is None
                            for j in options[index]["blocker_ids"]
                        ),
                        options[index]["dist"],
                    ),
                )

            for index in ranking:
                option = options[index]
                if option["wait"]:
                    continue
                if checks_left == 0 or step.exhausted():
                    return False
                checks_left -= 1
                pose = option["pose"]
                ok, blockers = step.check(i, pose)
                if ok:
                    mark = step.mark()
                    step.assign(i, pose)
                    remaining = tuple(blockers) + tail
                    if clearance and len(remaining) > 1:
                        remaining = tuple(dict.fromkeys(remaining))
                    if search(remaining, depth + 1):
                        return True
                    step.undo(mark)
            return False

        return search(pending, 0)

    def commit_move(i, pose, depth, repair=False):
        nonlocal repair_available
        ok, blockers = step.check(i, pose)
        if not ok:
            return False

        mark = step.mark()
        step.assign(i, pose)
        retry = repair and repair_available and bool(blockers)
        if retry:
            after_move = step.mark()
            previous_splits = splits
            wide = crowd_recovery and len(blockers) > 1

        if push_blockers(blockers, depth + 1):
            return True

        if retry and (wide or splits > previous_splits) and not step.exhausted():
            repair_available = False
            step.undo(after_move)
            if retry_forced(tuple(blockers), 54 if wide else 36, wide):
                return True

        step.undo(mark)
        return False

    def commit_pair(i, next_i, j, next_j):
        assigned_j = step.assigned(j)
        if assigned_j is not None and assigned_j != next_j:
            return False

        ok, blockers_i = step.check(i, next_i)
        if not ok:
            return False

        mark = step.mark()
        step.assign(i, next_i)
        blockers_j = ()
        if assigned_j is None:
            ok, blockers_j = step.check(j, next_j)
            if ok:
                step.assign(j, next_j)

        if ok and push_blockers(blockers_i, 1) and push_blockers(blockers_j, 1):
            return True
        step.undo(mark)
        return False

    def remember_pair(key, partner, moves):
        hints = pair_hints.get(key)
        if hints is None:
            hints = {}
            put(pair_hints, key, hints, 4096)
        put(hints, partner, moves, 4)

    def accept_paths(i, path_i, j, path_j):
        end = max(len(path_i), len(path_j)) - 1
        for t in range(end):
            next_i = pose_at(path_i, t + 1)
            next_j = pose_at(path_j, t + 1)
            if next_i != path_i[0] or next_j != path_j[0]:
                break
        else:
            return False

        if step.exhausted() or not commit_pair(i, next_i, j, next_j):
            return False

        for s in range(t + 1, min(end, t + 18)):
            here_i, here_j = pose_at(path_i, s), pose_at(path_j, s)
            next_i, next_j = pose_at(path_i, s + 1), pose_at(path_j, s + 1)
            if next_i != here_i or next_j != here_j:
                remember_pair((i, here_i), (j, here_j), (next_i, next_j))
                remember_pair((j, here_j), (i, here_i), (next_j, next_i))
        return True

    def route(i, start, reservation=None):
        distance = view.dist(i, start)
        if distance >= view.INF or step.exhausted():
            return None
        table = view.toolbox.new_table()
        if reservation is None:
            cap = min(512, max(96, 3 * distance + 32))
        else:
            leader, path = reservation
            table.add_path(leader, path)
            cap = min(640, max(128, 4 * distance + 3 * len(path) + 48))
        return table.path(i, start, cap=cap)

    def coordinate(i, target, blocker_ids):
        nonlocal planned_pair
        here = step.pose(i)
        dx, dy = target[0] - here[0], target[1] - here[1]

        for j in sorted(blocker_ids):
            if step.assigned(j) is not None:
                continue
            other = step.pose(j)
            trial = (i, here, target, j, other)
            if trial in pair_trials:
                continue
            options = step.options(j)
            first = next(iter(step.rank(j, options)), None)
            follow = (other[0] + dx, other[1] + dy, other[2])
            if first is None or options[first]["pose"] != follow:
                break
        else:
            return False

        planned_pair = True
        if stalled and fixed:
            next_fixed_pair_attempt[0] = call + 8
        put(pair_trials, trial, True, 8192)

        def try_leading(path_i):
            path_j = route(j, other, (i, path_i))
            return bool(path_j and accept_paths(i, path_i, j, path_j))

        tail = route(i, target)
        if tail and try_leading([here] + tail):
            return True

        path_j = route(j, other)
        if path_j:
            path_i = route(i, here, (j, path_j))
            if path_i and accept_paths(i, path_i, j, path_j):
                return True

        return bool(tail and try_leading([here, here, here] + tail))

    def commit_group(members, targets):
        if step.exhausted():
            return False
        for j, target in zip(members, targets):
            assigned = step.assigned(j)
            if assigned is not None and assigned != target:
                return False

        mark = step.mark()
        pending = []
        for j, target in zip(members, targets):
            if step.exhausted():
                step.undo(mark)
                return False
            if step.assigned(j) is None:
                ok, blockers = step.check(j, target)
                if not ok:
                    step.undo(mark)
                    return False
                step.assign(j, target)
                pending.extend(blockers)

        pending = tuple(dict.fromkeys(j for j in pending if step.assigned(j) is None))
        after_group = step.mark()
        if push_blockers(pending, 1):
            return True
        if pending and not step.exhausted():
            step.undo(after_group)
            if retry_forced(pending, 36, True):
                return True
        step.undo(mark)
        return False

    def try_traffic_hint(i, here):
        hint = traffic_hints.get((i, here))
        if hint is None:
            return False
        members, current, targets = hint
        if hint in tried_hints:
            return False
        if any(step.pose(j) != pose for j, pose in zip(members, current)):
            return False
        tried_hints.add(hint)
        return commit_group(members, targets)

    def plan_traffic(i, target, blocker_ids):
        direct = tuple(sorted(j for j in blocker_ids if step.assigned(j) is None))
        if not direct or step.exhausted():
            return False

        here = starts[i]
        trial = (i, here, target, tuple((j, starts[j]) for j in direct))
        if trial in traffic_trials:
            return False
        put(traffic_trials, trial, True, 2048)
        next_traffic_attempt[0] = call + 160

        tail = route(i, target)
        if not tail:
            return False
        lead = [here] + tail

        occupied = {}
        for j, pose in enumerate(starts):
            if j != i and step.assigned(j) is None:
                for cell in view.cells(j, pose):
                    occupied[cell] = j

        contact = dict.fromkeys(direct, 1)
        for t, pose in enumerate(lead[2:8], 2):
            for cell in view.cells(i, pose):
                j = occupied.get(cell)
                if j is not None and crowd_areas[j] > 1:
                    contact.setdefault(j, t)

        direct_set = set(direct)
        others = tuple(sorted(
            contact,
            key=lambda j: (j not in direct_set, contact[j], -crowd_areas[j], j),
        )[:3])
        members = (i,) + others
        if not any(crowd_areas[j] > 1 for j in members):
            return False

        current = tuple(starts[j] for j in members)
        for priority, first_path in (
            (members, lead),
            ((others[0], i) + others[1:], None),
            (members, [here, here] + lead),
        ):
            if step.exhausted():
                return False
            table = view.toolbox.new_table()
            paths = {}
            horizon = 1
            for index, j in enumerate(priority):
                if step.exhausted():
                    return False
                distance = distances[j]
                if distance >= view.INF:
                    break
                if index == 0 and first_path is not None:
                    path = first_path
                else:
                    cap = min(1100, max(240, 7 * distance + 6 * horizon + 64))
                    path = table.path(j, starts[j], cap=cap)
                if not path:
                    break
                paths[j] = path
                horizon = max(horizon, len(path))
                table.add_path(j, path)
            else:
                end = horizon - 1
                for t in range(1, min(end, 4) + 1):
                    targets = tuple(pose_at(paths[j], t) for j in members)
                    if targets != current:
                        break
                else:
                    continue

                if not commit_group(members, targets):
                    continue

                previous = targets
                for s in range(t + 1, min(end, t + 14) + 1):
                    following = tuple(pose_at(paths[j], s) for j in members)
                    if following != previous:
                        hint = (members, previous, following)
                        for j, pose, next_pose in zip(members, previous, following):
                            if j == i or pose != next_pose:
                                put(traffic_hints, (j, pose), hint, 4096)
                    previous = following
                return True

        return False

    def detour(i, here, distance, jam, options, ranking, relief):
        if call < next_detour_attempt[0] or step.exhausted():
            return False

        if relief:
            ids = sorted(jam, key=lambda j: (-view.agents[j]["area"], j))
            guards = []
            for j in ids:
                pose = step.pose(j)
                assigned = step.assigned(j)
                if assigned is None or assigned == pose:
                    guards.append((j, pose))
                    if len(guards) == 4:
                        break
            guards = tuple(guards)
        else:
            guards = tuple((j, step.pose(j)) for j in sorted(jam)[:4])

        if not guards:
            return False
        hold = 14 if relief else 8
        trial = (i, here, guards, hold)
        if trial in detour_trials:
            return False

        next_detour_attempt[0] = call + 128
        if relief:
            next_relief_attempt[0] = dense_progress[0] + 20
        put(detour_trials, trial, True, 4096)

        def held_table(length):
            table = view.toolbox.new_table()
            for j, pose in guards:
                table.hold(j, pose, length)
            return table

        def take(path):
            if (
                not path or len(path) < 2 or path[1] == here
                or step.exhausted() or not commit_move(i, path[1], 0)
            ):
                return False
            for t in range(1, min(8 if relief else 6, len(path) - 1)):
                if path[t] == path[t + 1]:
                    break
                put(detour_hints, (i, path[t]), (guards, path[t + 1]), 2048)
            return True

        table = held_table(hold)
        cap = min(640, max(224, 6 * distance + 96))
        path = table.path(i, here, cap=cap)
        if take(path):
            return True
        if not relief or step.exhausted():
            return False

        shifted = None
        attempts = 0
        for k in ranking:
            if attempts == 2 or step.exhausted():
                break
            option = options[k]
            target = option["pose"]
            if option["wait"] or option["dist"] >= view.INF:
                continue
            if not table.step_ok(i, here, target, 0):
                continue
            ok, _blockers = step.check(i, target)
            if not ok:
                continue
            if shifted is None:
                shifted = held_table(hold - 1)
            attempts += 1
            tail = shifted.path(i, target, cap=min(cap, 448))
            if not tail or (path and len(tail) > len(path) + 10):
                continue
            if len(tail) > 1 and (tail[1] == target or here in tail[1:3]):
                continue
            if take([here] + tail):
                return True
        return False

    def push(i, depth):
        if depth >= 64 or step.exhausted():
            return False

        jam = None
        relief = False
        if depth == 0:
            here = step.pose(i)
            if traffic_hints and try_traffic_hint(i, here):
                return True
            if step.exhausted():
                return False

            hints = pair_hints.get((i, here))
            if hints:
                for (j, other), (next_i, next_j) in hints.items():
                    if step.exhausted():
                        return False
                    if step.pose(j) == other and commit_pair(i, next_i, j, next_j):
                        return True

            hint = detour_hints.get((i, here))
            if hint is not None and not step.exhausted():
                guards, target = hint
                if all(step.pose(j) == pose for j, pose in guards):
                    if commit_move(i, target, 0):
                        return True

            here_dist = step.state(i)["dist"]
            relief = (
                i in focus and call >= next_detour_attempt[0]
                and dense_progress[0] >= next_relief_attempt[0]
            )
            regular_detour = dense and i == first_agent and call >= next_detour_attempt[0]
            if 0 < here_dist < view.INF and (relief or regular_detour):
                jam = set()

        options = step.options(i)
        ranking = step.rank(i, options)
        if relief and jam is not None:
            ranking = sorted(ranking, key=lambda k: options[k]["dist"] >= here_dist)

        if (
            depth == 0 and i in traffic_focus and call >= next_traffic_attempt[0]
            and 0 < here_dist < view.INF
        ):
            ranking = tuple(ranking)
            advances = [options[k] for k in ranking if options[k]["dist"] < here_dist]
            if advances and all(option["blocker_ids"] for option in advances):
                for option in advances:
                    if step.exhausted():
                        return False
                    if plan_traffic(i, option["pose"], option["blocker_ids"]):
                        return True
                    if call < next_traffic_attempt[0]:
                        break

        tried_detour = False
        for k in ranking:
            if step.exhausted():
                return False
            option = options[k]
            if option["wait"] and depth:
                continue

            pose = option["pose"]
            improves = depth == 0 and option["dist"] < here_dist
            if jam and not tried_detour:
                if (relief and not improves) or (option["wait"] and len(jam) >= 2):
                    tried_detour = True
                    if detour(i, here, here_dist, jam, options, ranking, relief):
                        return True
                    if step.exhausted():
                        return False

            if improves and not planned_pair and option["blocker_ids"]:
                if coordinate(i, pose, option["blocker_ids"]):
                    return True
                if step.exhausted():
                    return False

            if commit_move(i, pose, depth, improves and i in focus):
                return True
            if jam is not None and improves:
                jam.update(option["blocker_ids"])
        return False

    def save_joint(initial, paths):
        here = initial
        horizon = max(map(len, paths))
        for t in range(1, horizon):
            target = tuple(pose_at(path, t) for path in paths)
            if target != here:
                put(joint_hints, here, target, 1024)
            here = target
        return joint_hints.get(initial)

    def crossing_order(agents, crosses, distances):
        remaining = set(agents)
        priority = []
        while remaining:
            i = min(
                remaining,
                key=lambda j: (
                    sum(j in crosses[k] for k in remaining),
                    -len(crosses[j] & remaining),
                    -view.agents[j]["area"],
                    -distances[j],
                    j,
                ),
            )
            priority.append(i)
            remaining.remove(i)
        return tuple(priority)

    def plan_joint(initial):
        toolbox = view.toolbox
        empty = toolbox.new_table()
        distances = [view.dist(i, pose) for i, pose in enumerate(initial)]
        solo = []
        goals_at = {}
        for i, (pose, distance) in enumerate(zip(initial, distances)):
            if distance >= view.INF or step.exhausted():
                return None
            path = empty.path(i, pose, cap=min(1600, max(128, 6 * distance + 32)))
            if not path:
                return None
            solo.append(path)
            for cell in view.cells(i, path[-1]):
                goals_at.setdefault(cell, set()).add(i)

        crosses = [set() for i in range(n)]
        for i, path in enumerate(solo):
            for pose in path:
                for cell in view.cells(i, pose):
                    owners = goals_at.get(cell)
                    if owners:
                        crosses[i].update(owners)
            crosses[i].discard(i)

        candidates = [crossing_order(range(n), crosses, distances)]
        seen = set(candidates)
        for _attempt in range(5):
            if not candidates or step.exhausted():
                return None
            priority = candidates.pop(0)
            table = toolbox.new_table()
            paths = [None] * n
            horizon = 1
            for index, i in enumerate(priority):
                if step.exhausted():
                    return None
                if index == 0:
                    path = solo[i]
                else:
                    cap = min(3200, max(512, 12 * distances[i] + 16 * horizon + 128))
                    path = table.path(i, initial[i], cap=cap)
                    if not path:
                        break
                paths[i] = path
                table.add_path(i, path)
                horizon = max(horizon, len(path))
            else:
                return save_joint(initial, paths)

            first_conflict = next(
                (k for k, j in enumerate(priority[:index]) if j in crosses[i]),
                index,
            )
            for insertion in (first_conflict, 0, index - 1):
                if 0 <= insertion < index:
                    alternative = (
                        priority[:insertion]
                        + (i,)
                        + priority[insertion:index]
                        + priority[index + 1:]
                    )
                    if alternative not in seen:
                        seen.add(alternative)
                        candidates.append(alternative)
        return None

    def plan_endgame():
        toolbox = view.toolbox
        empty = toolbox.new_table()
        solo = {}
        for i in active:
            distance = distances[i]
            if distance >= view.INF or step.exhausted():
                return None
            path = empty.path(i, starts[i], cap=min(1200, max(192, 8 * distance + 64)))
            if not path:
                return None
            solo[i] = path

        goals_at = {}
        for i, pose in enumerate(starts):
            goal_pose = solo[i][-1] if i in solo else pose
            for cell in view.cells(i, goal_pose):
                goals_at.setdefault(cell, []).append(i)

        crosses = {}
        yielding = set()
        for i, path in solo.items():
            owners = set()
            for pose in path:
                for cell in view.cells(i, pose):
                    owners.update(goals_at.get(cell, ()))
            owners.discard(i)
            crosses[i] = owners
            yielding.update(j for j in owners if j not in solo)

        if len(active) + len(yielding) > 36:
            return None
        parked = tuple(i for i in range(n) if i not in solo and i not in yielding)
        yielding = sorted(yielding, key=lambda j: (-view.agents[j]["area"], j))

        def background():
            table = toolbox.new_table()
            for j in parked:
                table.add_path(j, [starts[j]])
            return table

        primary = crossing_order(active, crosses, distances)
        alternate = tuple(sorted(active, key=lambda i: (-distances[i], i)))

        for attempt in range(2):
            priority = primary if attempt == 0 else alternate
            if attempt and priority == primary:
                break

            table = background()
            paths = [[pose] for pose in starts]
            horizon = 1
            for i in priority:
                if step.exhausted():
                    return None
                cap = min(2400, max(384, 10 * distances[i] + 8 * horizon + 64))
                path = table.path(i, starts[i], cap=cap)
                if not path:
                    if attempt == 0 and i != priority[0]:
                        alternate = (i,) + tuple(j for j in priority if j != i)
                    break
                paths[i] = path
                table.add_path(i, path)
                horizon = max(horizon, len(path))
            else:
                if not yielding:
                    return save_joint(starts, paths)

                delays = (0, 2) if attempt == 0 else (1,)
                for delay in delays:
                    if step.exhausted():
                        return None
                    trial_paths = paths.copy()
                    trial_horizon = horizon + delay
                    if delay:
                        table = background()
                        for i in priority:
                            path = [starts[i]] * delay + paths[i]
                            trial_paths[i] = path
                            table.add_path(i, path)

                    for j in yielding:
                        if step.exhausted():
                            return None
                        cap = min(1800, max(320, 10 * trial_horizon + 120))
                        path = table.path(j, starts[j], cap=cap)
                        if not path:
                            break
                        trial_paths[j] = path
                        table.add_path(j, path)
                        trial_horizon = max(trial_horizon, len(path))
                    else:
                        return save_joint(starts, trial_paths)

        return None

    def apply_joint(targets):
        for i, target in enumerate(targets):
            assigned = step.assigned(i)
            if assigned is not None and assigned != target:
                return False

        def follow(i):
            if step.assigned(i) is not None:
                return True
            if step.exhausted():
                return False
            target = targets[i]
            ok, blockers = step.check(i, target)
            if not ok:
                return False
            step.assign(i, target)
            for j in blockers:
                if not follow(j):
                    return False
            return True

        mark = step.mark()
        for i in fixed:
            for j in step.blockers_of(i):
                if not follow(j):
                    step.undo(mark)
                    return False
        for i in order:
            if not follow(i):
                step.undo(mark)
                return False
        return True

    if 6 <= n <= 18:
        try_joint = (
            not fixed and next_joint_attempt[0] <= min(call, 100000)
            and not step.exhausted()
        )
        if joint_hints or try_joint:
            starts = tuple(step.pose(i) for i in range(n))
            targets = joint_hints.get(starts)
            if targets is None and try_joint:
                next_joint_attempt[0] = 4 * call
                targets = plan_joint(starts)
            if targets is not None and apply_joint(targets):
                return

    if large and starts is not None:
        targets = joint_hints.get(starts)
        if targets is not None and apply_joint(targets):
            return

        remaining = len(active)
        new_low = remaining < endgame_schedule[0]
        if (
            targets is None and 0 < remaining <= 14
            and (new_low or dense_progress[0] >= endgame_schedule[1])
            and starts not in endgame_trials and not step.exhausted()
        ):
            if new_low:
                endgame_schedule[0] = remaining
                endgame_schedule[2] = 48
            endgame_schedule[1] = dense_progress[0] + endgame_schedule[2]
            endgame_schedule[2] = min(384, endgame_schedule[2] * 2)
            put(endgame_trials, starts, True, 128)
            targets = plan_endgame()
            if targets is not None and apply_joint(targets):
                return

    if fixed:
        mark = step.mark()
        pushed_fixed = False
        for i in fixed:
            blockers = tuple(step.blockers_of(i))
            if not blockers:
                continue
            if push_blockers(blockers, 1):
                pushed_fixed = True
                continue

            step.undo(mark)
            if step.exhausted() or not (pushed_fixed or splits or crowd_recovery):
                return
            pending = tuple(dict.fromkeys(j for k in fixed for j in step.blockers_of(k)))
            wide = crowd_recovery and len(pending) > 1
            if not (pushed_fixed or splits or wide):
                return
            if stalled and len(pending) > 1:
                pending = tuple(sorted(pending, key=lambda j: -view.agents[j]["area"]))
            if not retry_forced(pending, 96 if wide else 72, wide):
                return
            break

    for i in order:
        if step.exhausted() or (step.assigned(i) is None and not push(i, 0)):
            return
