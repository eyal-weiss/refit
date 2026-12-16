memory = {}


def generate(order, step, view) -> None:
    if not order:
        return

    n = step.n_agents
    tick = step.time
    here = tuple(step.pose(i) for i in range(n))
    raw = [step.state(i)["dist"] for i in range(n)]
    priority = {i: k for k, i in enumerate(order)}
    fixed = tuple(step.constrained())
    toolbox = view.toolbox

    def select_parking(variant):
        domains = []
        owners = {}
        for i, agent in enumerate(view.agents):
            x, y, heading = agent["goal"]
            groups = {}
            for h in range(4) if heading is None else (heading,):
                pose = (x, y, h)
                if not view.fits(i, pose) or view.dist(i, pose) != 0:
                    continue
                cells = frozenset(view.cells(i, pose))
                groups.setdefault(cells, set()).add(pose)
            domains.append(list(groups.items()))
            for cells in groups:
                for cell in cells:
                    owners.setdefault(cell, set()).add(i)

        peers = [set() for _ in range(n)]
        for agents in owners.values():
            for i in agents:
                peers[i].update(agents - {i})
        full = [
            {pose for _, poses in groups for pose in poses}
            for groups in domains
        ]
        parking = full[:]
        unseen = {i for i in range(n) if peers[i]}
        while unseen:
            component = [min(unseen)]
            unseen.remove(component[0])
            for i in component:
                connected = sorted(peers[i] & unseen)
                unseen.difference_update(connected)
                component.extend(connected)

            choices = {}
            for i in component:
                def preference(group):
                    cells, poses = group
                    conflicts = sum(
                        not cells.isdisjoint(other)
                        for j in peers[i]
                        for other, _ in domains[j]
                    )
                    exits = max(len(view.neighbours(i, pose)) for pose in poses)
                    if variant == 0:
                        return conflicts, here[i] not in poses, -exits
                    heading_rank = min((pose[2] - variant) % 4 for pose in poses)
                    return here[i] not in poses, heading_rank, conflicts, -exits

                choices[i] = sorted(domains[i], key=preference)

            budget = 900

            def pack(remaining):
                nonlocal budget
                if not remaining:
                    return {}
                if budget <= 0:
                    return None
                budget -= 1
                i = min(remaining, key=lambda j: (len(remaining[j]), -len(peers[j]), j))
                for cells, poses in remaining[i]:
                    next_domains = {}
                    for j, groups in remaining.items():
                        if j == i:
                            continue
                        if j in peers[i]:
                            groups = [
                                group for group in groups
                                if cells.isdisjoint(group[0])
                            ]
                        if not groups:
                            break
                        next_domains[j] = groups
                    else:
                        result = pack(next_domains)
                        if result is not None:
                            result[i] = [(cells, poses)]
                            return result
                return None

            packed = pack(choices) if len(component) <= 160 else None
            if packed is None:
                continue
            for i in sorted(component):
                for cells, poses in choices[i]:
                    if all(
                        cells.isdisjoint(other)
                        for j in peers[i]
                        for other, _ in packed[j]
                    ):
                        packed[i].append((cells, poses))
                parking[i] = {pose for _, poses in packed[i] for pose in poses}
        return parking, full

    if "parking" not in memory:
        memory["parking"], memory["full"] = select_parking(0)
        memory["guides"] = {}
        memory["area"] = [agent["area"] for agent in view.agents]

    if memory.get("tick") != tick - 1 or "run" not in memory:
        memory["run"] = {
            "recent": [[] for _ in range(n)],
            "idle": [0] * n,
            "retry": [tick] * n,
            "attempts": [0] * n,
            "rescues": [0] * n,
            "round": 0,
            "bulk_round": 0,
            "trouble": [],
            "rescue_at": tick,
            "seen": {},
            "intent": {},
        }

    memory["tick"] = tick
    run = memory["run"]
    schedule = run.pop("schedule", None)
    previous_intent = run["intent"]
    intent = {}
    run["intent"] = intent
    recent = run["recent"]
    idle = run["idle"]
    attempts = run["attempts"]
    retry = run["retry"]
    area = memory["area"]

    active = {}
    age = 0
    start_tick = tick
    if schedule is not None and not fixed:
        start_tick, paths, expected = schedule
        if expected == here:
            age = tick - start_tick
            active = {i: path for i, path in paths.items() if age + 1 < len(path)}

    for i, pose in enumerate(here):
        trail = recent[i]
        idle[i] = idle[i] + 1 if trail and trail[-1] == pose else 0
        trail.append(pose)
        if len(trail) > 20:
            del trail[0]

    progress = raw.count(0), -sum(min(d, view.INF) for d in raw)
    if "best" not in run or progress > run["best"]:
        run["best"] = progress
        run["progress_tick"] = tick
    stalled = tick - run["progress_tick"]
    seen = run["seen"]
    last, count = seen.pop(here, (tick - 30, 0))
    repeats = count + 1 if tick - last <= 22 else 1
    seen[here] = tick, repeats
    if len(seen) > 28:
        del seen[next(iter(seen))]

    wide = (
        not fixed and tick >= run["rescue_at"]
        and (stalled >= 11 or repeats >= 3)
    )
    round_index = run["round"]
    if wide and not active and stalled >= 36 and round_index % 6 == 5:
        memory["parking"], memory["full"] = select_parking(1 + round_index // 6)
        memory["guides"].clear()

    parking = memory["parking"]
    full = memory["full"]
    guides = memory["guides"]

    def parked(i):
        return raw[i] == 0 and (not parking[i] or here[i] in parking[i])

    def guide_for(i):
        if i not in guides:
            guide = dict.fromkeys(sorted(parking[i]), 0)
            frontier = list(guide)
            reversible = view.agents[i]["motion"] in (
                "forward_backward_rotate", "translate4"
            )
            for depth in range(1, 13):
                following = []
                for pose in frontier:
                    for neighbor in view.neighbours(i, pose):
                        if neighbor in guide:
                            continue
                        if reversible or pose in view.neighbours(i, neighbor):
                            guide[neighbor] = depth
                            following.append(neighbor)
                    if len(guide) >= 640:
                        break
                if not following or len(guide) >= 640:
                    break
                frontier = following
            guides[i] = guide
        return guides[i]

    def distance(i, pose, native):
        if parking[i] == full[i] or native > 10:
            return native
        return guide_for(i).get(pose, max(13, native + 3))

    def make_table(paths):
        table = toolbox.new_table()
        horizon = 0
        for i, path in paths.items():
            table.add_path(i, path)
            horizon = max(horizon, len(path) - 1)
        return table, horizon

    def legal_path(table, i, path, offset=0):
        return all(
            table.step_ok(i, path[t], path[t + 1], offset + t)
            for t in range(len(path) - 1)
        )

    def can_park(table, i, pose, arrival, horizon):
        end = max(arrival, horizon)
        return all(
            table.step_ok(i, pose, pose, t)
            for t in range(end, arrival - 1, -1)
        )

    def goal_path(table, i, horizon, cap):
        path = table.path(i, here[i], cap)
        if not path or not parking[i] or path[-1] in parking[i]:
            return path

        guide = guide_for(i)
        joins = [
            k for k in range(max(0, len(path) - 16), len(path))
            if path[k] in guide
        ]
        for k in sorted(joins, key=lambda k: (k + guide[path[k]], -k))[:7]:
            tested = set()
            for variant in range(4):
                suffix = [path[k]]
                while guide[suffix[-1]]:
                    pose = suffix[-1]
                    choices = sorted(
                        p for p in view.neighbours(i, pose)
                        if guide.get(p) == guide[pose] - 1
                    )
                    if not choices:
                        break
                    suffix.append(choices[(variant + len(suffix) - 1) % len(choices)])
                key = tuple(suffix)
                if suffix[-1] not in parking[i] or key in tested:
                    continue
                tested.add(key)
                for delay in (0, 1):
                    tail = [suffix[0]] * delay + suffix
                    arrival = k + len(tail) - 1
                    if (legal_path(table, i, tail, k)
                            and can_park(table, i, tail[-1], arrival, horizon)):
                        return path[:k] + tail
        return None

    footprint_owner = {}
    footprint_buckets = {}

    def add_contacts(i, path, waiting, deadlines):
        if not waiting or len(path) < 2:
            return
        if not footprint_owner:
            for j, pose in enumerate(here):
                for x, y in view.cells(j, pose):
                    footprint_owner[x, y] = j
                    footprint_buckets.setdefault((x // 6, y // 6), set()).add(j)

        isolated = None
        agent = view.agents[i]
        reach = agent["length"] + agent["width"] + 1
        for t in range(len(path) - 1):
            a, b = path[t], path[t + 1]
            if a == b:
                continue
            if a[2] == b[2]:
                for cell in view.cells(i, b):
                    j = footprint_owner.get(cell)
                    if j in waiting and t < deadlines.get(j, len(path)):
                        deadlines[j] = t
                continue

            nearby = set()
            for x in range((min(a[0], b[0]) - reach) // 6,
                           (max(a[0], b[0]) + reach) // 6 + 1):
                for y in range((min(a[1], b[1]) - reach) // 6,
                               (max(a[1], b[1]) + reach) // 6 + 1):
                    nearby.update(footprint_buckets.get((x, y), ()))
            for j in sorted(nearby & waiting):
                if t >= deadlines.get(j, len(path)):
                    continue
                if isolated is None:
                    isolated = toolbox.new_table()
                    isolated.add_path(i, path)
                if not isolated.step_ok(j, here[j], here[j], t):
                    deadlines[j] = t

    def siding_paths(i, deep):
        paths = [[here[i]]]
        visited = {here[i]}
        limit = 210 if deep else 90
        depth = 11 if deep else 7
        for path in paths:
            if len(path) > depth or len(paths) >= limit:
                break
            neighbors = view.neighbours(i, path[-1])
            if deep and round_index % 2:
                neighbors = reversed(neighbors)
            for pose in neighbors:
                if pose in visited:
                    continue
                visited.add(pose)
                paths.append(path + [pose])
                if len(paths) >= limit:
                    break

        def preference(path):
            change = view.dist(i, path[-1]) - raw[i]
            return 4 * len(path) + max(-4, min(8, change))

        return sorted(paths[1:], key=preference)[:100 if deep else 48]

    def coordinate(base, focal, waiting, cap, deep):
        waiting = set(waiting)
        grace = (4, 8, 2, 6, 10, 3)[round_index % 6] if deep else (
            2 + (attempts[focal] + focal) % 4
        )
        for release in (grace, 1) if deep else (grace,):
            loose, horizon = make_table(base)
            for j in sorted(waiting):
                loose.hold(j, here[j], release)
            path = goal_path(loose, focal, max(horizon, release), cap)
            if path and len(path) > 1:
                break
        else:
            return None

        deadlines = {}
        add_contacts(focal, path, waiting, deadlines)
        if deep and deadlines:
            delay = (0, 4, 0, 6, 3, 8)[round_index % 6]
            delayed = [here[focal]] * delay + path
            if (delay and legal_path(loose, focal, delayed)
                    and can_park(loose, focal, delayed[-1], len(delayed) - 1, horizon)):
                path = delayed
                deadlines.clear()
                add_contacts(focal, path, waiting, deadlines)

        proposal = dict(base)
        proposal[focal] = path
        work = 16 if deep else 8
        depth_limit = 12 if deep else 7
        best_prefix = None
        prefix_key = None
        sidings = {}
        initial = distance(focal, here[focal], raw[focal])

        def remember_prefix(paths, threats):
            nonlocal best_prefix, prefix_key
            end = min(min(threats.values()), len(path) - 1, 14)
            if end < 2:
                return
            pose = path[end]
            gain = initial - distance(focal, pose, view.dist(focal, pose))
            if gain < 2 or pose in recent[focal][-8:]:
                return
            key = gain, -end
            if prefix_key is None or key > prefix_key:
                prefix_key = key
                best_prefix = {
                    i: candidate[:end + 1]
                    for i, candidate in paths.items() if len(candidate) > 1
                }

        def alternatives(i, paths, threats):
            deadline = threats[i]
            cap_i = min(
                2700 if deep else 1200,
                (550 if deep else 300) + 24 * min(raw[i], 90),
            )
            yielded = set()
            delays = (0, min(2, deadline), min(5 if deep else 3, deadline))
            for soft in (False, True):
                if work <= 0 or step.exhausted():
                    return
                table, horizon = make_table(paths)
                for j in sorted(waiting):
                    if j == i or j in paths:
                        continue
                    if soft or j in threats:
                        hold = min(3, threats.get(j, 2) + 1) if deep and soft else 1
                        table.hold(j, here[j], hold)
                    else:
                        table.add_path(j, [here[j]])

                if raw[i] < view.INF:
                    candidate = goal_path(table, i, horizon, cap_i)
                    if candidate and len(candidate) > 1:
                        key = tuple(candidate)
                        if key not in yielded:
                            yielded.add(key)
                            yield candidate

                if i not in sidings:
                    sidings[i] = siding_paths(i, deep)
                found = 0
                for siding in sidings[i]:
                    if work <= 0 or step.exhausted():
                        return
                    for delay in dict.fromkeys(delays):
                        candidate = [here[i]] * delay + siding
                        arrival = len(candidate) - 1
                        if (not table.step_ok(i, candidate[-1], candidate[-1],
                                              max(arrival, horizon))
                                or not legal_path(table, i, candidate)
                                or not can_park(table, i, candidate[-1], arrival, horizon)):
                            continue
                        key = tuple(candidate)
                        if key not in yielded:
                            yielded.add(key)
                            yield candidate
                            found += 1
                            break
                    if found >= (2 if deep else 1):
                        break

        def repair(paths, threats, depth):
            nonlocal work
            if not threats:
                return paths
            if deep:
                remember_prefix(paths, threats)
            if work <= 0 or depth >= depth_limit or step.exhausted():
                return None

            i = min(threats, key=lambda j: (threats[j], -area[j], priority[j]))
            remaining = waiting.difference(paths, (i,))
            for candidate in alternatives(i, paths, threats):
                work -= 1
                extended = dict(paths)
                extended[i] = candidate
                pending = dict(threats)
                del pending[i]
                add_contacts(i, candidate, remaining, pending)
                result = repair(extended, pending, depth + 1)
                if result is not None:
                    return result
                if work <= 0:
                    break
            return None

        result = repair(proposal, deadlines, 0)
        return result if result is not None else best_prefix

    def prioritized_plan():
        epoch = run["bulk_round"]
        run["bulk_round"] = epoch + 1
        trouble = run["trouble"]

        def planning_key(i):
            promoted = i in trouble
            if epoch % 3 == 1:
                return not promoted, parked(i), -area[i], raw[i], priority[i]
            if epoch % 3 == 2:
                tie = ((i + 1) * 1009 + epoch * 313) % 1031
                return not promoted, parked(i), -area[i], tie, priority[i]
            return not promoted, parked(i), -area[i], -raw[i], priority[i]

        pending = sorted(order, key=planning_key)
        paths = {}
        table = toolbox.new_table()
        horizon = 0
        cap = max(800, min(4300, 48000 // n))
        run["trouble"] = []
        for k, i in enumerate(pending):
            if step.exhausted():
                return None
            path = goal_path(table, i, horizon, cap)
            if path and len(path) > 1 and path[1][2] != here[i][2] and k + 1 < n:
                guard = toolbox.new_table()
                for j in pending[k + 1:]:
                    guard.hold(j, here[j], 1)
                if not guard.step_ok(i, here[i], path[1], 0):
                    for j, previous in paths.items():
                        guard.add_path(j, previous)
                    path = goal_path(guard, i, horizon, cap)
            if not path:
                run["trouble"] = [i]
                return None
            paths[i] = path
            table.add_path(i, path)
            horizon = max(horizon, len(path) - 1)

        return {i: path for i, path in paths.items() if len(path) > 1}

    def replay(paths, offset, origin):
        wanted = list(here)
        for i, path in paths.items():
            wanted[i] = path[offset + 1]

        mark = step.mark()
        for root in order:
            if wanted[root] == here[root] or step.assigned(root) is not None:
                continue
            pending = [root]
            while pending:
                i = pending.pop()
                assigned = step.assigned(i)
                if assigned is not None:
                    if assigned == wanted[i]:
                        continue
                    step.undo(mark)
                    return False
                if wanted[i] == here[i] or step.exhausted():
                    step.undo(mark)
                    return False
                ok, blockers = step.check(i, wanted[i])
                if not ok:
                    step.undo(mark)
                    return False
                step.assign(i, wanted[i])
                pending.extend(sorted(blockers, key=priority.get, reverse=True))

        run["schedule"] = origin, paths, tuple(wanted)
        return True

    if not fixed:
        candidates = [
            i for i in order
            if i not in active and raw[i] < view.INF and not parked(i)
        ]
        due = sorted(
            (i for i in candidates if tick >= retry[i]),
            key=lambda i: (retry[i], priority[i] - 3 * area[i], -raw[i]),
        )
        if candidates and (due or wide) and not step.exhausted():
            paths = {i: path[age:] for i, path in active.items()}
            coordinated = False
            tested_bulk = False
            if wide:
                run["round"] += 1
                run["rescue_at"] = tick + 4
                if not paths and round_index % 3 == 1:
                    tested_bulk = True
                    proposal = prioritized_plan()
                    if proposal and replay(proposal, 0, tick):
                        return

                focal = min(candidates, key=lambda i: (
                    8 * run["rescues"][i] - 3 * area[i] - min(7, idle[i]),
                    priority[i],
                ))
                run["rescues"][focal] += 1
                cap = min(4800, 1400 + 55 * raw[focal] + 180 * run["rescues"][focal])
                waiting = [j for j in order if j != focal and j not in paths]
                proposal = coordinate(paths, focal, waiting, cap, True)
                coordinated = True
                if proposal and replay(proposal, 0, tick):
                    return

            for i in due[:2 if wide else 4]:
                if step.exhausted():
                    break
                if i in paths:
                    continue
                waiting = [j for j in order if j != i and j not in paths]
                table, horizon = make_table(paths)
                for j in waiting:
                    table.add_path(j, [here[j]])
                attempts[i] += 1
                cap = min(2100, 400 + 25 * raw[i] + 120 * min(attempts[i], 4))
                path = goal_path(table, i, horizon, cap)
                if path and len(path) > 1:
                    paths[i] = path
                    retry[i] = tick
                    continue
                if not coordinated and (not paths or attempts[i] >= 2 or idle[i] >= 4):
                    coordinated = True
                    proposal = coordinate(paths, i, waiting, cap, False)
                    if proposal:
                        paths = proposal
                        retry[i] = tick
                        continue
                retry[i] = tick + 3 + min(attempts[i], 7)

            if paths and replay(paths, 0, tick):
                return
            if not paths and not tested_bulk and (tick == 0 or wide) and not step.exhausted():
                proposal = prioritized_plan()
                if proposal and replay(proposal, 0, tick):
                    return
        elif active and replay(active, age, start_tick):
            return

    exploring = stalled >= 18 or repeats >= 3
    ranked = {}
    current_dist = {}
    allowance = 0

    def options_for(i, required):
        key = i, required
        if key not in ranked:
            options = step.options(i)
            current_dist[i] = distance(i, here[i], raw[i])
            old = previous_intent.get(i)
            target = old[1] if old is not None and old[0] == here[i] else None
            trail = recent[i][:-1] if exploring else recent[i][-10:-1]

            def score(k):
                option = options[k]
                pose = option["pose"]
                value = distance(i, pose, option["dist"])
                cost = 12 * value + (5 if required else 2) * option["blockers"]
                if option["wait"]:
                    cost += 5 + min(34 if exploring else 20, 3 * idle[i])
                else:
                    visits = trail.count(pose)
                    cost += min(48, 15 * visits) if exploring else min(21, 7 * visits)
                    cost += int(option["turn"] and area[i] > 1)
                return pose != target, cost

            ranked[key] = [
                options[k] for k in sorted(step.rank(i, options), key=score)
                if not required or not options[k]["wait"]
            ]
        return ranked[key]

    def blocker_key(i):
        return -area[i], priority[i]

    def settle(pending, depth):
        for k, i in enumerate(pending):
            if step.assigned(i) is None:
                if depth >= 64 or allowance <= 0 or step.exhausted():
                    return False
                return push(i, pending[k + 1:], depth, True, False)
        return True

    def commit(i, pose, blockers, pending, depth):
        if not blockers and not pending:
            step.assign(i, pose)
            return True
        mark = step.mark()
        step.assign(i, pose)
        queue = tuple(sorted(blockers, key=blocker_key)) + pending
        if settle(queue, depth + 1):
            return True
        step.undo(mark)
        return False

    def prepare_exit(i, target, blocker):
        nonlocal allowance
        if allowance <= 0 or step.exhausted() or step.assigned(blocker) is not None:
            return False
        allowance -= 1
        ok, blockers = step.check(i, here[i])
        if not ok or blockers:
            return False

        cells = set(view.cells(i, target))
        mark = step.mark()
        step.assign(i, here[i])
        for option in options_for(blocker, True):
            if allowance <= 0 or step.exhausted():
                break
            pose = option["pose"]
            if not any(
                neighbor[:2] != pose[:2]
                and cells.isdisjoint(view.cells(blocker, neighbor))
                for neighbor in view.neighbours(blocker, pose)
            ):
                continue
            allowance -= 1
            ok, blockers = step.check(blocker, pose)
            if ok and commit(blocker, pose, blockers, (), 1):
                intent[i] = here[i], target
                return True
        step.undo(mark)
        return False

    def push(i, pending, depth, required, force_move):
        nonlocal allowance
        setup = None
        for option in options_for(i, required or force_move):
            if allowance <= 0 or step.exhausted():
                return False
            pose = option["pose"]
            improves = distance(i, pose, option["dist"]) < current_dist[i]
            wants = previous_intent.get(i) == (here[i], pose)
            if setup is not None and not improves and not wants:
                if prepare_exit(i, *setup):
                    return True
                setup = None
                if allowance <= 0 or step.exhausted():
                    return False

            allowance -= 1
            ok, blockers = step.check(i, pose)
            if ok:
                if commit(i, pose, blockers, pending, depth):
                    return True
                if (not required and not force_move and improves and not option["turn"]
                        and len(blockers) == 1 and idle[i] >= 1 and setup is None):
                    setup = pose, blockers[0]
            elif (not required and not force_move and option["turn"]
                  and (improves or wants or exploring)
                  and allowance > 0 and not step.exhausted()
                  and step.sweepers(i, pose)):
                allowance -= 1
                wait_ok, wait_blockers = step.check(i, here[i])
                if not wait_ok or wait_blockers:
                    continue
                mark = step.mark()
                sweepers = step.clear(i, pose)
                if sweepers is not None and settle(tuple(sorted(sweepers, key=blocker_key)), 1):
                    intent[i] = here[i], pose
                    return True
                step.undo(mark)

        return setup is not None and prepare_exit(i, *setup)

    if fixed:
        mark = step.mark()
        forced = {j for i in fixed for j in step.blockers_of(i)}
        allowance = min(180, 36 + 5 * n)
        if not settle(tuple(sorted(forced, key=blocker_key)), 1):
            step.undo(mark)
            return

    mark = step.mark()
    for i in order:
        if step.exhausted():
            return
        if step.assigned(i) is None and not parked(i):
            allowance = min(135, 28 + 4 * n)
            push(i, (), 0, False, False)

    if any(step.assigned(i) not in (None, here[i]) for i in order):
        return
    if all(parked(i) for i in order):
        return

    step.undo(mark)
    for i in order:
        if step.exhausted():
            return
        if step.assigned(i) is None and not parked(i):
            allowance = min(90, 20 + 3 * n)
            if push(i, (), 0, False, True):
                return
