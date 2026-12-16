import random
from collections import deque


memory = {}
parking = {}


def generate(order, step, view) -> None:
    now = step.time
    n = step.n_agents
    order = tuple(order)
    current = tuple(step.pose(i) for i in range(n))
    states = tuple(step.state(i) for i in range(n))
    distance = tuple(s["dist"] for s in states)
    active = {i for i, s in enumerate(states) if not s["at_goal"]}
    constrained = tuple(step.constrained())

    if memory.get("time") != now - 1:
        memory.clear()
    memory["time"] = now
    if not active and not constrained:
        return

    history = memory.setdefault("history", deque(maxlen=12))
    repeats = history.count(current)
    history.append(current)
    progress = (n - len(active), -sum(distance))
    if "best_progress" not in memory or progress > memory["best_progress"]:
        memory["best_progress"] = progress
        memory["progress_time"] = now
    stalled = now - memory["progress_time"]
    escape = min(6, max(2 * min(2, repeats), (stalled - 3) // 4))

    origin, previous, reservation, horizon = memory.get(
        "schedule", (now, {}, None, 0)
    )
    offset = now - origin
    routes = {
        i: path for i, path in previous.items()
        if path[min(offset, len(path) - 1)] == current[i]
    }
    lost = len(routes) != len(previous)

    def goal_domains():
        if parking:
            return parking["bodies"], parking["contacts"], parking["domains"]

        bodies = []
        owners = {}
        for i in range(n):
            x, y, heading = view.agents[i]["goal"]
            headings = range(4) if heading is None else (heading,)
            footprints = {}
            for h in headings:
                pose = (x, y, h)
                if view.fits(i, pose):
                    body = frozenset(view.cells(i, pose))
                    footprints[pose] = body
                    for cell in body:
                        owners.setdefault(cell, set()).add(i)
            bodies.append(footprints)

        contacts = [set() for i in range(n)]
        for group in owners.values():
            for i in group:
                contacts[i].update(group - {i})
        parking["bodies"] = bodies
        parking["contacts"] = tuple(tuple(sorted(ids)) for ids in contacts)
        parking["domains"] = tuple(
            tuple(dict.fromkeys(footprints.values())) for footprints in bodies
        )
        return parking["bodies"], parking["contacts"], parking["domains"]

    def remaining_paths(paths, age):
        return {
            i: path[min(age, len(path) - 1):]
            for i, path in paths.items()
        }

    def route_score(paths, age):
        return (
            sum(i in active for i in paths),
            len(paths),
            -sum(max(0, len(path) - 1 - age) for path in paths.values()),
        )

    if not constrained and active and len(routes) < n and (
        now >= memory.get("retry", now) or (lost and len(previous) == n)
    ):
        bodies, contacts, initial_domains = goal_domains()
        area = tuple(a["area"] for a in view.agents)
        cap = min(7200, max(1600, 3 * view.width * view.height + 700))
        trial = memory.get("trial", 0)
        pressure = memory.get("pressure", ())
        rng = random.Random((now + 1) * 1000003 + n * 1009 + view.width * 31 + view.height)

        def park(i, path, table, domains, last_reserved):
            end = path[-1]
            neighbors = tuple(j for j in contacts[i] if j in domains)

            def cost(body):
                victims = []
                loss = 0
                for j in neighbors:
                    domain = domains[j]
                    hits = sum(not body.isdisjoint(other) for other in domain)
                    if hits == len(domain):
                        victims.append(j)
                    loss += 12 * hits // len(domain)
                return victims, loss

            victims, best_cost = cost(bodies[i][end])
            if not best_cost or len(bodies[i]) == 1:
                return (None, victims) if victims else (path, ())
            best = None if victims else path
            arrival = len(path) - 1
            start_times = tuple(dict.fromkeys(
                (arrival, min(arrival + 1, max(arrival, last_reserved)),
                 max(arrival, last_reserved))
            ))
            first_moves = view.neighbours(i, end)

            for direction in (-1, 1):
                first = (end[0], end[1], (end[2] + direction) % 4)
                if first not in first_moves:
                    continue
                opposite = (end[0], end[1], (end[2] + 2) % 4)
                for turns in ((first,), (first, opposite)):
                    target = turns[-1]
                    if target not in bodies[i]:
                        continue
                    blocked, loss = cost(bodies[i][target])
                    if blocked:
                        continue
                    if len(turns) == 2 and target not in view.neighbours(i, first):
                        continue
                    for start in start_times:
                        finish = start + len(turns)
                        score = loss + 3 * (finish - arrival)
                        if best is not None and score >= best_cost:
                            continue
                        if not all(
                            table.step_ok(i, a, b, start + k)
                            for k, (a, b) in enumerate(zip((end,) + turns, turns))
                        ):
                            continue
                        if all(
                            table.step_ok(i, target, target, t)
                            for t in range(finish, max(finish, last_reserved) + 1)
                        ):
                            best = path + [end] * (start - arrival) + list(turns)
                            best_cost = score
            return (None, victims) if best is None else (best, ())

        def plan(sequence, hold, fixed):
            table = view.toolbox.new_table()
            for i in range(n):
                if i not in fixed:
                    table.hold(i, current[i], hold)

            domains = dict(enumerate(initial_domains))
            paths = {}
            failures = []
            last_reserved = hold - 1

            def reserve(i, path):
                nonlocal last_reserved
                table.add_path(i, path)
                paths[i] = path
                last_reserved = max(last_reserved, len(path) - 1)
                body = bodies[i][path[-1]]
                del domains[i]
                for j in contacts[i]:
                    if j in domains:
                        domains[j] = tuple(
                            other for other in domains[j] if body.isdisjoint(other)
                        )

            for i, path in fixed.items():
                reserve(i, path)
            for i in sequence:
                if i in fixed:
                    continue
                if distance[i] >= view.INF or not domains[i]:
                    failures.append(i)
                    continue
                path = table.path(i, current[i], cap)
                if not path:
                    failures.append(i)
                    continue
                path, victims = park(i, list(path), table, domains, last_reserved)
                if path is None:
                    failures.extend(victims)
                    failures.append(i)
                else:
                    reserve(i, path)
            return paths, tuple(dict.fromkeys(failures))

        def planning_order(mode, failures):
            lead = {i: k for k, i in enumerate(failures)}
            sequence = list(order)
            if mode == 3:
                rng.shuffle(sequence)

            def key(i):
                prefix = (lead.get(i, n), i not in active)
                if mode == 0 or mode == 5:
                    return prefix + (-area[i], -len(contacts[i]), -distance[i])
                if mode == 2:
                    return prefix + (-distance[i], -area[i])
                if mode == 4:
                    return prefix + (len(initial_domains[i]), -distance[i])
                return prefix

            sequence.sort(key=key)
            return sequence

        best = None
        best_score = route_score(routes, offset)
        if routes and any(i in active for i in routes):
            fixed = remaining_paths(routes, offset)
            repair_order = planning_order(1, pressure)
            candidate, failures = plan(repair_order, 1, fixed)
            score = route_score(candidate, 0)
            if score > best_score:
                best, best_score = candidate, score
            pressure = failures

        attempts = (3 if n <= 32 else 2) if trial == 0 else (
            2 if n <= 32 and escape >= 2 else 1
        )
        for _ in range(attempts):
            if best is not None and len(best) == n:
                break
            mode = trial % 6
            sequence = planning_order(mode, pressure)
            candidate, pressure = plan(sequence, (3, 2, 5, 2, 1, 8)[mode], {})
            trial += 1
            score = route_score(candidate, 0)
            if score > best_score or (
                escape >= 2 and candidate and score == best_score and best is None
            ):
                best, best_score = candidate, score

        if best is not None:
            routes = best
            origin, offset = now, 0
            lost = True
        memory["trial"] = trial
        memory["pressure"] = pressure
        memory["retry"] = now + (5 if escape >= 2 else 7)

    if lost:
        routes = remaining_paths(routes, offset)
        origin, offset = now, 0
        horizon = max((len(path) - 1 for path in routes.values()), default=0)
        reservation = None
    memory["schedule"] = (origin, routes, reservation, horizon)

    hints = {
        i: path[min(offset + 1, len(path) - 1)] for i, path in routes.items()
    }
    previous_turns = memory.get("turns", {})
    prepared_turns = {}
    memory["turns"] = prepared_turns
    rank = {i: k for k, i in enumerate(order)}
    area = tuple(a["area"] for a in view.agents)
    ranked = {}
    reserve_time = min(offset, horizon)

    def ordered_blockers(ids):
        return tuple(sorted(ids, key=lambda j: (-area[j], rank[j])))

    def fallback(i):
        nonlocal reservation
        if i in ranked:
            return ranked[i]

        options = step.options(i)
        indices = tuple(step.rank(i, options))
        if routes and reservation is None:
            reservation = view.toolbox.new_table()
            for j, path in routes.items():
                reservation.add_path(j, path)

        def score(item):
            baseline_rank, k = item
            option = options[k]
            pose = option["pose"]
            risk = 0
            if reservation is not None:
                if not reservation.step_ok(i, current[i], pose, reserve_time):
                    risk = 5
                elif i not in routes or option["wait"] or option["turn"]:
                    lookahead = min(4, horizon - reserve_time)
                    for delta in range(1, lookahead + 1):
                        if not reservation.step_ok(i, pose, pose, reserve_time + delta):
                            risk = 5 - delta
                            break

            if option["wait"] and i not in active and risk == 0:
                return risk, -1, baseline_rank
            if not escape:
                return risk, 0, baseline_rank

            visits = sum(poses[i] == pose for poses in history)
            penalty = min(escape, visits)
            if option["wait"]:
                penalty += escape
            return risk, option["dist"] + penalty, baseline_rank

        ranked[i] = tuple(
            options[k] for _, k in sorted(enumerate(indices), key=score)
        )
        return ranked[i]

    def choices(i, pushed, scripted):
        hint = hints.get(i)
        if scripted:
            if hint is not None and (not pushed or hint != current[i]):
                yield hint, False
            return

        staged = previous_turns.get(i)
        turn = staged[1] if staged is not None and staged[0] == current[i] else None
        preferred = (turn, hint) if hint == current[i] else (hint, turn)
        used = set()
        for pose in preferred:
            if pose is None or pose in used or (pushed and pose == current[i]):
                continue
            used.add(pose)
            can_clear = not pushed and pose[:2] == current[i][:2] and pose != current[i]
            yield pose, can_clear

        for option in fallback(i):
            pose = option["pose"]
            if pose in used or (pushed and option["wait"]):
                continue
            can_clear = not pushed and option["turn"] and (
                option["dist"] < distance[i]
                or (i in active and escape >= 3 and option["dist"] <= distance[i] + 1)
            )
            yield pose, can_clear

    def resolve(pending, depth, scripted):
        for k, j in enumerate(pending):
            if step.assigned(j) is None:
                if depth >= 96 or step.exhausted():
                    return False
                return place(j, pending[k + 1:], True, depth, scripted)
        return True

    def place(i, pending, pushed, depth, scripted):
        for pose, can_clear in choices(i, pushed, scripted):
            if step.exhausted():
                return False
            ok, blockers = step.check(i, pose)
            if ok:
                mark = step.mark()
                step.assign(i, pose)
                if resolve(ordered_blockers(blockers) + pending, depth + 1, scripted):
                    return True
                step.undo(mark)
            elif can_clear and not step.exhausted() and step.sweepers(i, pose):
                mark = step.mark()
                displaced = step.clear(i, pose)
                if displaced is not None and resolve(
                    ordered_blockers(displaced) + pending, depth + 1, False
                ):
                    prepared_turns[i] = (current[i], pose)
                    return True
                step.undo(mark)
        return False

    if not constrained and len(hints) == n:
        mark = step.mark()
        for i in order:
            if step.assigned(i) is None and hints[i] != current[i]:
                if not place(i, (), False, 0, True):
                    step.undo(mark)
                    break
        else:
            return

    required = {j for i in constrained for j in step.blockers_of(i)}
    if required and not resolve(ordered_blockers(required), 0, False):
        return

    for i in order:
        if step.exhausted():
            break
        if step.assigned(i) is None and not place(i, (), False, 0, False):
            if step.exhausted():
                break
            ok, blockers = step.check(i, current[i])
            if not ok or blockers:
                break
            step.assign(i, current[i])

    memory["schedule"] = (origin, routes, reservation, horizon)
