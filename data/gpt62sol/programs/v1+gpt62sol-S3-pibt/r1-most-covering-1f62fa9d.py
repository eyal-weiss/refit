from collections import deque
import random


memory = {}


def generate(order, step, view) -> None:
    now = step.time
    n = step.n_agents
    if not n:
        return

    previous = memory.get("time")
    if previous is not None and now != previous + 1:
        memory.clear()
    memory["time"] = now

    here = tuple(step.pose(i) for i in range(n))
    states = [step.state(i) for i in range(n)]
    moving = {i for i in range(n) if not states[i]["at_goal"]}
    constrained = tuple(step.constrained())
    toolbox = view.toolbox

    if "goals" not in memory:
        goals = [{} for _ in range(n)]
        owners = {}
        for i, agent in enumerate(view.agents):
            x, y, heading = agent["goal"]
            for h in range(4) if heading is None else (heading,):
                pose = (x, y, h)
                if view.fits(i, pose):
                    goals[i][pose] = frozenset(view.cells(i, pose))
                    for cell in goals[i][pose]:
                        owners.setdefault(cell, set()).add(i)

        contacts = [set() for _ in range(n)]
        for group in owners.values():
            for i in group:
                contacts[i].update(group - {i})
        memory["goals"] = goals
        memory["contacts"] = [tuple(sorted(group)) for group in contacts]
        memory["domains"] = [
            tuple(dict.fromkeys(footprints.values())) for footprints in goals
        ]
        memory["trails"] = [deque(maxlen=12) for _ in range(n)]
        memory["configurations"] = deque(maxlen=12)
        memory["intents"] = {}

    goals = memory["goals"]
    contacts = memory["contacts"]
    trails = memory["trails"]
    intents = memory["intents"]
    configurations = memory["configurations"]
    cycling = here in configurations
    configurations.append(here)
    for i, pose in enumerate(here):
        trails[i].append(pose)

    def parking(i, path, table, domains, latest):
        def displaced(pose):
            cells = goals[i][pose]
            return [
                j for j in contacts[i]
                if j in domains and not any(
                    cells.isdisjoint(other) for other in domains[j]
                )
            ]

        end = path[-1]
        victims = displaced(end)
        if not victims:
            return path, ()

        arrival = len(path) - 1
        best = None
        for direction in (-1, 1):
            first = (end[0], end[1], (end[2] + direction) % 4)
            if first not in view.neighbours(i, end):
                continue
            opposite = (end[0], end[1], (end[2] + 2) % 4)
            sequences = [(first,)]
            if opposite in view.neighbours(i, first):
                sequences.append((first, opposite))

            for turns in sequences:
                target = turns[-1]
                if target not in goals[i] or displaced(target):
                    continue
                for start in sorted({arrival, arrival + 1, max(arrival, latest)}):
                    finish = start + len(turns)
                    if best is not None and finish >= len(best) - 1:
                        continue
                    if not all(
                        table.step_ok(i, a, b, start + offset)
                        for offset, (a, b) in enumerate(zip((end,) + turns, turns))
                    ):
                        continue
                    if all(
                        table.step_ok(i, target, target, t)
                        for t in range(finish, max(finish, latest) + 1)
                    ):
                        best = list(path) + [end] * (start - arrival) + list(turns)
                        break

        return best, victims if best is None else ()

    def plan(priority, hold, cap, fixed):
        table = toolbox.new_table()
        for i, pose in enumerate(here):
            table.hold(i, pose, hold)

        domains = dict(enumerate(memory["domains"]))
        paths = {}
        failed = []
        latest = hold - 1

        def reserve(i, path):
            table.add_path(i, path)
            paths[i] = path
            del domains[i]
            cells = goals[i][path[-1]]
            for j in contacts[i]:
                if j in domains:
                    domains[j] = tuple(
                        other for other in domains[j] if cells.isdisjoint(other)
                    )

        for i, path in fixed.items():
            reserve(i, path)
            latest = max(latest, len(path) - 1)

        for i in priority:
            if i in paths:
                continue
            path = table.path(i, here[i], cap)
            if not path or path[-1] not in goals[i]:
                failed.append(i)
                continue
            path, victims = parking(i, path, table, domains, latest)
            if path is None:
                failed.extend(victims)
                failed.append(i)
                continue
            reserve(i, path)
            latest = max(latest, len(path) - 1)

        return paths, failed

    def score(paths, age):
        return (
            len(paths) == n,
            len(moving.intersection(paths)),
            len(paths),
            sum(
                path[min(age + 2, len(path) - 1)] != here[i]
                for i, path in paths.items()
            ),
            -sum(max(0, len(path) - 1 - age) for path in paths.values()),
        )

    origin = memory.get("origin", now)
    age = now - origin
    routes = {
        i: path for i, path in memory.get("routes", {}).items()
        if path[min(age, len(path) - 1)] == here[i]
    }

    if moving and not constrained and len(routes) < n and now >= memory.get("retry", now):
        trial = memory.get("trial", 0)
        repair = memory.get("repair")
        cap = min(10000, max(1800, 3 * view.width * view.height) + min(3500, 250 * trial))
        best, best_age = routes, age
        best_score = score(routes, age)

        if routes and n - len(routes) <= max(2, n // 4) and not cycling:
            fixed = {i: path[min(age, len(path) - 1):] for i, path in routes.items()}
            priority = repair if repair is not None else order
            candidate, _ = plan(priority, 1, cap, fixed)
            candidate_score = score(candidate, 0)
            if candidate_score > best_score:
                best, best_age, best_score = candidate, 0, candidate_score

        attempts = 3 if trial == 0 and n <= 8 else 2 if trial < 5 else 1
        for _ in range(attempts):
            if len(best) == n:
                break
            mode = trial % 6
            if mode == 0 or repair is None:
                priority = sorted(
                    order,
                    key=lambda i: (
                        i not in moving, -view.agents[i]["area"],
                        -states[i]["dist"], -len(contacts[i]),
                    ),
                )
            elif mode == 3:
                priority = sorted(
                    order, key=lambda i: (i not in moving, -states[i]["dist"])
                )
            elif mode == 5:
                priority = list(order)
                rng = random.Random((now + 1) * 1009 + trial * 131 + n * 31 + view.width)
                rng.shuffle(priority)
                priority.sort(key=lambda i: i not in moving)
            else:
                priority = repair

            candidate, failed = plan(priority, 2 if mode in (2, 5) else 1, cap, {})
            trial += 1
            candidate_score = score(candidate, 0)
            if candidate_score > best_score:
                best, best_age, best_score = candidate, 0, candidate_score
            if failed:
                lead = next((i for i in failed if i != priority[0]), failed[0])
                if lead == priority[0]:
                    repair = priority[1:] + priority[:1]
                else:
                    repair = [lead] + [i for i in priority if i != lead]

        routes, age = best, best_age
        origin = now - age
        memory["trial"] = trial
        memory["repair"] = repair
        memory["retry"] = now + (2 if trial < 7 else 4 if cycling else 6)

    memory["routes"] = routes
    memory["origin"] = origin

    desired = {i: path[min(age + 1, len(path) - 1)] for i, path in routes.items()}

    def exact(i):
        assigned = step.assigned(i)
        if assigned is not None:
            return assigned == desired[i]
        if step.exhausted():
            return False
        allowed, blockers = step.check(i, desired[i])
        if not allowed:
            return False
        step.assign(i, desired[i])
        for j in blockers:
            if not exact(j):
                return False
        return True

    if len(desired) == n:
        mark = step.mark()
        valid = True
        for i in constrained:
            if step.assigned(i) != desired[i] or not all(
                exact(j) for j in step.blockers_of(i)
            ):
                valid = False
                break
        if valid and all(exact(i) for i in order):
            return
        step.undo(mark)
        memory["routes"] = {}
        memory["retry"] = now + 1

    advice = None
    if 0 < len(routes) < n:
        advice = toolbox.new_table()
        for i, path in routes.items():
            after = path[min(age + 2, len(path) - 1)]
            advice.add_path(i, [here[i], desired[i], after])

    ranked = {}
    preparations = min(4, 1 + n // 6)

    def choices(i):
        if i not in ranked:
            options = step.options(i)
            preferences = [options[k] for k in step.rank(i, options)]
            trail = trails[i]
            if i not in moving:
                preferences.sort(key=lambda opt: not opt["wait"])
            elif cycling or trail.count(here[i]) >= 3:
                preferences.sort(
                    key=lambda opt: (
                        opt["dist"] + 2 * min(3, trail.count(opt["pose"]))
                        + 2 * int(opt["wait"]),
                        opt["blockers"],
                    )
                )

            if advice is not None and i not in desired:
                preferences.sort(
                    key=lambda opt: (
                        not advice.step_ok(i, here[i], opt["pose"], 0),
                        not advice.step_ok(i, opt["pose"], opt["pose"], 1),
                    )
                )
            ranked[i] = preferences
        return ranked[i]

    def resolve(pending):
        for k, j in enumerate(pending):
            if step.assigned(j) is None:
                return place(j, pending[k + 1:], True)
        return True

    def steer(j, clearance):
        frontier = deque()
        seen = set()
        tried = set()

        for opt in choices(j):
            if step.exhausted():
                return False
            first = opt["pose"]
            if not opt["wait"] and clearance.step_ok(j, here[j], first, 0):
                allowed, _ = step.check(j, first)
                if allowed:
                    frontier.append((first, first, 1))
                    seen.add((first, first))

        for _ in range(52):
            if not frontier or step.exhausted():
                break
            pose, first, depth = frontier.popleft()
            if first in tried:
                continue
            if clearance.step_ok(j, pose, pose, 1):
                tried.add(first)
                if attempt(j, first, (), False, False):
                    return True
                continue
            if depth < 5:
                for after in view.neighbours(j, pose):
                    key = (after, first)
                    if (
                        after != pose and after != here[j] and key not in seen
                        and clearance.step_ok(j, pose, after, 0)
                    ):
                        seen.add(key)
                        frontier.append((after, first, depth + 1))
        return False

    def prepare(i, target, blockers):
        nonlocal preparations
        if not preparations or step.exhausted():
            return False
        preparations -= 1
        allowed, waiting_blockers = step.check(i, here[i])
        if not allowed or waiting_blockers:
            return False

        mark = step.mark()
        step.assign(i, here[i])
        clearance = toolbox.new_table()
        clearance.add_path(i, [here[i], here[i], target])
        moved = False
        for j in blockers:
            if step.assigned(j) is None and steer(j, clearance):
                moved = True
        if moved:
            intents[i] = (here[i], target, now)
            return True

        step.undo(mark)
        return False

    def attempt(i, pose, pending, clear_turn, stage_move):
        allowed, blockers = step.check(i, pose)
        cleared = False
        if allowed:
            mark = step.mark()
            step.assign(i, pose)
        elif clear_turn and not step.exhausted():
            blockers = step.sweepers(i, pose)
            if not blockers:
                return False
            mark = step.mark()
            blockers = step.clear(i, pose)
            cleared = True
        else:
            return False

        if blockers is not None and resolve(tuple(blockers) + pending):
            if cleared:
                intents[i] = (here[i], pose, now)
            return True
        step.undo(mark)

        return bool(stage_move and blockers and prepare(i, pose, blockers))

    def place(i, pending, pushed):
        if pushed and step.exhausted():
            return False

        preferred = []
        target = desired.get(i)
        if target is not None:
            preferred.append(target)
        intent = intents.get(i)
        if not pushed and intent is not None:
            start, target, when = intent
            if start == here[i] and now - when <= 4 and target not in preferred:
                preferred.append(target)

        for pose in preferred:
            if pushed and pose == here[i]:
                continue
            turn = pose != here[i] and pose[:2] == here[i][:2]
            if attempt(i, pose, pending, not pushed and turn, not pushed and pose != here[i]):
                return True

        stalled = cycling or trails[i].count(here[i]) >= 3
        for opt in choices(i):
            if pushed and step.exhausted():
                break
            if opt["pose"] in preferred or (pushed and opt["wait"]):
                continue
            improving = opt["dist"] < states[i]["dist"]
            clear_turn = not pushed and opt["turn"] and improving
            stage_move = not pushed and improving and (opt["turn"] or stalled)
            if attempt(i, opt["pose"], pending, clear_turn, stage_move):
                return True
        return False

    pending = tuple(dict.fromkeys(j for i in constrained for j in step.blockers_of(i)))
    if not resolve(pending):
        return

    for i in order:
        if step.assigned(i) is not None or place(i, (), False):
            continue
        allowed, blockers = step.check(i, here[i])
        if not allowed or blockers:
            return
        step.assign(i, here[i])
