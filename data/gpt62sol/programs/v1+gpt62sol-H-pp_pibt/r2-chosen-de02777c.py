memory = {}


def replan(view, state):
    t = state["time"]
    order = state["order"]
    at_goal = state["at_goal"]
    n = view.n_agents
    done = sum(at_goal)
    if done == n:
        return None

    if t == 0 or not memory:
        memory.update(
            last_full=t, rapid_fulls=1, peak_done=done,
            last_gain=t, last_promotion=t,
            missing_since=[-1] * n, last_try=[-1] * n, last_lead=[-1] * n,
        )
        return {"order": list(order), "keep": False}

    if done > memory["peak_done"]:
        memory["peak_done"] = done
        memory["last_gain"] = t

    planned = state["planned"]
    off = set(state["off_plan"])
    unplanned = set(state["unplanned"])
    missing = memory["missing_since"]
    stranded, waiting = [], []
    for i in order:
        needs_plan = not at_goal[i] and (i in unplanned or planned.get(i, 0) <= 0)
        if i in off or needs_plan:
            if missing[i] < 0:
                missing[i] = t
            if not at_goal[i]:
                stranded.append(i)
        else:
            missing[i] = -1
        if i not in off and (needs_plan or i in unplanned):
            waiting.append(i)

    elapsed = t - state["last_plan"]
    retry = max(1, state["retry"])
    if not off and (not waiting or elapsed < retry):
        return None

    healthy = n - done - len(stranded)
    budget_tight = state["time_used"] >= 0.75
    repair_gap = 3 if budget_tight else 2
    restart_gap = max(10, 2 * retry)
    since_full = t - memory["last_full"]
    overdue = [i for i in stranded if t - missing[i] >= restart_gap]
    stalled = bool(overdue) and t - memory["last_gain"] >= restart_gap
    churn = memory["rapid_fulls"] >= 3 and since_full < restart_gap
    recurring = bool(off) and all(missing[i] < t for i in off)
    keep = (
        healthy > 0
        and len(off) <= max(1, min(4, healthy // 6))
        and not (stalled and since_full >= restart_gap)
        and (not off or (churn and (recurring or budget_tight)))
    )

    if not keep:
        if budget_tight and churn and recurring and elapsed < repair_gap:
            return None
        full_order = list(order)
        if stalled and t - memory["last_promotion"] >= restart_gap:
            last_lead = memory["last_lead"]
            leader = min(
                overdue,
                key=lambda i: (last_lead[i], missing[i], -view.agents[i]["area"]),
            )
            full_order.remove(leader)
            full_order.insert(0, leader)
            last_lead[leader] = memory["last_promotion"] = t
        memory["last_full"] = t
        memory["rapid_fulls"] = memory["rapid_fulls"] + 1 if since_full <= 3 else 1
        return {"order": full_order, "keep": False}

    if elapsed < repair_gap:
        return None

    batch = 3 if budget_tight else min(8, max(3, (n + 7) // 8))
    last_try = memory["last_try"]
    last_full = memory["last_full"]
    selected = [i for i in order if i in off]
    waiting.sort(key=lambda i: (at_goal[i], max(last_try[i], last_full), missing[i]))
    selected.extend(waiting[:max(0, batch - len(selected))])

    persistent = [
        i for i in selected if not at_goal[i] and t - missing[i] >= max(6, retry)
    ][:2]
    if persistent:
        selected_ids = set(selected)
        parked = {
            cell: i
            for i in order
            if i not in selected_ids and at_goal[i] and planned.get(i, 0) <= 0
            for cell in view.cells(i, state["poses"][i])
        }
        if parked:
            for i in persistent:
                x, y, heading = view.agents[i]["goal"]
                headings = range(4) if heading is None else (heading,)
                best = None
                for h in headings:
                    pose = (x, y, h)
                    if not view.fits(i, pose):
                        continue
                    blockers = {parked[c] for c in view.cells(i, pose) if c in parked}
                    if best is None or len(blockers) < len(best):
                        best = blockers
                    if not best:
                        break
                if best and len(best) <= 2:
                    selected.extend(i for i in order if i in best)
                    break

    for i in selected:
        last_try[i] = t
    return {"order": selected, "keep": True}
