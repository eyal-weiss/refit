def replan(view, state):
    t = state["time"]
    if t == 0 or state["off_plan"] or (state["unplanned"] and t - state["last_plan"] >= state["retry"]):
        return {"order": list(state["order"]), "keep": False}
    return None
