# v1-S3-pp_pibt-r3: program 597dbe3ec4dfae90 (most-covering on validation: 25 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
def replan(view, state):
    # Plan everyone at the start, whenever a planned agent is off its plan, and every `retry` steps while some
    # agents have no plan; keep the current order (planned agents first).
    t = state["time"]
    if t == 0 or state["off_plan"] or (state["unplanned"] and t - state["last_plan"] >= state["retry"]):
        return {"order": list(state["order"]), "keep": False}
    return None
