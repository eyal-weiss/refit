# v1-S2-pp_pibt-r3: program b01f391a190f6d56 (chosen on validation: 16 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
def replan(view, state):
    t = state["time"]
    retry_due = state["unplanned"] and t - state["last_plan"] >= state["retry"]
    if t == 0 or state["off_plan"] or retry_due:
        return {"order": list(state["order"]), "keep": False}
    return None
