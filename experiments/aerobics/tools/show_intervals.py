import json
I = json.load(open("outputs/s2_interval.json"))
for v, r in I["videos"].items():
    ph = " | ".join(f"{p['label']} {p['start']:.2f}-{p['end']:.2f}" for p in r["phases"])
    print(v, ph, "START_CUT" if r["start_cut"] else "", "END_CUT" if r["end_cut"] else "")
