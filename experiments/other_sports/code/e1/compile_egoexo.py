"""Compile EgoExo-Fitness action guidance + key points into STL predicates with qwen3.8 (one call per action).
Usage: python compile_egoexo.py <interpretable_action_judgement.json> <out.json> [--model qwen3.8:latest]"""
import os, argparse, json, requests, time
ap = argparse.ArgumentParser(); ap.add_argument("j"); ap.add_argument("out"); ap.add_argument("--model", default="qwen3.8:latest"); a = ap.parse_args()
J = json.load(open(a.j)); ACT = {}
for v in J.values():
    for an in v["annotations"]:
        ACT.setdefault(an["action_name"], dict(guidance=an["action_guidance"], keypoints=[k for k, _ in an["key_point_verification"]]))
LIB = """Available pose signals (2D image keypoints, image y points DOWN; angles in degrees, distances in torso lengths):
- knee_min / knee_max: smaller / larger of the two knee angles (hip-knee-ankle), 180 = straight
- hip_min / hip_max: smaller / larger hip angle (shoulder-hip-knee), 180 = fully extended
- elbow_min / elbow_max: smaller / larger elbow angle (shoulder-elbow-wrist)
- body_line: shoulder-hip-ankle angle, 180 = whole body in a straight line
- trunk_lean: angle of the trunk (hip->shoulder) from vertical, 0 = upright, 90 = horizontal
- thigh_elev_max: highest thigh angle above horizontal (negative = below horizontal)
- feet_sep: ankle distance / hip width
- hands_sep: wrist distance / shoulder width
- wrist_over_head: (nose_y - wrist_y)/torso for the lower wrist; > 0 = both hands above the head
- wrist_to_hip: distance of each wrist to the hip on the same side, max of both (torso units); small = hands on hips
- elbow_to_ground_gap: (elbow_y - shoulder_y)/torso, mean of both (positive = elbows below shoulders)
- head_tilt: angle of the nose-to-neck vector from the trunk axis (degrees), 0 = head in line with the trunk
Predicate: {"signal": name, "op": "ge"|"le", "value": number}. Temporal: "F" = at some moment of the action, "G" = throughout the action."""
P = """You compile written exercise instructions into checkable conditions on body pose.
{lib}
Exercise: {name}
Full guidance: {g}
Key points to compile (keep the exact text and order):
{kps}
For EACH key point output an item. If it can be measured with the signals, give predicates (all must hold) and temporal F or G; use only thresholds implied by the text or standard technique, and prefer lenient values.
If it cannot be measured with these signals (breathing, muscle tension, gaze, speed, contact with the mat, sequencing), output "predicates": [] and explain in "visual".
Answer JSON only: {{"items": [{{"keypoint": "...", "temporal": "F"|"G", "predicates": [...], "visual": ""}}, ...]}}"""
out = {}
for name, d in ACT.items():
    kps = "\n".join(f"{i + 1}. {k}" for i, k in enumerate(d["keypoints"]))
    t0 = time.time()
    r = requests.post(""+os.environ.get("URL","http://127.0.0.1:11434")+"/api/chat", json=dict(model=a.model, stream=False, think=False, format="json", options=dict(temperature=float(os.environ.get("T", "0")), seed=int(os.environ.get("SEED", "0")), num_ctx=16384),
                      messages=[{"role": "user", "content": P.format(lib=LIB, name=name, g=d["guidance"], kps=kps)}]), timeout=900).json()
    items = json.loads(r["message"]["content"])["items"]
    out[name] = dict(guidance=d["guidance"], keypoints=d["keypoints"], items=items)
    print(name, len(items), sum(bool(i.get("predicates")) for i in items), "measurable", f"{time.time()-t0:.0f}s", flush=True)
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
