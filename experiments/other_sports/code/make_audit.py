"""Audit of the qwen3.8-compiled EgoExo rules (done by the assistant acting as auditor, documented per key point).
Each entry: action -> {kp index: (temporal, [predicates]) or None (visual / not measurable / sequencing)}; reason in AUDIT_NOTE."""
import json, sys
R = json.load(open(sys.argv[1]))
P = lambda s, o, v: {"signal": s, "op": o, "value": v}
A = {
 "Kneeling pushing-ups": {0: ("G", [P("feet_sep", "le", 0.6)]), 1: ("G", [P("hip_min", "ge", 150)]), 2: ("G", [P("hip_min", "ge", 150)]), 3: None,
   4: ("G", [P("hands_sep", "ge", 1.0)]), 5: ("F", [P("elbow_min", "le", 110)]), 6: ("F", [P("elbow_min", "le", 100)]), 7: ("F", [P("elbow_min", "ge", 155)]), 8: None},
 "High Knee": {0: ("G", [P("trunk_lean", "le", 20)]), 1: None, 2: ("F", [P("thigh_elev_max", "ge", -10)]), 3: None, 4: ("G", [P("trunk_lean", "le", 25)]), 5: None, 6: None},
 "Leg Lunge With Knee Lift": {0: ("F", [P("knee_min", "le", 110)]), 1: ("F", [P("hip_max", "ge", 155)]), 2: ("G", [P("wrist_to_hip", "le", 0.6)]),
   3: ("F", [P("knee_min", "ge", 155)]), 4: ("F", [P("thigh_elev_max", "ge", -10)]), 5: None, 6: None, 7: None},
 "Sit-ups": {0: ("F", [P("trunk_lean", "ge", 70)]), 1: ("F", [P("elbow_min", "ge", 150)]), 2: ("F", [P("feet_sep", "le", 0.8)]), 3: None, 4: None,
   5: ("F", [P("trunk_lean", "le", 50)]), 6: ("F", [P("trunk_lean", "le", 30)]), 7: None, 8: None},
 "Kneeling Side Torso Twist": {0: ("G", [P("trunk_lean", "ge", 60)]), 1: None, 2: None, 3: ("F", [P("elbow_min", "le", 100)]), 4: None,
   5: ("F", [P("elbow_min", "le", 70)]), 6: None, 7: None},
 "Jumping Jacks": {0: None, 1: None, 2: ("F", [P("wrist_over_head", "ge", 0.1)]), 3: ("F", [P("wrist_over_head", "le", -0.8)]), 4: None,
   5: ("F", [P("feet_sep", "ge", 1.5)]), 6: None, 7: None},
 "Side Knee Raise And Abdominal Muscles Contract": {0: None, 1: None, 2: None, 3: ("F", [P("wrist_over_head_max", "ge", 0.1)]),
   4: ("F", [P("thigh_elev_max", "ge", -20)]), 5: None, 6: ("F", [P("elbow_knee_dist", "le", 0.5)]), 7: None, 8: None},
 "Sumo Squat": {0: ("G", [P("feet_sep", "ge", 2.0)]), 1: None, 2: ("F", [P("thigh_elev_max", "ge", -20)]), 3: None, 4: ("G", [P("trunk_lean", "le", 35)]), 5: None, 6: None},
 "Clap Jacks": {0: ("G", [P("trunk_lean", "le", 20)]), 1: None, 2: None, 3: None, 4: ("F", [P("hands_sep", "le", 0.3)]), 5: None, 6: None},
 "Leg Reverse Lunge": {0: ("G", [P("trunk_lean", "le", 30)]), 1: None, 2: ("G", [P("wrist_to_hip", "le", 0.6)]), 3: None, 4: None,
   5: None, 6: ("F", [P("knee_min", "le", 120)]), 7: ("F", [P("knee_min", "le", 100)]), 8: ("F", [P("knee_min", "ge", 160)])},
 "Push-ups": {0: None, 1: ("G", [P("body_line", "ge", 155)]), 2: ("G", [P("body_line", "ge", 155)]), 3: None, 4: ("G", [P("hands_sep", "ge", 1.0)]),
   5: ("F", [P("elbow_min", "le", 100)]), 6: ("F", [P("elbow_min", "le", 90)]), 7: ("F", [P("elbow_min", "ge", 155)]), 8: None},
 "Shoulder Bridge": {0: ("F", [P("knee_min", "ge", 70), P("knee_max", "le", 110)]), 1: ("F", [P("feet_sep", "ge", 0.5), P("feet_sep", "le", 1.6)]),
   2: ("F", [P("wrist_to_hip", "le", 0.8)]), 3: None, 4: None, 5: None, 6: None, 7: ("F", [P("hip_max", "ge", 140)]), 8: ("F", [P("hip_max", "ge", 160)]),
   9: None, 10: None, 11: None}}
out = {}; n_keep = n_tot = n_changed = 0
for act, v in R.items():
    items = []
    for i, it in enumerate(v["items"]):
        a = A[act].get(i); n_tot += 1
        if a is None:
            items.append(dict(keypoint=it["keypoint"], temporal="F", predicates=[], visual="audit: not measurable from 2D pose / sequencing / start-end cue"))
        else:
            n_keep += 1
            changed = (a[0] != it.get("temporal")) or (json.dumps(a[1], sort_keys=True) != json.dumps(it.get("predicates"), sort_keys=True))
            n_changed += changed
            items.append(dict(keypoint=it["keypoint"], temporal=a[0], predicates=a[1], visual="", audit_changed=bool(changed)))
    out[act] = dict(guidance=v["guidance"], keypoints=v["keypoints"], items=items)
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(f"kept {n_keep}/{n_tot} key points as measurable; {n_changed} of them changed by the audit")
