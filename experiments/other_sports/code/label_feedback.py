"""Classify every distinct coach utterance in QEVD with qwen3.8: form_correction / effort / praise / count / instruction / other"""
import json, requests, sys
S = json.load(open(sys.argv[1]))["samples"]; out = sys.argv[2]
U = sorted({d["label"] for s in S for d in s["feedback_events"]["detections"] if not d["is_transition"]})
P = """Classify this fitness-coach utterance said during an exercise. Categories:
form_correction = says the movement is done wrongly or should change (depth, range, wrong side, posture, stance, hands, knees higher, straight back, balance/core);
effort = asks to move more/faster or start/keep going without a form fault;
praise = positive feedback;
count = repetition counting;
instruction = neutral cue describing the exercise;
other.
Utterance: "{u}"
Answer JSON only: {{"category": "..."}}"""
lab = {}
for u in U:
    for t in range(3):
        try:
            r = requests.post("http://127.0.0.1:11434/api/chat", json=dict(model="qwen3.8:latest", stream=False, think=False, format="json",
                options=dict(temperature=0), messages=[{"role": "user", "content": P.format(u=u)}]), timeout=300).json()
            lab[u] = json.loads(r["message"]["content"]).get("category", "other"); break
        except Exception: pass
json.dump(lab, open(out, "w"), ensure_ascii=False, indent=0)
from collections import Counter; print(len(lab), Counter(lab.values()))
