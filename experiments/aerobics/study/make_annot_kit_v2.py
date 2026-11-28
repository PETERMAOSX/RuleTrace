"""Annotation kit v2 (TEST set): new stratified videos (disjoint from the v1 dev videos and the exemplar),
pre-registered seed, + 40 items re-drawn from the v1 dev set for inter-annotator agreement.
Guideline v2 is embedded. System verdicts hidden. Items shuffled."""
import json
import cv2, numpy as np
from common import ROOT
import s5b_mllm as M
from rulefmt import fmt

SEED, N_PER, N_OVERLAP = 20261031, 40, 40
TEST_VIDS = ["R20", "R25", "R10", "R18", "R22", "R19"]  # 2 high / 2 mid / 2 low


def render(v, x, A, cache, out):
    c = {k["count"]: k for k in A[v]["counts"]}[x["count"]]; T = c["end"] - c["start"]
    cap, bb = cache[v]
    tiles = [M.crop(cap, c["beat_time"] + d * T, bb) for d in (-0.25, 0, 0.25)]
    ce = {k["count"]: k for k in A[M.EXEMPLAR]["counts"]}[x["count"]]
    tiles.append(M.crop(cache[M.EXEMPLAR][0], ce["beat_time"], cache[M.EXEMPLAR][1]))
    for k, lab in enumerate(["before", "beat", "after", "standard"]):
        cv2.putText(tiles[k], lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if k < 3 else (80, 255, 80), 2)
    iid = f"{v}__{x['rule_id']}__{x['count']}"
    cv2.imwrite(str(out / "img" / f"{iid}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return dict(id=iid, video=v, rule_id=x["rule_id"], count=x["count"], text=x["text"].strip(),
                visual=x.get("visual", ""), hint="；".join(fmt(p) for p in x["predicates"]))


def main():
    rng = np.random.default_rng(SEED)
    R = json.loads((ROOT / "rules/rules_v1.json").read_text())["instances"]
    Rk = {(x["rule_id"], x["count"]): x for x in R}
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"]
    out = ROOT / "outputs/annot_kit_v2"; (out / "img").mkdir(parents=True, exist_ok=True)
    cache = {M.EXEMPLAR: (cv2.VideoCapture(M.VID.format(M.EXEMPLAR)), M.bbox_fn(M.EXEMPLAR))}
    items = []
    for v in TEST_VIDS:
        cache[v] = (cv2.VideoCapture(M.VID.format(v)), M.bbox_fn(v))
        cs = {c["count"]: c for c in A[v]["counts"]}
        pool = [x for x in R if cs[x["count"]]["status"] != "out_of_video"]
        for j in rng.choice(len(pool), size=N_PER, replace=False):
            it = render(v, pool[j], A, cache, out); it["set"] = "test"; items.append(it)
    dev = json.loads((ROOT / "outputs/annot_kit/manifest.json").read_text())["items"]
    for j in rng.choice(len(dev), size=N_OVERLAP, replace=False):
        d = dev[j]; v = d["video"]
        if v not in cache:
            cache[v] = (cv2.VideoCapture(M.VID.format(v)), M.bbox_fn(v))
        it = render(v, Rk[(d["rule_id"], d["count"])], A, cache, out); it["set"] = "overlap_dev"; items.append(it)
    rng.shuffle(items)
    (out / "manifest.json").write_text(json.dumps(dict(seed=SEED, test_videos=TEST_VIDS, n=len(items), items=items,
                                                        guideline="annotations/GUIDELINE_v2.md"), ensure_ascii=False, indent=1))
    guide = (ROOT / "annotations/GUIDELINE_v2.md").read_text()
    pub = [{k: it[k] for k in ("id", "count", "text", "hint", "visual")} for it in items]  # 'set' not shown
    tpl = (ROOT / "outputs/annot_kit/index.html").read_text()
    tpl = tpl.replace("const ITEMS=" + tpl.split("const ITEMS=")[1].split(";\nlet S=")[0], "const ITEMS=" + json.dumps(pub, ensure_ascii=False))
    tpl = tpl.replace("annot_v1", "annot_v2").replace("annotations_v1.json", "annotations_v2.json").replace("/240 <button", f"/{len(items)} <button")
    tpl = tpl.replace("<title>规则判定标注</title>", "<title>规则判定标注 v2</title>")
    import html as H
    tpl = tpl.replace("<div id=list></div>", "<details open style='background:#fff;border:1px solid #e4e2dd;border-radius:12px;padding:12px 16px'><summary><b>标注指南（开始前请先读完）</b></summary><pre style='white-space:pre-wrap;font-family:inherit;font-size:14px'>"
                      + H.escape(guide) + "</pre></details><div id=list></div>")
    tpl = tpl.replace("prompt('标注人（姓名或代号）')||''", "(prompt('标注人（姓名或代号，必填）')||'未填')")
    (out / "index.html").write_text(tpl, encoding="utf-8")
    print(len(items), "items:", sum(i["set"] == "test" for i in items), "test +", sum(i["set"] == "overlap_dev" for i in items), "overlap")


if __name__ == "__main__":
    main()
