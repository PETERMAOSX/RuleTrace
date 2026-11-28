"""Build a blind, pre-registered annotation kit (E2/E3): stratified videos x sampled rule instances.
Annotator sees student frames (beat - T/4, beat, beat + T/4) and the exemplar at the beat, plus the rule text.
System verdicts are NOT shown. Output: annotations JSON downloaded from the page."""
import html, json
import cv2, numpy as np
from common import ROOT
import s5b_mllm as M
from rulefmt import fmt

SEED, N_PER = 20261030, 40
VIDS = ["R04", "R15", "R21", "R12", "R16", "R07"]  # 2 high, 2 mid, 2 low


def main():
    rng = np.random.default_rng(SEED)
    R = [x for x in json.loads((ROOT / "rules/rules_v1.json").read_text())["instances"]]
    A = json.loads((ROOT / "outputs/s3_alignment.json").read_text())["videos"]
    out = ROOT / "outputs/annot_kit"; (out / "img").mkdir(parents=True, exist_ok=True)
    cache = {M.EXEMPLAR: (cv2.VideoCapture(M.VID.format(M.EXEMPLAR)), M.bbox_fn(M.EXEMPLAR))}
    items = []
    for v in VIDS:
        cache[v] = (cv2.VideoCapture(M.VID.format(v)), M.bbox_fn(v))
        cs = {c["count"]: c for c in A[v]["counts"]}
        pool = [x for x in R if cs[x["count"]]["status"] != "out_of_video"]
        pick = rng.choice(len(pool), size=min(N_PER, len(pool)), replace=False)
        for j in sorted(pick, key=lambda i: (pool[i]["eight"], pool[i]["beat"])):
            x = pool[j]; c = cs[x["count"]]; T = c["end"] - c["start"]
            cap, bb = cache[v]
            tiles = [M.crop(cap, c["beat_time"] + d * T, bb) for d in (-0.25, 0, 0.25)]
            ex = A[M.EXEMPLAR]["counts"]; ce = {k["count"]: k for k in ex}[x["count"]]
            tiles.append(M.crop(cache[M.EXEMPLAR][0], ce["beat_time"], cache[M.EXEMPLAR][1]))
            for k, lab in enumerate(["before", "beat", "after", "standard"]):
                cv2.putText(tiles[k], lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if k < 3 else (80, 255, 80), 2)
            iid = f"{v}__{x['rule_id']}__{x['count']}"
            cv2.imwrite(str(out / "img" / f"{iid}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
            items.append(dict(id=iid, video=v, rule_id=x["rule_id"], count=x["count"], text=x["text"].strip(), visual=x.get("visual", ""), hint="；".join(fmt(p) for p in x["predicates"])))
    rng.shuffle(items)  # present in random order across videos (reduces anchoring on one student)
    (out / "manifest.json").write_text(json.dumps(dict(seed=SEED, videos=VIDS, n=len(items), items=items), ensure_ascii=False, indent=1))
    page = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>规则判定标注</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f5f2;color:#1d1d1f}main{max-width:820px;margin:0 auto;padding:16px}
.it{background:#fff;border:1px solid #e4e2dd;border-radius:12px;padding:14px;margin:12px 0}.it img{width:100%;border-radius:8px}
.q{margin:8px 0}.q label{margin-right:14px;white-space:nowrap}.done{opacity:.55}#bar{position:sticky;top:0;background:#1d1d1f;color:#fff;padding:10px 16px;z-index:9}
button{font-size:15px;padding:6px 14px;border-radius:8px;border:0;background:#3b5bdb;color:#fff;margin-left:10px}textarea{width:100%;min-height:34px}</style>
<div id=bar>进度 <b id=prog>0</b>/""" + str(len(items)) + """ <button onclick=dl()>下载标注结果</button> <span style="font-size:13px;opacity:.7">（填写会自动暂存在本浏览器；完成后点下载，把文件发给 Claude）</span></div><main>
<p><b>说明</b>：每题前三格是学员在该拍之前、击拍时刻和之后的画面，第四格是标准示范。请只根据画面判断学员<b>是否做到了这条标准</b>；"看不清"用于遮挡或角度看不出的情况。第二个问题检查这一拍是否截到了对应的动作。</p>
<div id=list></div></main><script>
const ITEMS=""" + json.dumps(items, ensure_ascii=False) + """;
let S={};try{S=JSON.parse(localStorage.getItem('annot_v1')||'{}')}catch(e){}
function save(){try{localStorage.setItem('annot_v1',JSON.stringify(S))}catch(e){};document.getElementById('prog').textContent=Object.values(S).filter(x=>x.v).length}
const L=document.getElementById('list');
ITEMS.forEach((it,i)=>{const d=document.createElement('div');d.className='it';d.id='it'+i;const s=S[it.id]||{};
d.innerHTML=`<div><b>#${i+1}</b>　拍 ${it.count}　<span style="color:#6e6e73">标准：</span>${it.text}${it.hint?'<br><span style="color:#6e6e73;font-size:13px">具体要求：'+it.hint+'</span>':''}${it.visual?'<br><span style="color:#6e6e73;font-size:13px">需目测：'+it.visual+'</span>':''}</div>
<img loading=lazy src="img/${it.id}.jpg">
<div class=q>是否达标：${['T:达标','F:未达标','?:看不清'].map(o=>{const[k,l]=o.split(':');return `<label><input type=radio name=v${i} value=${k} ${s.v==k?'checked':''}> ${l}</label>`}).join('')}</div>
<div class=q>这一拍截到的是这个动作吗：${['Y:是','N:不是（时间错位）','?:不确定'].map(o=>{const[k,l]=o.split(':');return `<label><input type=radio name=s${i} value=${k} ${s.s==k?'checked':''}> ${l}</label>`}).join('')}</div>
<textarea placeholder="备注（可选）">${s.note||''}</textarea>`;
d.querySelectorAll('input').forEach(e=>e.onchange=()=>{S[it.id]=S[it.id]||{};S[it.id][e.name[0]]=e.value;if(S[it.id].v)d.classList.add('done');save()});
d.querySelector('textarea').oninput=e=>{S[it.id]=S[it.id]||{};S[it.id].note=e.target.value;save()};
if(s.v)d.classList.add('done');L.appendChild(d)});save();
function dl(){const b=new Blob([JSON.stringify({annotator:prompt('标注人（姓名或代号）')||'',time:new Date().toISOString(),labels:S},null,1)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='annotations_v1.json';a.click()}
</script></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(len(items), "items")


if __name__ == "__main__":
    main()
