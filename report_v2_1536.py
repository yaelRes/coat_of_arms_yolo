"""Build the standalone Hebrew comparison from the finished V2 experiment."""
import base64
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "coat_v2_1536"
OUT = ROOT / "v2_1536_eval"
NEW = "V2_1536_1536"
OLD = "V2_tuned_1280"
MODELS = {
    OLD: "V2 הקודם · 1280",
    "V2_tuned_1536": "V2 הקודם · 1536",
    "V2_1536_1280": "V2 החדש · 1280",
    NEW: "V2 החדש · 1536",
    "V1_tuned_960": "V1 המשופר · 960",
}


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["model"] + "_" + row["pixels"]


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda v: (v[2]-v[0])*(v[3]-v[1])
    return w*h / max(area(a) + area(b) - w*h, 1e-9)


def score(targets, predictions, small):
    pending = set(range(len(targets)))
    marks = []
    for box in sorted(predictions, key=lambda b: -b[4]):
        iou, j = max(((overlap(box, targets[i]), i) for i in pending), default=(0, -1))
        hit = iou >= .50
        if hit:
            pending.remove(j)
        marks.append(["hit" if hit else "extra", box])
    marks.extend(["miss", targets[i]] for i in sorted(pending))
    return dict(marks=marks, hits=len(targets)-len(pending), extra=len(predictions)-len(targets)+len(pending),
                small=len(small-pending))


def prepare():
    scores = {key(row): row for row in rows(OUT / "summary.csv")}
    turns = {(key(row), row["rotation_ccw"]): row for row in rows(OUT / "rotations.csv")}
    assert set(scores) == set(MODELS)
    manifest = rows(ROOT / "dataset" / "manifest.csv")
    original = {Path(row["image"]).name: Path(row["source"]).name
                for row in manifest if row["split"] == "test"}
    items = json.loads((OUT / "predictions.json").read_text(encoding="utf-8"))
    assert {name for name, item in items.items() if not item.get("bern")} == set(original)
    records = []
    small_matches = Counter()
    totals = Counter()
    for filename, item in items.items():
        bern = item.get("bern", False)
        if not bern:
            assert filename in original
        image = Path(item["path"])
        if not image.is_file():
            image = ROOT / "dataset" / "images" / "test" / filename
        with Image.open(image) as im:
            w, h = im.size
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
            mime = im.get_format_mimetype()
        gt = item["gt"]
        small = set() if bern else {i for i, (x,y,r,b) in enumerate(gt) if (b-y)*(r-x) <= w*h*.01}
        views = {k: score(gt, item["pred"][k], small) for k in MODELS}
        for k, v in views.items():
            if bern:
                assert v["hits"] == int(scores[k]["bern_matched"])
                assert v["extra"] == int(scores[k]["bern_extra"])
            else:
                small_matches[k] += v["small"]
                totals[k] += v["hits"]
        if not (bern or small):
            continue
        records.append(dict(bern=bern, label=original.get(filename, filename), w=w, h=h,
                            gt=gt, small=len(small), views=views,
                            src="data:"+mime+";base64,"+base64.b64encode(image.read_bytes()).decode("ascii")))
    records.sort(key=lambda p: (not p["bern"], -p["small"], p["label"]))
    for k in MODELS:
        assert small_matches[k] == int(scores[k]["small_matched"])
        assert totals[k] == int(turns[k, "0"]["matched"])
        assert sum(p["small"] for p in records) == int(scores[k]["small_targets"])
    train = rows(RUN / "results.csv")
    best = max(train, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return dict(names=MODELS, scores=scores, samples=records, test_count=len(original),
                train_count=sum(r["split"] == "train" for r in manifest),
                rotations={k: {angle: turns[k, angle] for angle in ("0", "90", "180", "270", "90+180+270")} for k in MODELS},
                epochs=len(train), best=int(best["epoch"]), minutes=round(float(train[-1]["time"])/60))


PAGE = '''<!doctype html>
<html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>זיהוי סמלי אצולה • ניסוי YOLOv8s ברזולוציה 1536</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:#1a3032;font:16px/1.48 Arial,sans-serif}
main{width:min(1150px,94%);margin:0 auto;padding:30px 0 50px}
h1,h2,p{margin:0}h1{font:700 clamp(26px,3vw,42px)/1.24 Georgia,"Times New Roman",serif;letter-spacing:-.6px}
h2{font-size:21px;margin-top:24px}p{max-width:990px;color:#455b5b;margin-top:6px}
.eyebrow{font-weight:bold;color:#126460;font-size:14px;margin:0 0 6px}
.scroll{overflow:auto;margin-top:16px;border:1px solid #d6dfda;border-radius:9px;background:#fff}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:center;white-space:nowrap}
th,td{padding:10px 13px;border-bottom:1px solid #e3e7e2}
th{color:#fff;background:#183e3f;font-weight:500;font-size:14px}
tr:last-child td{border-bottom:0}td:first-child,th:first-child{text-align:right}
tr.current{background:#d9efea;color:#064d46;font-weight:bold}
small,.note{font-size:14px;color:#4b6462}button,select{font:inherit;color:#16383a;padding:7px 12px;background:white;border:1px solid #abbfba;border-radius:7px;cursor:pointer}
button:hover,select:hover{background:#e3ede9}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #b96f12}
#photo{min-width:0;flex:1}nav,.legend,footer,.bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
nav{margin:12px 0}.bar{justify-content:space-between;margin:8px 0}label{cursor:pointer;display:flex;align-items:center;gap:5px}
.legend{font-size:14px;gap:16px}input{accent-color:#13635f;width:16px;height:16px;margin:0}
.tag{display:inline-block;width:13px;height:13px;border-radius:2px;border:1px solid #0003}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
article{min-width:0;background:white;border:1px solid #d2dbd7;border-radius:10px;overflow:hidden}
article header{padding:10px 13px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;font-weight:bold}
article select{padding:4px 8px;font-size:15px}
article .stage{display:grid;align-items:center;justify-items:center;background:#142222}
svg{display:block;max-height:72vh;width:100%;height:auto}
rect{fill:none;stroke-width:2.6;vector-effect:non-scaling-stroke;filter:drop-shadow(0 0 1.5px #000)}
.hit{stroke:#42ffd0}.miss{stroke:#ffce44;stroke-dasharray:6 3}.extra{stroke:#ff6294}.gt{stroke:white;stroke-width:1.5;stroke-dasharray:3 3}
footer{padding:9px 13px;font-size:15px;justify-content:space-between}#desc{overflow-wrap:anywhere}details{margin:18px 0 0}summary{cursor:pointer;font-weight:bold}
@media(max-width:760px){main{padding:17px 0}.duo{grid-template-columns:1fr}#photo{flex:1 0 100%;width:100%}th,td{padding:8px 9px}.legend{gap:10px}}
@media print{main{width:100%;padding:0}body{background:#fff;font-size:12px}table,th,td{font-size:11px;padding:6px 4px}th{color:#192e30}nav{display:none}.duo{grid-template-columns:1fr 1fr;break-inside:avoid}}
</style>
<main>
<header>
<div class="eyebrow">מחקר הרלדיקה &nbsp; / &nbsp; זיהוי אובייקטים &nbsp; / &nbsp; YOLOv8s</div>
<h1>זיהוי סמלי אצולה ברזולוציה גבוהה</h1>
<p id="intro"></p>
</header>
<div class="scroll">
<table><thead><tr><th>מודל וקלט לבדיקה</th><th>Precision</th><th>Recall</th><th>mAP50</th><th>mAP50–95</th><th>Recall בסיבוב</th><th>סמלים קטנים</th><th>חלון ברן</th></tr></thead>
<tbody id="metrics"></tbody></table></div>
<p class="note">ארבעת המדדים הראשונים חושבו על <span id="count"></span> תמונות בדיקה. כל אחת משתי גרסאות V2 נבדקה בשני גדלי קלט. בכל בדיקה המודל עבר פעם אחת על כל תמונה.</p>
<details>
<summary>תוצאות לפי זווית ושיטת המדידה</summary>
<div class="scroll"><table><thead><tr><th>מודל וקלט לבדיקה</th><th>0°</th><th>90°</th><th>180°</th><th>270°</th><th>זיהויים בסיבוב</th><th>Precision בסיבוב</th></tr></thead><tbody id="byangle"></tbody></table></div>
<p>שיעור הזיהוי בכל זווית הוא החלק שנמצא מתוך כל תיבות הייחוס. בבדיקת הסיבובים השתמשנו בשלוש גרסאות מסובבות של כל תמונה. הבדיקה אינה מודדת זוויות ביניים או סיבוב של כל סמל בנפרד.</p>
<p>בבדיקות הסיבוב, הסמלים הקטנים וברן, סף הביטחון הוא 0.25 ונדרשת חפיפה של <bdi>IoU ≥ 0.50</bdi>. כל תיבה יכולה להתאים לסימון אחד בלבד. מדדי הדיוק והכיסוי הכלליים בטבלה העליונה חושבו באמצעות Ultralytics עם סף שנבחר אוטומטית.</p>
<p>המודל החדש התחיל מהמשקולות הנבחרות של V2 המשופר. באימון הנוסף השתנו גם גודל האצווה ומדיניות שינוי הרזולוציה. ההשוואה אינה מבודדת את ההשפעה של כל שינוי באימון.</p>
</details>
<section id="gallery">
<h2>בדיקה חזותית של הזיהויים</h2>
<p>סמל קטן הוגדר כסמל שתיבת הסימון שלו מכסה עד 1% משטח התמונה. אם חלון ברן נכלל בדוח, הוא מוצג בנפרד עם 28 סימוני ייחוס משוערים.</p>
<nav aria-label="בחירת תמונה"><select id="photo" aria-label="תמונה"></select><button id="prev">הקודמת</button><button id="next">הבאה</button><span id="pos" dir="ltr"></span></nav>
<div class="bar">
<div class="legend">
<label><input type="checkbox" id="hit" checked><span class="tag" style="background:#42ffd0"></span>התאמה</label>
<label><input type="checkbox" id="miss" checked><span class="tag" style="background:#ffce44"></span>החמצה</label>
<label><input type="checkbox" id="extra" checked><span class="tag" style="background:#ff6294"></span>זיהוי ללא התאמה</label>
<label><input type="checkbox" id="gt"><span class="tag" style="background:white;border:1px dashed #666"></span>כל סימוני הייחוס</label>
</div>
<label>הגדלה <select id="zoom" aria-label="הגדלה"><option value="1">×1</option><option value="1.5">×1.5</option><option value="2">×2</option><option value="3">×3</option></select></label>
</div>
<div class="duo" id="duo"></div>
<p id="desc" class="note"></p>
<p class="note">להגדלה של אזור מסוים לחצו עליו באחת התמונות. שני הצדדים מציגים את אותו אזור. המספרים מתייחסים לכל התמונה גם כשהתצוגה מוגדלת.</p>
</section>
</main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const $=id=>document.getElementById(id);
const D=JSON.parse($('payload').textContent);
const choices=Object.keys(D.names), fresh='V2_1536_1536';
const pct=n=>(100*Number(n)).toFixed(1)+'%';
const ratio=(n,t)=>Number(t)?'<bdi>'+Number(n)+' / '+Number(t)+'</bdi>':'—';
const addRow=(id,k,vals)=>{
 let row=$(id).insertRow(); if(k===fresh)row.classList.add('current');
 row.insertCell().textContent=D.names[k];
 vals.forEach(v=>{const td=row.insertCell();td.dir='ltr';td.innerHTML=v});
};
$('count').textContent=D.test_count;
$('intro').textContent='אימון המשך על '+D.train_count+' תמונות בגודל קלט של 1536×1536, עם סיבובים של 90°, 180° ו־270°. האימון נמשך כ־'+D.minutes+' דקות. לפי תוצאות הוולידציה נבחר אפוק '+D.best+' מתוך '+D.epochs+'.';
for(const k of choices){
 const r=D.scores[k], a=D.rotations[k], rot=a['90+180+270'];
 addRow('metrics',k,[pct(r.precision),pct(r.recall),pct(r.mAP50),pct(r.mAP50_95),pct(r.rotated_recall_at_025),ratio(r.small_matched,r.small_targets),ratio(r.bern_matched,r.bern_targets)]);
 addRow('byangle',k,[...['0','90','180','270'].map(deg=>pct(a[deg].recall)),ratio(rot.matched,rot.targets),pct(rot.precision)]);
}
const samples=D.samples;
samples.forEach((p,i)=>$('photo').add(new Option(p.bern?'חלון ברן • מוזיאון ההיסטוריה, מס׳ 1915':p.label,i)));
for(let i=0;i<2;i++){
 const el=document.createElement('article');
 el.innerHTML='<header><select aria-label="בחירת מודל '+(i+1)+'" id="side'+i+'"></select><span id="result'+i+'"></span></header><div class="stage" id="stage'+i+'"></div><footer id="detail'+i+'"></footer>';
 $('duo').append(el);
 const select=$('side'+i);
 for(const k of choices)select.add(new Option(D.names[k],k));
 select.value=i?fresh:choices[0];select.onchange=display;
}
let centre=[.5,.5];
function change(index){
 $('photo').selectedIndex=(index+samples.length)%samples.length;
 centre=[.5,.5];$('zoom').value=1;display();
}
function display(){
 const index=$('photo').selectedIndex,p=samples[index],n=p.gt.length;
 $('pos').textContent=(index+1)+' / '+samples.length;
 const z=Number($('zoom').value),x=Math.min(p.w-p.w/z,Math.max(0,(centre[0]-.5/z)*p.w)),y=Math.min(p.h-p.h/z,Math.max(0,(centre[1]-.5/z)*p.h));
 const svgNS='http://www.w3.org/2000/svg';
 for(let i=0;i<2;i++){
  const k=$('side'+i).value, view=p.views[k];
  const svg=document.createElementNS(svgNS,'svg');
  svg.setAttribute('viewBox',[x,y,p.w/z,p.h/z].join(' '));
  svg.setAttribute('aria-label',p.label+' '+D.names[k]);svg.setAttribute('role','img');
  svg.style.aspectRatio=p.w+' / '+p.h;svg.style.cursor=z===1?'zoom-in':'crosshair';
  const img=document.createElementNS(svgNS,'image');img.setAttribute('href',p.src);
  img.setAttribute('width',p.w);img.setAttribute('height',p.h);svg.append(img);
  for(const [tag,box] of [...view.marks,...p.gt.map(t=>['gt',t])]){
   if(!$(tag).checked)continue;
   const [l,t,r,b,conf]=box,rect=document.createElementNS(svgNS,'rect');
   const caption=document.createElementNS(svgNS,'title');
   caption.textContent=({hit:'התאמה',miss:'החמצה',gt:'סימון ייחוס',extra:'ללא התאמה'})[tag]+(conf==null?'':' • '+pct(conf));
   rect.append(caption);
   for(const [attr,val] of Object.entries({x:l,y:t,width:r-l,height:b-t,class:tag}))rect.setAttribute(attr,val);
   svg.append(rect);
  }
  svg.onclick=e=>{
   const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
   if(point.x<x||point.x>x+p.w/z||point.y<y||point.y>y+p.h/z)return;
   centre=[point.x/p.w,point.y/p.h];if(z===1)$('zoom').value=2;display();
  };
  $('stage'+i).replaceChildren(svg);
  $('result'+i).textContent='זוהו '+view.hits+' מתוך '+n;
  $('detail'+i).innerHTML='<span>החמצות '+(n-view.hits)+'</span><span>ללא התאמה '+view.extra+'</span>'+(p.bern?'':'<b>קטנים '+ratio(view.small,p.small)+'</b>');
 }
 $('desc').textContent=p.label+'  ·  '+p.w+'×'+p.h+' px';
}
$('photo').onchange=()=>change($('photo').selectedIndex);
$('prev').onclick=()=>change($('photo').selectedIndex-1);
$('next').onclick=()=>change($('photo').selectedIndex+1);
for(const c of ['hit','miss','extra','gt','zoom'])$(c).onchange=display;
if(samples.length)change(0);else $('gallery').hidden=true;
</script>
</html>'''


if __name__ == "__main__":
    payload = json.dumps(prepare(), separators=(",",":"), ensure_ascii=False).replace("<", r"\u003c")
    target = OUT / "comparison.html"
    target.write_text(PAGE.replace("__PAYLOAD__", payload), encoding="utf-8")
    print(target)
