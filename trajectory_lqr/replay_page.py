"""The side-by-side replay as one HTML page: play, pause, scrub and change speed in any browser, with nothing to install."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from trajectory_lqr.video import DRIVERS, record

TITLES = {"rules": "Rule-based planner", "filter_first": "Kalman filter + LSTM + LQR"}


def pack(run, title):
    """Keep every recorded step (0.1 s), rounded to centimetres."""
    r = lambda v, n=2: round(float(v), n)
    box = lambda b: [r(b[0]), r(b[1]), r(b[2], 3), r(b[3]), r(b[4])]
    return dict(title=title, end=run["end"], roads=[[[r(x, 1), r(y, 1)] for x, y in line] for line in run["roads"]],
                frames=[dict(me=box(f["me"]), v=round(f["kmh"]), cars=[box(c) for c in f["cars"]],
                             paths=[[[r(x, 1), r(y, 1)] for x, y in p] for p in f["paths"]]) for f in run["frames"]])


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Driving replay: rule-based planner and full system</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#f4f5f6,#15181b);--panel:light-dark(#fff,#1e2226);--ink:light-dark(#1d2125,#eceef0);--soft:light-dark(#5c646d,#a2abb4);--road:light-dark(#b4bac2,#525b65);--car:light-dark(#5a6270,#9aa4b0);--me:light-dark(#1668d9,#5b9dff);--path:light-dark(#d97400,#ffa640)}
*{box-sizing:border-box}body{margin:0;padding:24px 16px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto}h1{font-size:1.5rem;line-height:1.25;margin:0 0 4px}p{margin:0 0 16px;color:var(--soft)}
.views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}
figure{margin:0;background:var(--panel);border-radius:10px;overflow:hidden}figcaption{padding:10px 14px;display:flex;justify-content:space-between;gap:12px;font-weight:600}
figcaption span{font-weight:400;color:var(--soft);font-variant-numeric:tabular-nums}canvas{display:block;width:100%;aspect-ratio:1}
.note{margin:16px 0}.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:16px 0}input[type=range]{flex:1 1 200px;accent-color:var(--me)}
button,select{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--road);border-radius:8px;padding:6px 14px;min-height:40px}button{min-width:84px}
</style></head><body><main>
<h1>The same road, two drivers</h1>
<p>Blue: our car. Grey: other cars. Orange: where each driver expects them to go in the next 5 seconds. Recorded in the MetaDrive simulator.</p>
<div class="bar"><button id="play">Pause</button><input id="time" type="range" min="0" step="0.1" value="0" aria-label="Time"><label>Speed <select id="speed"><option value="0.5">0.5x</option><option value="1">1x</option><option value="2" selected>2x</option><option value="4">4x</option></select></label></div>
<div class="views" id="views"></div>
<p class="note">One example, not evidence that one driver is better. Scores over 120 drives each are in the project's results.</p>
</main><script>
const RUNS=__DATA__,VIEW=42,$=id=>document.getElementById(id);
const last=Math.max(...RUNS.map(r=>r.frames.length-1))/10;$("time").max=last;
const css=n=>{const e=document.createElement("i");e.style.color=`var(${n})`;document.body.append(e);const c=getComputedStyle(e).color;e.remove();return c};
let col;const colours=()=>col=Object.fromEntries(["road","car","me","path"].map(k=>[k,css("--"+k)]));colours();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",()=>{colours();draw()});
const views=RUNS.map(r=>{const f=document.createElement("figure");f.innerHTML="<figcaption><b></b><span></span></figcaption><canvas></canvas>";f.querySelector("b").textContent=r.title;$("views").append(f);
 return{r,label:f.querySelector("span"),canvas:f.querySelector("canvas")}});
const turn=(a,b,k)=>a+Math.atan2(Math.sin(b-a),Math.cos(b-a))*k,mix=(a,b,k)=>[a[0]+(b[0]-a[0])*k,a[1]+(b[1]-a[1])*k,turn(a[2],b[2],k),a[3],a[4]];
function near(c,list){let best=null,d=4;for(const o of list){const e=Math.hypot(o[0]-c[0],o[1]-c[1]);if(e<d&&Math.abs(o[3]-c[3])<.05){d=e;best=o}}return best||c}
let t=0,playing=!matchMedia("(prefers-reduced-motion: reduce)").matches,before=null;
function draw(){for(const{r,label,canvas}of views){
 const n=r.frames.length-1,i=Math.min(Math.floor(t*10+1e-6),n),k=i<n?t*10-i:0,a=r.frames[i],b=r.frames[Math.min(i+1,n)],me=mix(a.me,b.me,k);
 const px=Math.round(canvas.clientWidth*devicePixelRatio);if(canvas.width!==px)canvas.width=canvas.height=px;
 const g=canvas.getContext("2d"),z=px/(2*VIEW);g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,px,px);g.setTransform(z,0,0,-z,px/2-me[0]*z,px/2+me[1]*z);
 const line=p=>{g.beginPath();p.forEach((q,j)=>j?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]));g.stroke()};
 g.strokeStyle=col.road;g.lineWidth=.12;r.roads.forEach(line);
 g.strokeStyle=col.path;g.lineWidth=.35;g.globalAlpha=.65;a.paths.forEach(line);g.globalAlpha=1;
 const car=(c,colour)=>{g.save();g.translate(c[0],c[1]);g.rotate(c[2]);g.fillStyle=colour;g.fillRect(-c[3]/2,-c[4]/2,c[3],c[4]);g.restore()};
 a.cars.forEach(c=>car(mix(c,near(c,b.cars),k),col.car));car(me,col.me);
 label.textContent=i>=n?`${r.end} after ${Math.round(r.frames.length/10)} s`:`${Math.floor(t)} s, ${a.v} km/h`}
 $("time").value=t;$("play").textContent=playing?"Pause":"Play"}
function tick(now){if(playing&&before!==null){t=Math.min(last,t+(now-before)/1000*$("speed").value);if(t>=last)playing=false;draw()}before=now;requestAnimationFrame(tick)}
$("play").onclick=()=>{if(!playing&&t>=last)t=0;playing=!playing;draw()};$("time").oninput=e=>{t=+e.target.value;playing=false;draw()};addEventListener("resize",draw);draw();requestAnimationFrame(tick);
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", default="junctions")
    p.add_argument("--road", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("docs/replay.html"))
    a = p.parse_args()
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(record, [(n, a.scenario, a.road) for n in DRIVERS]))
    data = json.dumps([pack(r, TITLES[n]) for r, n in zip(runs, DRIVERS)], separators=(",", ":"))
    a.out.write_text(PAGE.replace("__DATA__", data))
    print([(r["end"], len(r["frames"]) / 10) for r in runs], a.out, round(a.out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
