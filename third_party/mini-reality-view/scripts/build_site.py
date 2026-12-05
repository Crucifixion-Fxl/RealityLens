"""Build the live project page: docs/index.html (GitHub Pages serves /docs).

Owner, 1 Dec: the page is ONLY the news, newest first, paginated back to day 1, with a "Currently trying" card on top
and filters by approach (image model / video model / splatting / other). Pictures and videos wherever they make sense.
Inputs:
  scripts/site_news.json  list of {when, text, tags[], img?, video?}   (img / video paths are relative to docs/)
  scripts/site_now.json   {title, text, img?, tags[]}                   (the "Currently trying" card)
usage: python3 scripts/build_site.py
"""
import html, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
MON = {"Nov": 11, "Dec": 12, "Jan": 1}
TAGS = [("all", "Everything"), ("image", "Image model"), ("video", "Video model"), ("splat", "Splatting"), ("other", "Other")]


def key(w):
    m = re.match(r"\s*(\d+)\s+(\w{3}),?\s*(\d+):(\d+)", w)
    return (MON.get(m.group(2), 0), int(m.group(1)), int(m.group(3)), int(m.group(4))) if m else (0, 0, 0, 0)


news = json.load(open(P("scripts", "site_news.json")))
news.sort(key=lambda x: key(x["when"]), reverse=True)
for x in news:
    for k in ("img", "video"):
        if x.get(k) and not os.path.exists(P("docs", x[k])):
            x.pop(k)
now = json.load(open(P("scripts", "site_now.json"))) if os.path.exists(P("scripts", "site_now.json")) else None
if now and now.get("img") and not os.path.exists(P("docs", now["img"])):
    now.pop("img")
first = min((key(x["when"]) for x in news), default=(11, 24, 0, 0))
# ---- "How the pipeline works": the real-look pipeline on one real frame (scene-0234, tick 90) ----
def _card(img, tag, label, cls):
    return (f'<figure class="hc {cls}"><img src="figs/how_{img}.jpg" alt="{label}" data-zoom loading="lazy">'
            f'<figcaption><b>{tag}</b> {label}</figcaption></figure>')
_A = '<div class="ha" aria-hidden="true">&rarr;</div>'
HOW = (f'<section class="how" id="how"><h2 class="sec">How the pipeline works</h2>'
       f'<p class="lede">One real frame, every step: six real cameras in, a real-looking chase view of our car out.</p>'
       f'<div class="hflow">'
       f'<div class="hcol">{_card("rl_cams", "In", "6 real cameras", "io")}</div>{_A}'
       f'<div class="hcol">{_card("rl_splat", "1", "3D splatting (DrivingForward), seen from 7.5 m behind; black = unseen", "per")}</div>{_A}'
       f'<div class="hcol">{_card("rl_vace", "2", "video model (Wan VACE, trained on real photos) repairs and fills", "gen")}</div>{_A}'
       f'<div class="hcol">{_card("rl_final", "3", "our car pasted on &rarr; chase view", "io")}</div>'
       f'</div></section>')
data = json.dumps({"news": news, "now": now, "tags": TAGS, "day0": [first[0], first[1]]}).replace("</", "<\\/")

page = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mini Reality View</title>
<meta name="description" content="A home-made Tesla Reality View: six car cameras in, a chase view of the car out. Daily lab news.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Crimson+Pro:ital,wght@0,300;0,400;0,600;1,300;1,400&family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=JetBrains+Mono:wght@300;400&display=swap">
<style>
:root{
  --bg:#fdfbf7; --ink:#1a1a1a; --muted:#6b6b6b;
  --accent:#8b7355; --accent-light:#b09a7e; --border:#e8e3dc;
  --link:#5d7a8a; --link-hover:#3d5a6a; --panel:#f6f4ef;
  --image:#fbf3c7; --image-b:#d6c262; --video:#d4eaf9; --video-b:#7cb2dc;
  --splat:#dcefd6; --splat-b:#8cc283; --other:#f9e0d5; --other-b:#dba38b;
  --dot:rgba(120,112,100,.28);
  --serif:'Crimson Pro',Georgia,serif; --display:'Cormorant Garamond',Georgia,serif; --mono:'JetBrains Mono',ui-monospace,Menlo,monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
html{-webkit-text-size-adjust:100%}
body{background-color:var(--bg);background-image:radial-gradient(circle at center,var(--dot) 1px,transparent 1.5px);
  background-size:29px 29px;background-position:14px 14px;color:var(--ink);font-family:var(--serif);font-size:18px;line-height:1.75;
  -webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale}
button{font:inherit;color:inherit;cursor:pointer}
:focus-visible{outline:1px solid var(--link);outline-offset:3px}
a{color:var(--link);text-decoration:none;border-bottom:1px solid rgba(93,122,138,.3)}
a:hover{color:var(--link-hover);border-bottom-color:var(--link-hover)}
.page{max-width:780px;margin:0 auto;padding:2.5rem 1.25rem 4rem}
header.top{text-align:center;margin:3.5rem auto 2.5rem;max-width:680px}
header.top h1{font-family:var(--display);font-weight:300;font-size:2.6rem;letter-spacing:.05em;line-height:1.2;margin-bottom:.5rem}
header.top .byline{font-size:1rem;color:var(--muted);letter-spacing:.02em;font-style:italic}
header.top::after{content:'';display:block;width:60px;height:1px;background:var(--accent-light);opacity:.5;margin:2.2rem auto 0}
.card{background:rgba(253,251,247,.92);border:1px solid var(--border);border-radius:3px;padding:1.4rem 1.5rem 1.5rem;margin:0 0 2.6rem;
  box-shadow:0 1px 0 rgba(0,0,0,.02)}
.card .label{font-family:var(--display);font-style:italic;font-size:1.5rem;color:var(--accent);line-height:1.2;margin-bottom:.6rem;display:flex;align-items:center;gap:.6rem}
.card .label::before{content:'';width:9px;height:9px;border-radius:50%;background:#c0563c;box-shadow:0 0 0 4px rgba(192,86,60,.15);animation:pulse 2.4s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 7px rgba(192,86,60,.05)}}
@media (prefers-reduced-motion:reduce){.card .label::before{animation:none}}
.card p{text-align:justify;hyphens:auto;line-height:1.8}
.filters{display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;margin:0 0 2rem}
.filters button{background:var(--panel);border:1px solid var(--border);border-radius:999px;padding:.2rem .9rem;font-size:.95rem;line-height:1.6}
.filters button .n{font-family:var(--mono);font-size:.72rem;color:var(--muted);margin-left:.35rem}
.filters button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.filters button[aria-pressed=true] .n{color:#d6d1c8}
h2.sec{font-family:var(--display);font-weight:400;font-style:italic;font-size:1.6rem;color:var(--accent);text-align:center;margin:0 0 1.2rem}
.day{font-family:var(--display);font-size:1.25rem;font-weight:600;letter-spacing:.04em;color:var(--ink);margin:2.2rem 0 .8rem;
  display:flex;align-items:center;gap:.8rem}
.day::after{content:'';flex:1;height:1px;background:var(--border)}
.day .dn{font-family:var(--mono);font-weight:300;font-size:.72rem;color:var(--muted);letter-spacing:0}
article{background:rgba(253,251,247,.9);box-shadow:0 0 0 .5rem rgba(253,251,247,.9);margin:0 0 1.9rem}
article .meta{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;margin-bottom:.25rem}
article time{font-family:var(--mono);font-size:.78rem;font-weight:300;color:var(--muted)}
.tag{font-family:var(--mono);font-size:.68rem;font-weight:400;padding:.05rem .45rem;border-radius:2px;border:1px solid}
.tag.image{background:var(--image);border-color:var(--image-b)} .tag.video{background:var(--video);border-color:var(--video-b)}
.tag.splat{background:var(--splat);border-color:var(--splat-b)} .tag.other{background:var(--other);border-color:var(--other-b)}
article p{text-align:justify;hyphens:auto;line-height:1.8}
figure{margin:.8rem 0 0}
figure img{display:block;width:100%;height:auto;border:1px solid var(--border);border-radius:3px;background:var(--panel)}
.vid{display:inline-block;margin-top:.55rem;font-size:.95rem}
.vid::before{content:'\25B6';font-size:.7em;margin-right:.4rem;color:var(--accent)}
.pager{display:flex;justify-content:center;align-items:center;flex-wrap:wrap;gap:.35rem;margin:2.6rem 0 0}
.pager button{min-width:2.2rem;padding:.15rem .6rem;border:1px solid var(--border);background:var(--panel);border-radius:3px;font-size:.95rem}
.pager button[aria-current=page]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.pager button:disabled{opacity:.35;cursor:default}
.empty{text-align:center;color:var(--muted);font-style:italic}
footer{text-align:center;color:var(--muted);font-size:.9rem;font-style:italic;margin-top:3.5rem}
dialog{border:0;padding:0;background:transparent;max-width:96vw}
dialog::backdrop{background:rgba(26,26,26,.82)}
dialog img{max-width:96vw;max-height:90vh;display:block;border-radius:3px}
.jump{margin-top:.6rem;font-size:.95rem}
/* how the pipeline works: wide picture flow */
.how{margin:0 0 3rem;width:min(1500px,96vw);position:relative;left:50%;transform:translateX(-50%)}
.how .sec,.how .lede{text-align:center}
.how .lede{color:#3a342d;margin:0 auto 1rem}
.hflow{display:flex;align-items:center;gap:.6rem;background:rgba(253,251,247,.94);border:1px solid var(--border);border-radius:4px;padding:1rem}
.hcol{flex:1 1 0;display:flex;flex-direction:column;gap:.6rem;min-width:0}
.hcol.ref{flex:.8 1 0;border-left:2px dashed var(--border);padding-left:.8rem}
.ha{font-size:1.8rem;color:#9a5b2e;flex:0 0 auto}
.hc{margin:0;border:2px solid;border-radius:4px;overflow:hidden;background:#fff}
.hc img{display:block;width:100%;height:auto;cursor:zoom-in}
.hc figcaption{font-size:.85rem;padding:.25rem .45rem;line-height:1.3}
.hc figcaption b{font-family:var(--mono);font-size:.75rem;margin-right:.3rem}
.hc.io{border-color:var(--splat-b)} .hc.io figcaption{background:var(--splat)}
.hc.per{border-color:var(--image-b)} .hc.per figcaption{background:var(--image)}
.hc.ren{border-color:var(--other-b)} .hc.ren figcaption{background:var(--other)}
.hc.gen{border-color:var(--video-b)} .hc.gen figcaption{background:var(--video)}
.hc.exa{border-color:#b8b2a8} .hc.exa figcaption{background:#f3f1ec}
@media (max-width:800px){.hflow{flex-direction:column;align-items:stretch} .ha{transform:rotate(90deg);text-align:center} .hcol.two{flex-direction:row} .hcol.ref{border-left:0;padding-left:0;border-top:2px dashed var(--border);padding-top:.6rem}}
@media (max-width:560px){body{font-size:17px} header.top{margin-top:2rem} header.top h1{font-size:2rem} .card{padding:1.1rem}}
</style>
</head>
<body>
<div class="page">
<header class="top">
  <h1>Mini Reality View</h1>
  <div class="byline">A home-made Tesla Reality View: six car cameras in, a chase view of our car out. Lab news, newest first.</div>
  <div class="jump"><a href="#how">How the pipeline works</a> · <a href="#filters">News</a></div>
</header>
<section class="card" id="now" hidden></section>
__HOW__
<nav class="filters" id="filters" aria-label="Filter by approach"></nav>
<main id="list" aria-live="polite"></main>
<nav class="pager" id="pager" aria-label="Pages"></nav>
<footer>Code: <a href="https://github.com/TarunTomar122/mini-reality-view">github.com/TarunTomar122/mini-reality-view</a></footer>
</div>
<dialog id="zoom"><img alt=""></dialog>
<script>
const D = __DATA__;
const PER = 8, MONTHS = {Nov: 10, Dec: 11, Jan: 0};
const LABEL = Object.fromEntries(D.tags);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const dayOf = w => w.split(",")[0].trim();
function dayNum(w){ const [d, m] = dayOf(w).split(" "); const t = new Date(2026, MONTHS[m] ?? 10, +d), t0 = new Date(2026, D.day0[0] - 1, D.day0[1]);
  return Math.round((t - t0) / 864e5) + 1; }
function state(){ const h = new URLSearchParams(location.hash.slice(1)); return {f: h.get("f") || "all", p: Math.max(1, +h.get("p") || 1)}; }
function go(f, p){ location.hash = "f=" + f + "&p=" + p; }
function media(x){
  let s = "";
  if (x.img) s += `<figure><img src="${esc(x.img)}" alt="" loading="lazy" data-zoom></figure>`;
  if (x.video) s += `<a class="vid" href="${esc(x.video)}">Watch the video</a>`;
  return s;
}
function renderNow(){
  const n = D.now; if (!n) return; const el = document.getElementById("now");
  el.innerHTML = `<div class="label">${esc(n.title || "Currently trying")}</div><p>${esc(n.text)}</p>${media(n)}`; el.hidden = false;
}
function render(){
  const {f, p} = state();
  const items = D.news.filter(x => f === "all" || (x.tags || []).includes(f));
  document.getElementById("filters").innerHTML = D.tags.map(([k, lab]) => {
    const c = k === "all" ? D.news.length : D.news.filter(x => (x.tags || []).includes(k)).length;
    return `<button type="button" data-f="${k}" aria-pressed="${k === f}">${esc(lab)}<span class="n">${c}</span></button>`; }).join("");
  const pages = Math.max(1, Math.ceil(items.length / PER)), pg = Math.min(p, pages);
  const slice = items.slice((pg - 1) * PER, pg * PER);
  let out = "", lastDay = "";
  for (const x of slice){
    const d = dayOf(x.when);
    if (d !== lastDay){ out += `<div class="day">${esc(d)} <span class="dn">day ${dayNum(x.when)}</span></div>`; lastDay = d; }
    const tags = (x.tags || []).map(t => `<span class="tag ${esc(t)}">${esc(LABEL[t] || t)}</span>`).join("");
    out += `<article><div class="meta"><time>${esc(x.when)} UTC</time>${tags}</div><p>${esc(x.text)}</p>${media(x)}</article>`;
  }
  document.getElementById("list").innerHTML = out || `<p class="empty">Nothing here yet.</p>`;
  let pb = `<button type="button" data-p="${pg - 1}" ${pg <= 1 ? "disabled" : ""} aria-label="Newer">&larr; Newer</button>`;
  for (let i = 1; i <= pages; i++) pb += `<button type="button" data-p="${i}" ${i === pg ? 'aria-current="page"' : ""}>${i}</button>`;
  pb += `<button type="button" data-p="${pg + 1}" ${pg >= pages ? "disabled" : ""} aria-label="Older">Older &rarr;</button>`;
  document.getElementById("pager").innerHTML = pages > 1 ? pb : "";
}
document.getElementById("filters").addEventListener("click", e => { const b = e.target.closest("button[data-f]"); if (b) go(b.dataset.f, 1); });
document.getElementById("pager").addEventListener("click", e => { const b = e.target.closest("button[data-p]"); if (b && !b.disabled){ go(state().f, +b.dataset.p); window.scrollTo({top: document.getElementById("filters").offsetTop - 16}); } });
document.addEventListener("click", e => { const i = e.target.closest("img[data-zoom]"); if (!i) return; const z = document.getElementById("zoom"); z.querySelector("img").src = i.src; z.showModal(); });
document.getElementById("zoom").addEventListener("click", e => e.currentTarget.close());
window.addEventListener("hashchange", render);
renderNow(); render();
</script>
</body>
</html>
"""
open(P("docs", "index.html"), "w").write(page.replace("__HOW__", HOW).replace("__DATA__", data))
print(f"wrote docs/index.html: {len(news)} news items, {sum(1 for x in news if x.get('img'))} with pictures, "
      f"{sum(1 for x in news if x.get('video'))} with video; now-card {'on' if now else 'off'}")
