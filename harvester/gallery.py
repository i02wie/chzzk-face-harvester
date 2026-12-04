"""라이브러리 폴더의 모든 VOD 결과를 한 장의 HTML 갤러리로."""
from __future__ import annotations

import glob
import html
import json
import os

_CSS = """
:root{--bg:#0f1012;--card:#1a1b1f;--line:#2a2c31;--fg:#e9e9ec;--mut:#8b8d95;--acc:#00ffa3}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Pretendard","Apple SD Gothic Neo","Malgun Gothic",sans-serif}
header{position:sticky;top:0;z-index:5;background:rgba(15,16,18,.92);backdrop-filter:blur(8px);
border-bottom:1px solid var(--line);padding:14px 20px}
h1{font-size:16px;margin:0 0 10px;font-weight:600}h1 span{color:var(--mut);font-weight:400}
.f{display:flex;flex-wrap:wrap;gap:6px}
.f button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:999px;
padding:4px 11px;font:inherit;font-size:12px;cursor:pointer}
.f button.on{border-color:var(--acc);color:var(--acc)}
.f .ax{color:var(--mut);font-size:12px;align-self:center;margin:0 4px 0 10px}
main{padding:18px 20px 60px}
section h2{font-size:14px;margin:26px 0 10px;font-weight:600}section h2 small{color:var(--mut);font-weight:400}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}
.c{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.c img{display:block;width:100%;aspect-ratio:4/3;object-fit:cover;background:#000;cursor:zoom-in}
.m{padding:7px 9px;font-size:12px;color:var(--mut);display:flex;justify-content:space-between;gap:6px}
.m b{color:var(--fg);font-weight:500}.m a{color:var(--mut)}
.tg{padding:0 9px 8px;display:flex;gap:4px;flex-wrap:wrap}
.tg i{font-style:normal;font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 5px;color:var(--mut)}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.9);display:none;align-items:center;justify-content:center;z-index:9}
#lb img{max-width:94vw;max-height:94vh}#lb.on{display:flex}
"""

_JS = """
const btns=[...document.querySelectorAll('.f button')];
btns.forEach(b=>b.onclick=()=>{
  const on=!b.classList.contains('on'); btns.forEach(x=>x.classList.remove('on'));
  if(on) b.classList.add('on');
  document.querySelectorAll('section').forEach(s=>s.style.display=(!on||s.dataset.k===b.dataset.k)?'':'none');
});
const lb=document.getElementById('lb'),li=lb.querySelector('img');
document.querySelectorAll('.c img').forEach(i=>i.onclick=()=>{li.src=i.dataset.full||i.src;lb.classList.add('on')});
lb.onclick=()=>lb.classList.remove('on');
"""


def write_gallery(lib: str) -> str:
    picks = []
    for pj in sorted(glob.glob(os.path.join(lib, "_cache", "*", "picks.json"))):
        with open(pj, encoding="utf-8") as f:
            picks += [p for p in json.load(f) if os.path.exists(os.path.join(lib, p["file"]))]
    order = {"썸넬각": 0, "표정": 1, "손동작": 2, "큰리액션": 3}
    groups: dict[tuple, list] = {}
    for p in picks:
        groups.setdefault((p["axis"], p["category"]), []).append(p)
    keys = sorted(groups, key=lambda k: (order.get(k[0], 9), -len(groups[k]), k[1]))

    e = html.escape
    filt, last_axis = [], None
    for ax, cat in keys:
        if ax != last_axis and ax != cat:
            filt.append(f'<span class="ax">{e(ax)}</span>')
            last_axis = ax
        filt.append(f'<button data-k="{e(ax + "/" + cat)}">{e(cat)} {len(groups[(ax, cat)])}</button>')

    secs = []
    for ax, cat in keys:
        cards = []
        for p in sorted(groups[(ax, cat)], key=lambda p: -p.get("exag", p["score"])):
            full = f' data-full="{e(p["full_file"])}"' if p.get("full_file") else ""
            when = e(p["time"])
            if p.get("vod_url"):
                when = f'<a href="{e(p["vod_url"])}" target="_blank" title="{e(p.get("vod_title") or "")}">{when}</a>'
            tags = "".join(f"<i>{e(t)}</i>" for t in p.get("tags", []) if t != cat)
            cards.append(
                f'<div class="c"><img loading="lazy" src="{e(p["file"])}"{full} alt="">'
                f'<div class="m"><span>{when}</span><b title="과장도: 이 VOD 안에서 상위 %">'
                f'상위 {max(1, 100 - int(p.get("pct", p["score"]) * 100))}%</b></div>'
                + (f'<div class="tg">{tags}</div>' if tags else "") + "</div>")
        title = e(cat) if ax == cat else f"{e(ax)} · {e(cat)}"
        secs.append(f'<section data-k="{e(ax + "/" + cat)}"><h2>{title} '
                    f'<small>{len(cards)}장</small></h2><div class="g">{"".join(cards)}</div></section>')

    name = os.path.basename(os.path.abspath(lib))
    vods = len({p["vod_id"] for p in picks})
    doc = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{e(name)} 표정 라이브러리</title><style>{_CSS}</style></head><body>'
           f'<header><h1>{e(name)} <span>· VOD {vods}개 · {len(picks)}장</span></h1>'
           f'<div class="f">{"".join(filt)}</div></header><main>{"".join(secs)}</main>'
           f'<div id="lb"><img alt=""></div><script>{_JS}</script></body></html>')
    out = os.path.join(lib, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out
