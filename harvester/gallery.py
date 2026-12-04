"""라이브러리 폴더의 모든 VOD 결과를 한 장의 HTML 갤러리로 (캠 영역 크롭만, 과장도 순)."""
from __future__ import annotations

import glob
import html
import json
import os

_CSS = """
:root{--bg:#0f1012;--card:#1a1b1f;--line:#2a2c31;--fg:#e9e9ec;--mut:#8b8d95;--acc:#00ffa3}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Pretendard","Apple SD Gothic Neo","Malgun Gothic",sans-serif}
header{position:sticky;top:0;z-index:5;background:rgba(15,16,18,.94);backdrop-filter:blur(8px);
border-bottom:1px solid var(--line);padding:14px 20px}
h1{font-size:16px;margin:0 0 10px;font-weight:600}h1 span{color:var(--mut);font-weight:400}
.f{display:flex;flex-wrap:wrap;gap:6px}
.f button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:999px;
padding:4px 11px;font:inherit;font-size:12px;cursor:pointer}
.f button.on{border-color:var(--acc);color:var(--acc)}
main{padding:18px 20px 60px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}
.c{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.c .im{background:#000;display:flex;align-items:center;justify-content:center;aspect-ratio:4/3}
.c img{display:block;max-width:100%;max-height:100%;object-fit:contain;cursor:zoom-in}
.m{padding:7px 9px 2px;font-size:12px;color:var(--mut);display:flex;justify-content:space-between;gap:6px}
.m b{color:var(--acc);font-weight:600}.m a{color:var(--mut)}
.tg{padding:4px 9px 9px;display:flex;gap:4px;flex-wrap:wrap}
.tg i{font-style:normal;font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 5px;color:var(--fg)}
.px{padding:0 9px 8px;font-size:11px;color:var(--mut)}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.92);display:none;align-items:center;justify-content:center;z-index:9}
#lb img{max-width:94vw;max-height:94vh;image-rendering:auto}#lb.on{display:flex}
"""

_JS = """
const btns=[...document.querySelectorAll('.f button')];
btns.forEach(b=>b.onclick=()=>{
  const on=!b.classList.contains('on'); btns.forEach(x=>x.classList.remove('on'));
  if(on) b.classList.add('on');
  const k=on?b.dataset.k:null;
  document.querySelectorAll('.c').forEach(c=>c.style.display=(!k||c.dataset.t.split('|').includes(k))?'':'none');
});
const lb=document.getElementById('lb'),li=lb.querySelector('img');
document.querySelectorAll('.c img').forEach(i=>{
  i.onload=()=>{const p=i.closest('.c').querySelector('.px'); if(p) p.textContent=i.naturalWidth+'×'+i.naturalHeight+' px (원본 해상도 그대로)';};
  i.onclick=()=>{li.src=i.src;lb.classList.add('on')};
});
lb.onclick=()=>lb.classList.remove('on');
"""


def write_gallery(lib: str) -> str:
    picks = []
    for pj in sorted(glob.glob(os.path.join(lib, "_cache", "*", "picks.json"))):
        with open(pj, encoding="utf-8") as f:
            picks += [p for p in json.load(f) if os.path.exists(os.path.join(lib, p["file"]))]
    picks.sort(key=lambda p: -p.get("exag", 0))

    counts: dict[str, int] = {}
    for p in picks:
        for tg in p.get("tags") or [p["category"]]:
            counts[tg] = counts.get(tg, 0) + 1

    e = html.escape
    filt = [f'<button data-k="{e(k)}">{e(k)} {v}</button>'
            for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    cards = []
    for p in picks:
        tags = p.get("tags") or [p["category"]]
        when = e(p["time"])
        if p.get("vod_url"):
            when = f'<a href="{e(p["vod_url"])}" target="_blank" title="{e(p.get("vod_title") or "")}">{when}</a>'
        top = max(1, 100 - int(p.get("pct", 0) * 100))
        cards.append(
            f'<div class="c" data-t="{e("|".join(tags))}"><div class="im">'
            f'<img loading="lazy" src="{e(p["file"])}" alt=""></div>'
            f'<div class="m"><span>{when}</span><b title="과장도: 이 방송 안에서 상위 %">상위 {top}%</b></div>'
            f'<div class="tg">{"".join(f"<i>{e(t)}</i>" for t in tags)}</div><div class="px"></div></div>')

    name = os.path.basename(os.path.abspath(lib))
    vods = len({p["vod_id"] for p in picks})
    doc = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{e(name)} 표정 라이브러리</title><style>{_CSS}</style></head><body>'
           f'<header><h1>{e(name)} <span>· VOD {vods}개 · {len(picks)}장 · 크게 터진 순</span></h1>'
           f'<div class="f">{"".join(filt)}</div></header><main><div class="g">{"".join(cards)}</div></main>'
           f'<div id="lb"><img alt=""></div><script>{_JS}</script></body></html>')
    out = os.path.join(lib, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out
