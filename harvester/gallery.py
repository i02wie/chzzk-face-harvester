"""라이브러리 폴더의 모든 VOD 결과를 한 장의 HTML 갤러리로 (캠 영역 크롭만, 과장도 순)."""
from __future__ import annotations

import glob
import html
import json
import os
import urllib.parse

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
#webst{font-size:12px;font-weight:400;color:#7a776f}#webst.bad{color:#c0392b}
.c img{display:block;max-width:100%;max-height:100%;object-fit:contain;cursor:zoom-in}
.m{padding:7px 9px 2px;font-size:12px;color:var(--mut);display:flex;justify-content:space-between;gap:6px}
.m b{color:var(--acc);font-weight:600;white-space:nowrap}.m a{color:var(--mut)}
.m span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tg{padding:4px 9px 9px;display:flex;gap:4px;flex-wrap:wrap}
.tg i{font-style:normal;font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 5px;color:var(--fg)}
.px{padding:0 9px 8px;font-size:11px;color:var(--mut)}
.v{display:flex;gap:6px;padding:0 9px 9px}
.v button{flex:1;background:transparent;border:1px solid var(--line);border-radius:7px;color:var(--fg);
padding:5px 0;font-size:15px;cursor:pointer;filter:grayscale(1);opacity:.55}
.v button:hover{opacity:.9}
.c[data-v="1"] .up{background:rgba(0,255,163,.12);border-color:var(--acc);filter:none;opacity:1}
.c[data-v="-1"] .dn{background:rgba(255,80,80,.12);border-color:#ff5050;filter:none;opacity:1}
.c[data-v="0.5"] .md{background:rgba(255,210,122,.12);border-color:#ffd27a;filter:none;opacity:1}
.c[data-v="-1"]{opacity:.45}
.lk{color:#ffd27a}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.94);display:none;flex-direction:column;align-items:center;
justify-content:center;z-index:9;gap:12px}
#lb img{max-width:94vw;max-height:82vh}#lb.on{display:flex}
#lb .bar{display:flex;gap:10px;align-items:center;color:var(--mut);font-size:13px}
#lb .bar b{color:var(--fg);font-size:22px}
#lb[data-v="1"] .bar .s1,#lb[data-v="0.5"] .bar .s2,#lb[data-v="-1"] .bar .s3{color:var(--acc)}
#note{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);background:#2b2214;color:#ffd27a;
border:1px solid #5a4520;border-radius:8px;padding:8px 14px;font-size:12px;display:none;z-index:10}
.hint{color:var(--mut);font-size:12px;margin-top:8px}
.fz{padding:0 9px 9px;font-size:12px;color:var(--mut);min-height:0}
.fz a{color:var(--acc);text-decoration:none}.fz .w{color:#ffd27a}.fz .x{color:#ff7070}
#lb.fin img{background:repeating-conic-gradient(#bbb 0 25%,#eee 0 50%) 0 0/16px 16px}
#lb.fin.orig img{background:none}
#lbw{position:relative;display:inline-block;line-height:0;user-select:none}
#lb.cropping img{cursor:crosshair;max-height:76vh}
#crop{position:absolute;border:2px solid var(--acc);box-shadow:0 0 0 9999px rgba(0,0,0,.55);display:none;cursor:move}
#lb.cropping #crop{display:block}
#crop i{position:absolute;width:12px;height:12px;background:var(--acc);border-radius:2px}
#crop .nw{left:-7px;top:-7px}#crop .ne{right:-7px;top:-7px}#crop .sw{left:-7px;bottom:-7px}#crop .se{right:-7px;bottom:-7px}
#lb .ed{display:none;gap:8px;align-items:center;font-size:13px;color:var(--mut)}
#lb.fin:not(.cropping) .ed.edf,#lb.cropping .ed.edc{display:flex}
#lb.cropping .bar{display:none}
#lb .ed button{background:transparent;color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:5px 11px;
font-size:13px;cursor:pointer}#lb .ed button:hover{border-color:var(--acc);color:var(--acc)}
#lb .ed button.pri{background:var(--acc);color:var(--bg);border-color:var(--acc);font-weight:600}
#lb .ed button:disabled{opacity:.4;cursor:default}
.fz .st{background:none;border:none;color:var(--mut);font-size:15px;cursor:pointer;padding:0 4px 0 0;vertical-align:-1px}
.fz .st.on{color:#ffd23f}.fz .q{margin-left:6px;color:var(--mut);font-size:11px}
.c[data-star="1"]{border-color:#ffd23f}
#lb .ed button.on{color:#ffd23f;border-color:#ffd23f}
.finhint{display:none;color:var(--mut);font-size:12px;margin:0 0 8px}body.finview .finhint{display:block}
.tabs{display:flex;gap:8px;align-items:center;margin:0 0 10px}
.tabs button{background:transparent;color:var(--mut);border:1px solid var(--line);border-radius:8px;
padding:6px 14px;font:inherit;font-size:13px;cursor:pointer}
.tabs button.on{color:var(--bg);background:var(--acc);border-color:var(--acc);font-weight:600}
.tabs .zip{margin-left:auto;color:var(--acc);border-color:var(--acc);display:none}
body.finview .tabs .zip{display:inline-block}
.tabs .bulk{margin-left:auto;color:#ff7a7a;border-color:#ff5050}
.tabs .bulk[hidden],body.finview .tabs .bulk{display:none}
body.finview .c .im{background:repeating-conic-gradient(#3a3b40 0 25%,#2a2b30 0 50%) 0 0/18px 18px}
body.finview .v,body.finview .lk{display:none}
.fz a.dl{margin-left:8px;color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:1px 7px}
.fz a.dl:hover{border-color:var(--acc);color:var(--acc)}
.empty{color:var(--mut);padding:40px 0;text-align:center;display:none}
body.finview.none .empty{display:block}
"""

_JS = """
const LIB=document.body.dataset.lib;
const cards=()=>[...document.querySelectorAll('.c')].filter(c=>c.style.display!=='none');
const btns=[...document.querySelectorAll('.f button')];
let chip=null, view='all';
function chipOk(c){
  const k=chip; if(!k) return true;
  if(k==='__up') return c.dataset.v==='1'; if(k==='__dn') return c.dataset.v==='-1';
  if(k==='__md') return c.dataset.v==='0.5'; if(k==='__none') return c.dataset.v==='0';
  if(k==='__calm') return c.dataset.calm==='1';
  return c.dataset.t.split('|').includes(k);
}
function order(){
  if(document.getElementById('lb').classList.contains('on')) return;   // 크게 보는 중엔 순서 유지
  const g=document.querySelector('.g'); const all=[...g.children];
  const fin=view==='fin';
  const s=all.slice().sort((a,b)=>fin
    ? ((b.dataset.star==='1')-(a.dataset.star==='1')) || ((+b.dataset.q||0)-(+a.dataset.q||0)) || (a.dataset.i-b.dataset.i)
    : (a.dataset.i-b.dataset.i));
  if(s.some((c,i)=>c!==all[i])) s.forEach(c=>g.appendChild(c));
}
function apply(){
  const fin=view==='fin';
  order();
  document.body.classList.toggle('finview',fin);
  let n=0;
  document.querySelectorAll('.c').forEach(c=>{
    const done=c.dataset.done==='1';
    const show=!c.dataset.gone&&chipOk(c)&&(!fin||done);
    c.style.display=show?'':'none';
    const img=c.querySelector('img'); const want=(fin&&done)?finThumb(c):thumbUrl(c);
    if(img.getAttribute('src')!==want) img.setAttribute('src',want);
    if(show&&fin) n++;
  });
  const all=[...document.querySelectorAll('.c')].filter(c=>c.dataset.done==='1').length;
  document.getElementById('tabfin').textContent=`✂ 완성본 ${all}`;
  document.getElementById('zipbtn').textContent=`⬇ 보이는 ${n}장 한꺼번에 받기 (zip)`;
  document.body.classList.toggle('none',fin&&n===0);
  updBulk();
}
function updBulk(){
  const un=unrated(); const bb=document.getElementById('bulkdn'); if(bb.disabled) return;
  bb.hidden=!un.length||view==='fin';
  bb.textContent=`👎 평가 안 한 ${un.length}장 전부 지우기`+(chip&&chip!=='__none'?` (지금 필터 안에서)`:'');
}
// 지금 보이는 것 중 평가 안 한 사진 (태그 필터를 켜두면 그 안에서만)
function unrated(){
  return [...document.querySelectorAll('.c')].filter(c=>!c.dataset.gone&&c.dataset.v==='0'
    &&(chip===null||chip==='__none'||chipOk(c)));
}
async function bulkDislike(){
  const cs=unrated(); if(!cs.length) return;
  if(!saveOK){note('실행.bat → 5) 갤러리 열기 로 열었을 때 돼요');return;}
  if(!confirm(`평가 안 한 ${cs.length}장을 전부 👎 처리할까요?\n\n갤러리와 결과 폴더에서 빠지고 _cache/삭제됨 으로 옮겨져요.\n(원본 사진 폴더는 그대로, 👍/🤷 누른 사진은 안 건드려요)`)) return;
  const bb=document.getElementById('bulkdn'); bb.textContent='👎 정리하는 중…'; bb.disabled=true;
  try{
    const r=await fetch('/api/bulk_dislike',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({lib:LIB,files:cs.map(c=>c.dataset.f)})});
    const d=await r.json(); if(!r.ok) throw d.error||0;
    const gone=new Set(d.voted);
    cs.forEach(c=>{ if(gone.has(c.dataset.f)) c.remove(); });
    note(`👎 ${gone.size}장 정리했어요 (삭제됨 폴더로 옮김)`);
  }catch(e){note('정리 실패 — 프로그램 창이 켜져 있는지 확인해주세요');}
  bb.disabled=false; counts(); apply();
}
btns.forEach(b=>b.onclick=()=>{
  const on=!b.classList.contains('on'); btns.forEach(x=>x.classList.remove('on'));
  if(on) b.classList.add('on');
  chip=on?b.dataset.k:null; apply();
});
document.querySelectorAll('.tabs [data-view]').forEach(b=>b.onclick=()=>{
  view=b.dataset.view;
  document.querySelectorAll('.tabs [data-view]').forEach(x=>x.classList.toggle('on',x===b));
  apply();
});
async function zipVisible(){
  const files=[...document.querySelectorAll('.c')].filter(c=>c.style.display!=='none'&&c.dataset.done==='1').map(c=>c.dataset.f);
  if(!files.length) return;
  if(!saveOK){note('한꺼번에 받기는 실행.bat → 5) 갤러리 열기 로 열었을 때 돼요');return;}
  const b=document.getElementById('zipbtn'); const old=b.textContent; b.textContent='⬇ 묶는 중…';
  try{
    const r=await fetch('/api/zip',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({lib:LIB,files})});
    if(!r.ok) throw 0;
    const blob=await r.blob(); const a=document.createElement('a');
    a.href=URL.createObjectURL(blob); a.download=`${LIB}_완성본_${files.length}장.zip`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  }catch(e){note('묶어서 받기 실패 — 프로그램 창이 켜져 있는지 확인해주세요');}
  b.textContent=old;
}
document.getElementById('zipbtn').onclick=zipVisible;
document.getElementById('bulkdn').onclick=bulkDislike;
let saveOK=location.protocol.startsWith('http');
function note(m){const n=document.getElementById('note');n.textContent=m;n.style.display='block';}
if(!saveOK) note('평가를 저장하려면 실행.bat → 5) 갤러리 열기 로 열어주세요 (지금은 파일로 열려 있어서 저장이 안 돼요)');
async function vote(c,v){
  if(c.dataset.v===String(v)) v=0;
  if(v===-1&&saveOK){
    // 👎 = 삭제: 다음 사진을 먼저 정해두고 카드 빼기
    const cs=cards(); const nx=cs[cs.indexOf(c)+1]||cs[cs.indexOf(c)-1]||null;
    c.dataset.v='-1'; c.style.display='none'; c.dataset.gone='1';
    if(lb.classList.contains('on')&&cur===c){ if(nx&&nx!==c){openLb(nx);nx.scrollIntoView({block:'center'});} else lb.classList.remove('on'); }
    counts(); apply();
  } else {
    const wasFin=c.dataset.done==='1'&&v<0.75&&c.dataset.v==='1';
    c.dataset.v=String(v); syncLb(); counts();
    if(wasFin&&saveOK){                       // 👍 취소 → 완성본도 빠짐
      const z=c.querySelector('.fz'); if(z) z.innerHTML=''; c.dataset.done='0'; delete c.dataset.ver;
      if(lb.classList.contains('on')&&cur===c&&lb.classList.contains('fin')){
        const cs=cards(); const nx=cs[cs.indexOf(c)+1]||cs[cs.indexOf(c)-1]||null;
        apply(); if(nx&&nx!==c) openLb(nx); else lb.classList.remove('on');
      } else apply();
    }
  }
  if(!saveOK) return;
  try{const r=await fetch('/api/vote',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({lib:LIB,file:c.dataset.f,vote:v})}); if(!r.ok) throw 0;
      if(v===-1) c.remove();}
  catch(e){ if(v===-1){c.style.display='';delete c.dataset.gone;c.dataset.v='0';counts();}
            note('저장 실패 — 프로그램 창이 켜져 있는지 확인해주세요');}
}
function counts(){
  const all=[...document.querySelectorAll('.c')].filter(c=>!c.dataset.gone);
  const u=all.filter(c=>c.dataset.v==='1').length, d=all.filter(c=>c.dataset.v==='-1').length;
  const m=all.filter(c=>c.dataset.v==='0.5').length;
  document.getElementById('cnt').textContent=`👍 ${u} · 🤷 ${m} · 👎 ${d}`;
  if(document.getElementById('bulkdn')) updBulk();
}
document.querySelectorAll('.c').forEach(c=>{
  c.querySelector('.up').onclick=()=>vote(c,1);
  c.querySelector('.dn').onclick=()=>vote(c,-1);
  c.querySelector('.md').onclick=()=>vote(c,0.5);
  const i=c.querySelector('img');
  {const p=c.querySelector('.px'); if(p&&c.dataset.wh) p.textContent=c.dataset.wh+' px (원본 해상도 그대로)';}
  i.onclick=()=>{ if(view==='fin') showFin=true; openLb(c); };
});
const lb=document.getElementById('lb'),li=lb.querySelector('img');let cur=null;
let showFin=false;
// 목록에는 작은 미리보기(_t/…)만, 크게 볼 때만 원본 — 사진이 많아도 버벅이지 않게
function thumbUrl(c){return '_t/'+encodeURIComponent(c.dataset.f)+'?v=1';}
function finThumb(c){return c.dataset.done==='1'?'_t/_완성/'+encodeURIComponent(c.dataset.f)+'?v='+(c.dataset.ver||0):thumbUrl(c);}
function finUrl(c){return c.dataset.done==='1'?'_완성/'+encodeURIComponent(c.dataset.f)+'?v='+(c.dataset.ver||0):null;}
function openLb(c){if(cropping) endCrop();cur=c;const fu=finUrl(c);li.src=(showFin&&fu)?fu:c.dataset.f;
  lb.classList.toggle('fin',!!(showFin&&fu));lb.classList.toggle('orig',c.dataset.mode==='orig');
  lb.classList.add('on');syncLb();edSync();}
function syncLb(){if(cur) lb.dataset.v=cur.dataset.v;}
function step(d){const cs=cards();const i=cs.indexOf(cur);const n=cs[i+d];if(n){openLb(n);n.scrollIntoView({block:'center'});}}
lb.onclick=e=>{if(cropping) return; if(e.target===lb||e.target===li){lb.classList.remove('on');apply();}};
document.addEventListener('keydown',e=>{
  if(!lb.classList.contains('on')) return;
  if(cropping){ if(e.key==='Enter'){e.preventDefault();saveCrop();} else if(e.key==='Escape'){e.preventDefault();endCrop();openLb(cur);} return; }
  if(lb.classList.contains('fin')){
    if(e.key==='c'||e.key==='C'||e.key==='ㅊ'){e.preventDefault();startCrop();return;}
    if(e.key==='o'||e.key==='O'||e.key==='ㅐ'){e.preventDefault();toggleMode();return;}
    if(e.key==='s'||e.key==='S'||e.key==='ㄴ'){e.preventDefault();setStar(cur,cur.dataset.star!=='1');return;}
  }
  if(e.key==='Escape'){lb.classList.remove('on');apply();}
  else if(e.key==='ArrowRight') step(1); else if(e.key==='ArrowLeft') step(-1);
  else if(e.key==='1'||e.key==='ArrowUp'){e.preventDefault();vote(cur,1);setTimeout(()=>step(1),120);}
  else if(e.key==='2'){e.preventDefault();vote(cur,0.5);setTimeout(()=>step(1),120);}
  else if(e.key==='3'||e.key==='ArrowDown'){e.preventDefault();vote(cur,-1);if(!saveOK)setTimeout(()=>step(1),120);}
  else if(e.key==='f'||e.key==='F'||e.key==='ㄹ'){showFin=!showFin;openLb(cur);}
});
function setFin(c,st){
  const z=c.querySelector('.fz'); if(!z) return;
  const sig=JSON.stringify(st||null); if(c._sig===sig) return; c._sig=sig;   // 바뀐 카드만 다시 그리기
  if(!st){ z.innerHTML=''; c.dataset.done='0'; return; }
  if(st.st==='완성'){
    const changed=c.dataset.ver!==String(st.ver||0);
    c.dataset.done='1'; c.dataset.ver=String(st.ver||0); c.dataset.mode=st.mode||'cut';
    c.dataset.box=st.box?JSON.stringify(st.box):''; c.dataset.raw=st.raw?'1':'0';
    c.dataset.q=String(st.q??''); c.dataset.star=st.star?'1':'0';
    if(changed&&cur===c&&lb.classList.contains('on')&&lb.classList.contains('fin')&&!cropping) openLb(c);
    const u='_완성/'+encodeURIComponent(c.dataset.f)+'?v='+c.dataset.ver;
    const kind=st.mode==='orig'?'원본 유지':(st.mic?'마이크 지움+누끼':'누끼');
    const qt=st.qp?Object.entries(st.qp).map(([k,v])=>`${k} ${Math.round(v*100)}`).join(' · '):'';
    z.innerHTML=`<button class="st${st.star?' on':''}" title="베스트 (S) — 완성본 탭 맨 앞으로">${st.star?'★':'☆'}</button>`
      +`<a href="${u}" target="_blank">✂ 완성본 ✓ (${kind}${st.manual?' · 직접 자름':''})</a>`
      +`<a class="dl" href="${u}" download="${c.dataset.f}" title="이 완성본 받기">⬇ 받기</a>`
      +(st.q!=null?`<span class="q" title="품질 점수 — ${qt}">점수 ${st.q}</span>`:'')
      +(st.ext&&(st.ext.up||st.ext.dn)?`<span class="q ext" title="공유 사이트에서 받는 사람들이 누른 것">외부 👍${st.ext.up||0} 👎${st.ext.dn||0}</span>`:'')
      +(st.ext&&st.ext.used?`<span class="q ext" title="공유 사이트에서 '사용함'으로 체크됨">✓ 사용함</span>`:'')
      +(st.warn?` <span class="w" title="${st.warn}">⚠ 확인 필요</span>`:'');
    z.querySelector('.st').onclick=ev=>{ev.stopPropagation();setStar(c,c.dataset.star!=='1');};
  } else if(st.st.startsWith('실패')){ c.dataset.done='0'; z.innerHTML=`<span class="x" title="${st.st}">✂ 실패</span>`; }
  else { c.dataset.done='0'; z.textContent='✂ 완성본 '+(st.st==='대기'?'대기 중…':'만드는 중…'); }
}
// ── 완성본 고치기: 다시 자르기 / 원본으로 ──
const cropEl=document.getElementById('crop'), msg=document.getElementById('e-msg');
let cropping=false, rect=null, drag=null;
function edSync(){
  if(!cur) return;
  document.getElementById('e-mode').textContent=cur.dataset.mode==='orig'?'✂ 다시 누끼로 (O)':'↩ 누끼 말고 원본으로 (O)';
  const sb=document.getElementById('e-star'); const on=cur.dataset.star==='1';
  sb.textContent=on?'★ 베스트 (S)':'☆ 베스트 (S)'; sb.classList.toggle('on',on);
  msg.textContent='';
}
async function finEdit(body){
  if(!saveOK){note('실행.bat → 5) 갤러리 열기 로 열었을 때 돼요');return false;}
  msg.textContent='저장 중…';
  try{
    const r=await fetch('/api/fin_edit',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(Object.assign({lib:LIB,file:cur.dataset.f},body))});
    const d=await r.json(); if(!r.ok) throw d.error||'저장 실패';
    const c=cur; c.dataset.ver='';                 // 새 버전으로 다시 그리기
    setFin(c,d.st); apply(); showFin=true; openLb(c); msg.textContent='저장했어요 ✓';
    return true;
  }catch(e){msg.textContent=''; note(typeof e==='string'?e:'저장 실패 — 프로그램 창이 켜져 있는지 확인해주세요'); return false;}
}
async function setStar(c,on){
  if(!saveOK){note('실행.bat → 5) 갤러리 열기 로 열었을 때 돼요');return;}
  try{
    const r=await fetch('/api/fin_edit',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({lib:LIB,file:c.dataset.f,star:on})});
    const d=await r.json(); if(!r.ok) throw d.error||0;
    setFin(c,d.st); if(cur===c) edSync();
    apply();
  }catch(e){note('저장 실패 — 프로그램 창이 켜져 있는지 확인해주세요');}
}
document.getElementById('e-star').onclick=e=>{e.stopPropagation();setStar(cur,cur.dataset.star!=='1');};
document.getElementById('e-unlike').onclick=e=>{e.stopPropagation();
  if(confirm('👍를 취소할까요? 이 사진의 완성본(누끼)도 지워져요. 원본 사진은 갤러리에 남아요.')) vote(cur,0);};
function toggleMode(){ finEdit({mode:cur.dataset.mode==='orig'?'cut':'orig'}); }
document.getElementById('e-mode').onclick=e=>{e.stopPropagation();toggleMode();};
document.getElementById('e-auto').onclick=e=>{e.stopPropagation();finEdit({crop:'auto'});};
document.getElementById('e-crop').onclick=e=>{e.stopPropagation();startCrop();};
document.getElementById('c-ok').onclick=e=>{e.stopPropagation();saveCrop();};
document.getElementById('c-no').onclick=e=>{e.stopPropagation();endCrop();openLb(cur);};
document.getElementById('c-full').onclick=e=>{e.stopPropagation();rect=[0,0,1,1];drawRect();};
function startCrop(){
  if(!cur||cur.dataset.done!=='1') return;
  const orig=cur.dataset.mode==='orig';
  if(!orig&&cur.dataset.raw!=='1'){note('이 완성본은 자르기 전 누끼가 없어서 다시 자를 수 없어요 — 👍를 껐다 다시 눌러주세요');return;}
  cropping=true; lb.classList.add('cropping');
  // 자르기 전 전체(누끼 전체 또는 원본)를 보여주고, 지금 잘린 영역을 표시
  li.onload=()=>{li.onload=null; drawRect();};
  li.src=orig?cur.dataset.f:'_cache/누끼원본/'+encodeURIComponent(cur.dataset.f)+'?v='+cur.dataset.ver;
  try{rect=cur.dataset.box?JSON.parse(cur.dataset.box):[0,0,1,1];}catch(e){rect=[0,0,1,1];}
  drawRect();
}
function endCrop(){cropping=false;lb.classList.remove('cropping');drag=null;}
function drawRect(){
  if(!rect) return; const W=li.clientWidth,H=li.clientHeight;
  cropEl.style.left=(rect[0]*W)+'px'; cropEl.style.top=(rect[1]*H)+'px';
  cropEl.style.width=((rect[2]-rect[0])*W)+'px'; cropEl.style.height=((rect[3]-rect[1])*H)+'px';
}
function pt(e){const b=li.getBoundingClientRect();
  return [Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)),Math.min(1,Math.max(0,(e.clientY-b.top)/b.height))];}
document.getElementById('lbw').addEventListener('mousedown',e=>{
  if(!cropping) return; e.preventDefault(); e.stopPropagation();
  const p=pt(e), t=e.target;
  if(t.tagName==='I') drag={k:t.className,p,r:rect.slice()};
  else if(t===cropEl) drag={k:'move',p,r:rect.slice()};
  else { rect=[p[0],p[1],p[0],p[1]]; drag={k:'se',p,r:rect.slice()}; drawRect(); }
});
window.addEventListener('mousemove',e=>{
  if(!cropping||!drag) return;
  const p=pt(e), r=drag.r.slice(), dx=p[0]-drag.p[0], dy=p[1]-drag.p[1];
  if(drag.k==='move'){
    const w=r[2]-r[0],h=r[3]-r[1]; const x=Math.min(1-w,Math.max(0,r[0]+dx)), y=Math.min(1-h,Math.max(0,r[1]+dy));
    rect=[x,y,x+w,y+h];
  } else {
    let [x0,y0,x1,y1]=r;
    if(drag.k.includes('w')) x0=p[0]; if(drag.k.includes('e')) x1=p[0];
    if(drag.k.includes('n')) y0=p[1]; if(drag.k.includes('s')) y1=p[1];
    rect=[Math.min(x0,x1),Math.min(y0,y1),Math.max(x0,x1),Math.max(y0,y1)];
    if(drag.k==='se'&&drag.r[0]===drag.r[2]) rect=[Math.min(drag.p[0],p[0]),Math.min(drag.p[1],p[1]),Math.max(drag.p[0],p[0]),Math.max(drag.p[1],p[1])];
  }
  drawRect();
});
window.addEventListener('mouseup',()=>{drag=null;});
window.addEventListener('resize',()=>{if(cropping) drawRect();});
async function saveCrop(){
  if(!rect||rect[2]-rect[0]<0.02||rect[3]-rect[1]<0.02){note('영역이 너무 작아요 — 다시 끌어서 골라주세요');return;}
  const r=rect.map(v=>Math.round(v*100000)/100000);
  endCrop(); await finEdit({crop:r});
}
function webSt(w){
  const el=document.getElementById('webst'); if(!el) return;
  if(!w){ el.textContent=''; return; }
  const ago=t=>{const m=Math.round((Date.now()/1000-t)/60); return m<1?'방금':m<60?m+'분 전':Math.round(m/60)+'시간 전';};
  if(w.error&&(!w.last_ok||w.last_fail>w.last_ok)){ el.className='bad'; el.textContent='공유 사이트 올리기 실패: '+w.error; }
  else if(w.last_ok){ el.className=''; el.textContent=`공유 사이트 ${ago(w.last_ok)} 업데이트 ✓ (바뀐 게 있으면 15분 안에 몰아서 올려요)`; }
}
async function poll(){
  if(!saveOK) return;
  try{const r=await fetch('/api/finish?lib='+encodeURIComponent(LIB)); const d=await r.json();
    document.querySelectorAll('.c').forEach(c=>setFin(c,d.files[c.dataset.f])); apply(); webSt(d.web);}catch(e){}
}
setInterval(()=>{ if(!document.hidden) poll(); },4000);
counts(); apply(); poll();
"""


def _wh(path: str) -> str:
    """PNG 머리말에서 가로×세로만 읽기 (사진 전체를 안 열어서 빠름)."""
    try:
        with open(path, "rb") as f:
            h = f.read(24)
        if h[:8] == b"\x89PNG\r\n\x1a\n":
            return f"{int.from_bytes(h[16:20], 'big')}×{int.from_bytes(h[20:24], 'big')}"
    except OSError:
        pass
    return ""


def write_gallery(lib: str) -> str:
    picks = []
    for pj in sorted(glob.glob(os.path.join(lib, "_cache", "*", "picks.json"))):
        with open(pj, encoding="utf-8") as f:
            picks += [p for p in json.load(f) if os.path.exists(os.path.join(lib, p["file"]))]
    from .taste import load_feedback, vote_of
    from .finish import OUT_DIR, load_info
    fb = load_feedback(lib)
    finfo = load_info(lib)
    # 취향 점수가 있으면 과장도×취향, 없으면 과장도 순
    picks.sort(key=lambda p: -(p.get("exag", 0) * (0.4 + 1.2 * p["like"] if p.get("like") is not None else 1)))

    counts: dict[str, int] = {}
    for p in picks:
        for tg in p.get("tags") or [p["category"]]:
            counts[tg] = counts.get(tg, 0) + 1

    e = html.escape
    filt = ['<button data-k="__up">👍</button>', '<button data-k="__md">🤷 애매</button>',
            '<button data-k="__none">평가 안 한 것</button>']
    n_calm = sum(1 for p in picks if p.get("calm"))
    if n_calm:
        filt.append(f'<button data-k="__calm" title="몸은 차분한데 표정이 또렷한 컷">🌿 잔잔한 표정 {n_calm}</button>')
    filt += [f'<button data-k="{e(k)}">{e(k)} {v}</button>'
             for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    cards = []
    for ci, p in enumerate(picks):
        tags = p.get("tags") or [p["category"]]
        when = f'<span title="{e(p["time"])}">{e(p["time"])}</span>' if p.get("axis") == "가져옴" else e(p["time"])
        if p.get("vod_url"):
            when = f'<a href="{e(p["vod_url"])}" target="_blank" title="{e(p.get("vod_title") or "")}">{when}</a>'
        top = max(1, 100 - int(p.get("pct", 0) * 100))
        v = vote_of(fb, p["vod_id"], p["t"])
        v = 1 if v >= 0.75 else (-1 if v < 0 else (0.5 if v > 0 else 0))
        fz, done = "", 0
        if os.path.exists(os.path.join(lib, OUT_DIR, p["file"])):
            u = e(OUT_DIR + "/" + p["file"])
            fz = (f'<a href="{u}" target="_blank">✂ 완성본 ✓</a>'
                  f'<a class="dl" href="{u}" download="{e(p["file"])}" title="이 완성본 받기">⬇ 받기</a>')
            done = 1
        lk = (f' <span class="lk" title="취향 학습: 👍 받을 확률">♥{int(p["like"] * 100)}</span>'
              if p.get("like") is not None else "")
        cards.append(
            f'<div class="c" data-i="{ci}" data-wh="{e(_wh(os.path.join(lib, p["file"])))}" data-calm="{1 if p.get("calm") else 0}" data-t="{e("|".join(tags))}" data-f="{e(p["file"])}" data-v="{v}" data-done="{done}"><div class="im">'
            f'<img loading="lazy" decoding="async" src="_t/{e(urllib.parse.quote(p["file"]))}?v=1" alt=""></div>'
            f'<div class="m"><span>{when}</span><b title="과장도: 이 방송 안에서 상위 %">상위 {top}%{lk}</b></div>'
            f'<div class="tg">{"".join(f"<i>{e(t)}</i>" for t in tags)}</div><div class="px"></div>'
            f'<div class="v"><button class="up" title="좋아요 (1) — 다시 누르면 취소">👍</button>'
            f'<button class="md" title="애매 — 남겨두되 완성본은 안 만듦 (2)">🤷</button>'
            f'<button class="dn" title="별로 — 갤러리에서 지움 (3)">👎</button></div>'
            f'<div class="fz">{fz}</div></div>')

    name = os.path.basename(os.path.abspath(lib))
    vods = len({p["vod_id"] for p in picks})
    doc = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{e(name)} 표정 라이브러리</title><style>{_CSS}</style></head><body data-lib="{e(name)}">'
           f'<header><h1>{e(name)} <span>· VOD {vods}개 · {len(picks)}장 · 크게 터진 순 · <span id="cnt"></span></span> <span id="webst"></span></h1>'
           f'<div class="tabs"><button class="on" data-view="all">전체</button>'
           f'<button id="tabfin" data-view="fin">✂ 완성본</button>'
           f'<button class="bulk" id="bulkdn" hidden></button>'
           f'<button class="zip" id="zipbtn">⬇ 한꺼번에 받기 (zip)</button></div>'
           f'<div class="f">{"".join(filt)}</div>'
           f'<div class="finhint">⭐ 베스트로 찍은 것 먼저, 그다음 품질 점수 순 (표정 크기 30 · 얼굴 선명도 30 · 누끼 깔끔함 20 · 얼굴 크기 20). '
           f'☆를 눌러 베스트로 찍거나, 크게 열어서 S.</div>'
           f'<div class="hint">👍/👎를 누르면 취향을 배워서 다음 수집·다시 고르기 때 반영해요. '
           f'사진을 크게 연 상태에서 ← → 이동 · 1 = 👍 · 2 = 🤷 애매 · 3 = 👎(지우기) · F = 완성본(누끼) 보기<br>'
           f'👍 누른 컷은 자동으로 배경 누끼를 따서 _완성 폴더에 저장해요 (원본 픽셀은 그대로). '
           f'🤷 애매는 남겨두기만 하고, 👎는 갤러리에서 바로 지워요 (원본은 그대로, 싫어하는 취향은 계속 학습).<br>'
           f'완성본은 사람에 맞춰 자동으로 잘려요. 크게 연 완성본에서 C = 다시 자르기 · O = 누끼가 별로면 원본으로 두기 · S = ⭐ 베스트. 👍를 다시 누르면 좋아요 취소.</div></header>'
           f'<main><div class="g">{"".join(cards)}</div>'
           f'<div class="empty">아직 완성본이 없어요. 전체 탭에서 마음에 드는 컷에 👍를 누르면 누끼가 만들어져요.</div></main>'
           f'<div id="lb"><div id="lbw"><img alt=""><div id="crop"><i class="nw"></i><i class="ne"></i><i class="sw"></i><i class="se"></i></div></div>'
           f'<div class="ed edf"><button id="e-crop">✂ 다시 자르기 (C)</button><button id="e-auto">⟲ 자동 자르기</button>'
           f'<button id="e-mode">↩ 누끼 말고 원본으로 (O)</button><button id="e-star">☆ 베스트 (S)</button>'
           f'<button id="e-unlike">👍 취소</button><span id="e-msg"></span></div>'
           f'<div class="ed edc"><span>끌어서 남길 영역을 고르세요 (모서리·가운데를 잡고 조절)</span>'
           f'<button class="pri" id="c-ok">저장 (Enter)</button><button id="c-full">전체</button><button id="c-no">취소 (Esc)</button></div>'
           f'<div class="bar"><b class="s1">👍 1</b><b class="s2">🤷 2</b><b class="s3">👎 3</b>'
           f'<span>F 완성본 · ← → 이동 · Esc 닫기</span></div></div><div id="note"></div>'
           f'<script>{_JS}</script></body></html>')
    out = os.path.join(lib, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out
