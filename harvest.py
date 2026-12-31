#!/usr/bin/env python3
"""치지직 다시보기 → 표정·손동작 썸네일 소스 수집기.

그냥 실행하면 메뉴가 나와요:   python harvest.py   (또는 실행.bat / 실행.command 더블클릭)

명령으로 쓰기:
  python harvest.py run <치지직 VOD URL 또는 영상파일> [--test]
  python harvest.py reselect <라이브러리 폴더>
  python harvest.py clean <라이브러리 폴더> --backend comfyui --workflow 워크플로.json
  python harvest.py update
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ── 시작 준비: 자동 업데이트 → 필요한 패키지 자동 설치 ─────────

def bootstrap(skip_update: bool) -> None:
    if not skip_update and not os.environ.get("HARVEST_UPDATED"):
        from harvester import updater
        try:
            if updater.update(HERE, quiet=True):
                os.environ["HARVEST_UPDATED"] = "1"
                # 새 코드로 다시 시작. (윈도우 os.execv 는 띄어쓰기 있는 경로를 둘로 쪼개서 subprocess 로)
                raise SystemExit(subprocess.call([sys.executable, *sys.argv]))
        except Exception as e:
            print(f"(업데이트 건너뜀: {e})")

    req = os.path.join(HERE, "requirements.txt")
    stamp = os.path.join(HERE, ".installed")
    with open(req, "rb") as f:
        h = hashlib.md5(f.read() + sys.version.encode()).hexdigest()
    done = open(stamp).read().strip() if os.path.exists(stamp) else ""
    if done != h:
        print("[준비] 필요한 프로그램 설치 중… (처음 한 번 / 업데이트 후에만)")
        print("       mediapipe·opencv 등 수백 MB라 인터넷 속도에 따라 몇 분 걸려요. 아래에 진행 막대가 나와요.\n")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                            "--progress-bar", "on", "-r", req])
        if r.returncode != 0:
            raise SystemExit("패키지 설치에 실패했어요. 위 메시지를 Claude에게 보여주세요.")
        with open(stamp, "w") as f:
            f.write(h)


# ── 설정 ─────────────────────────────────────────────────────

def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(path: str | None = None) -> dict:
    import yaml
    with open(os.path.join(HERE, "config.default.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    user = path or os.path.join(HERE, "config.yaml")
    if os.path.exists(user):
        with open(user, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg


def hms(s: str | None) -> float | None:
    if not s:
        return None
    sec = 0.0
    for p in s.strip().split(":"):
        sec = sec * 60 + float(p)
    return sec


def read_sources(items: list[str]) -> list[str]:
    out = []
    for it in items:
        if it.lower().endswith(".txt") and os.path.exists(it):
            with open(it, encoding="utf-8") as f:
                out += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        else:
            out.append(it)
    return out


# ── 명령 ─────────────────────────────────────────────────────

def make_ranges(a):
    """--start/--end 가 있으면 그 구간, --test 면 자동으로 고른 짧은 구간들, 아니면 전체(None)."""
    from harvester import sources
    start, end = hms(a.start), hms(a.end)
    if start is not None or end is not None:
        return lambda dur: [(start or 0.0, min(end or dur, dur))]
    if a.test:
        return lambda dur: sources.pick_test_ranges(dur, a.test_segments, a.test_minutes * 60)
    return None


def _fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    h, m, s_ = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}시간 {m}분" if h else (f"{m}분 {s_}초" if m else f"{s_}초")


def _speed_file(out_root: str) -> str:
    return os.path.join(out_root, "_속도기록.json")


def _load_speed(out_root: str) -> list:
    try:
        with open(_speed_file(out_root), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def estimate_text(rec: dict, hours: float = 8.0) -> str:
    """측정된 속도로 N시간 방송 전체 소요 시간 예상."""
    dl = rec.get("dl_per_hour")
    an = rec["an_per_hour"] * hours
    ex = rec["ex_sec"] * min(4.0, hours / max(rec["video_h"], 0.05))
    parts = []
    if dl:
        parts.append(f"다운로드 약 {_fmt_dur(dl * hours)}")
    parts += [f"분석 약 {_fmt_dur(an)}", f"저장 약 {_fmt_dur(ex)}"]
    total = (dl or 0) * hours + an + ex
    return f"{hours:g}시간 방송 전체: " + " + ".join(parts) + f"  ≈ 총 {_fmt_dur(total)} (이 PC 기준)"


def report_speed(out_root: str, dl_sec: float | None, run: dict) -> None:
    if not run.get("video_sec"):
        return
    vh = run["video_sec"] / 3600
    rec = {"video_h": vh, "an_per_hour": run["analyze_sec"] / vh, "ex_sec": run.get("export_sec", 0),
           "dl_per_hour": (dl_sec / vh) if dl_sec and dl_sec > 5 else None}
    print(f"\n[소요 시간] 영상 {_fmt_dur(run['video_sec'])} 분량 → "
          + (f"다운로드 {_fmt_dur(dl_sec)} · " if rec["dl_per_hour"] else "")
          + f"분석 {_fmt_dur(run['analyze_sec'])} · 저장 {_fmt_dur(rec['ex_sec'])}")
    if not rec["dl_per_hour"]:
        old = next((r for r in reversed(_load_speed(out_root)) if r.get("dl_per_hour")), None)
        rec["dl_per_hour"] = old["dl_per_hour"] if old else None
    print(f"[예상] {estimate_text(rec)}")
    hist = (_load_speed(out_root) + [rec])[-5:]
    try:
        with open(_speed_file(out_root), "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=1)
    except OSError:
        pass


def cmd_run(a):
    """수집: 작업하는 동안 절전 막기 + 낮은 우선순위 (컴퓨터가 버벅이거나 멈추지 않게)."""
    from harvester import system
    system.lower_priority()
    with system.keep_awake() as awake:
        if awake:
            print("[안내] 작업이 끝날 때까지 컴퓨터가 절전 모드로 들어가지 않게 해둘게요 (화면은 꺼져도 괜찮아요)")
        return _cmd_run(a)


def _join_split_paths(items: list[str]) -> list[str]:
    """띄어쓰기에서 잘려 들어온 파일 경로 다시 붙이기 ('…\\2026-12-29', '18-33-30.mp4' → 하나)."""
    out, i = [], 0
    while i < len(items):
        cur = items[i]
        if not cur.startswith("http") and not os.path.exists(cur):
            for j in range(i + 1, len(items)):
                cand = " ".join(items[i:j + 1])
                if os.path.exists(cand):
                    cur, i = cand, j
                    break
        out.append(cur)
        i += 1
    return out


def _cmd_run(a):
    from harvester import pipeline, sources, video
    a.sources = _join_split_paths(a.sources)
    for s_ in a.sources:
        if re.match(r"^[A-Za-z]:[\\/]", s_) and not os.path.exists(s_):
            raise SystemExit(f"영상 파일을 찾을 수 없어요: {s_}")
    video.require_ffmpeg()
    cfg = load_cfg(a.config)
    if a.fps:
        cfg["analysis"]["fps"] = a.fps
    models = sources.ensure_models(os.path.join(HERE, "models"))
    os.makedirs(a.out, exist_ok=True)
    ranges = make_ranges(a)
    libs = []
    for src in read_sources(a.sources):
        print(f"\n━━ {src}")
        import time
        t0 = time.time()
        segments, vmeta = sources.fetch(src, a.out, a.cookies_from_browser, a.max_height, ranges,
                                        analysis_height=(cfg.get("download") or {}).get("analysis_height")
                                        if not a.max_height else None)
        dl_sec = time.time() - t0
        channel = a.channel
        if ranges:
            # 구간 분석 결과는 전체 분석 캐시와 섞이지 않게 따로
            tag = "test" if a.test and not (a.start or a.end) else \
                f"{int(hms(a.start) or 0)}-{int(hms(a.end) or 0)}"
            vmeta["id"] = f"{vmeta['id']}_{tag}"
            if tag == "test":
                channel = f"{a.channel or vmeta.get('channel') or 'local'}_테스트"
        print(f"   {vmeta.get('channel') or ''} · {vmeta.get('title')}")
        print("   분석 구간: " + ", ".join(
            f"{sources._hms(g['offset'] + g['start'])}~{sources._hms(g['offset'] + g['end'])}" for g in segments))
        libs.append(pipeline.run_one(segments, vmeta, cfg, models, a.out, channel,
                                     pipeline.parse_roi(a.roi), a.reanalyze))
        report_speed(a.out, dl_sec, pipeline.LAST_RUN)
        keep = (cfg.get("download") or {}).get("keep_video", False)
        if (a.delete_video or not keep) and str(vmeta.get("url", "")).startswith("http"):
            # 분석이 끝난 영상은 지움 (다시 고르기는 치지직 원본에서 장면만 가져와서 돼요) → 저장공간 확보
            gone = 0.0
            for f in {g["file"] for g in segments} | set(glob.glob(os.path.join(a.out, "_downloads", f"{vmeta['id'].split('_')[0]}*.part"))):
                try:
                    gone += os.path.getsize(f) / 1e9
                    os.remove(f)
                except OSError:
                    pass
            if gone:
                print(f"[정리] 분석이 끝난 영상 파일을 지웠어요 ({gone:.1f}GB 확보)")
    return libs


def cmd_reselect(a):
    from harvester import pipeline, sources, video
    video.require_ffmpeg()
    cfg = load_cfg(a.config)
    models = sources.ensure_models(os.path.join(HERE, "models"))
    metas = sorted(glob.glob(os.path.join(a.library, "_cache", "*", "meta.json")))
    if a.vod:
        metas = [m for m in metas if os.path.basename(os.path.dirname(m)) == a.vod]
    if not metas:
        raise SystemExit("이 폴더에서 분석 캐시를 찾지 못했어요.")
    lib = os.path.abspath(a.library)
    for mp in metas:
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        print(f"\n━━ {m['video'].get('title')}")
        pipeline.run_one(m["analysis"]["segments"], m["video"], cfg, models, os.path.dirname(lib),
                         os.path.basename(lib), "auto", reanalyze=False)
    return [lib]


def cmd_clean(a):
    from harvester import cleanup
    if a.backend == "comfyui":
        if not a.workflow:
            raise SystemExit("--workflow 에 ComfyUI API 포맷 JSON 경로를 주세요. (README 'ComfyUI 연결' 참고)")
        cleanup.clean_comfyui(a.library, a.workflow, a.comfy_url, a.remove, a.only, a.full, a.overwrite)
    else:
        cleanup.clean_rembg(a.library, a.rembg_model, a.only, a.full, a.overwrite)


def cmd_finish(a):
    from harvester import system
    with system.keep_awake():
        return _cmd_finish(a)


def make_cutouts(lib: str, files: list[str], cfg: dict) -> None:
    from harvester import finish
    print(f"[완성본] {len(files)}장: " + ("마이크 지우기 + 배경 누끼" if finish.wants_mic(cfg) else "배경 누끼")
          + " (원본 픽셀 그대로)")
    fin = finish.Finisher(os.path.join(HERE, "models"), cfg)
    picks = finish._picks(lib)
    from tqdm import tqdm
    warns = []
    for f in tqdm(files, desc="완성본", unit="장", dynamic_ncols=True,
                  bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt}장 [경과 {elapsed}, 남은 {remaining}]"):
        try:
            rep = finish.finish_one(fin, lib, f, picks)
            if rep.get("warn"):
                warns.append(f"{f}: {rep['warn']}")
        except Exception as e:
            tqdm.write(f"  ✗ {f}: {e}")
    for w in warns:
        print("  ⚠", w)
    print(f"[완료] → {os.path.join(lib, finish.OUT_DIR)}")


def _cmd_finish(a):
    from harvester import finish
    lib = a.library
    cfg = load_cfg()
    files = finish.pending(lib, cfg) if not a.all else sorted(finish._picks(lib))
    if not files:
        print("만들 사진이 없어요. 갤러리에서 👍를 눌러주세요.")
        return
    make_cutouts(lib, files, cfg)
    try:
        from harvester import netsync
        if netsync.ready():
            netsync.sync(os.path.dirname(os.path.abspath(lib)))
    except Exception as e:
        print(f"[웹] 외부 공유 갤러리 올리기 실패: {e}")


def cmd_import(a):
    from harvester import importer, sources
    from harvester.gallery import write_gallery
    cfg = load_cfg(a.config)
    models = sources.ensure_models(os.path.join(HERE, "models"))
    src = a.folder.strip().strip('"')
    if not os.path.isdir(src):
        raise SystemExit(f"폴더를 찾을 수 없어요: {src}")
    name = a.name or os.path.basename(os.path.abspath(src))
    lib = os.path.join(a.out, sources.safe_name(name, 40))
    importer.import_folder(src, lib, cfg, models)
    write_gallery(lib)
    return [lib]


def cmd_update(a):
    from harvester import updater
    updater.update(HERE, quiet=False)


# ── 메뉴 (아무 인자 없이 실행했을 때) ─────────────────────────

def open_path(p: str) -> None:
    try:
        if sys.platform.startswith("win"):
            os.startfile(p)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", p])
        else:
            subprocess.run(["xdg-open", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def clean_videos(root: str) -> None:
    """분석이 끝난 방송의 받은 영상 파일 지우기 (다시 고르기는 치지직 원본에서 가져와서 계속 돼요)."""
    import shutil
    dl = os.path.join(root, "_downloads")
    done = set()
    for mp in glob.glob(os.path.join(root, "*", "_cache", "*", "meta.json")):
        if os.path.exists(os.path.join(os.path.dirname(mp), "picks.json")):
            done.add(os.path.basename(os.path.dirname(mp)).split("_")[0])
    files = []
    for f in sorted(glob.glob(os.path.join(dl, "*"))):
        name = os.path.basename(f)
        vid = name.split(".")[0].split("_")[0]
        if vid in done and (name.endswith((".mp4", ".mkv", ".webm", ".m4a")) or ".part" in name):
            files.append(f)
    free = shutil.disk_usage(root).free / 1e9
    if not files:
        print(f"지울 영상이 없어요. (남은 저장공간 {free:.0f}GB)")
        return
    total = sum(os.path.getsize(f) for f in files) / 1e9
    print(f"\n분석이 끝난 방송의 영상 {len(files)}개 — 합계 {total:.1f}GB (지금 남은 공간 {free:.0f}GB)")
    for f in files:
        print(f"  {os.path.getsize(f) / 1e9:6.1f}GB  {os.path.basename(f)}")
    print("지워도 사진·평가·완성본은 그대로고, 다시 고르기는 치지직 원본에서 장면만 가져와서 계속 돼요.")
    if input("지울까요? (y = 지우기, 엔터 = 취소): ").strip().lower() not in ("y", "ㅛ", "yes"):
        print("취소했어요.")
        return
    for f in files:
        try:
            os.remove(f)
        except OSError as e:
            print(f"  ✗ {os.path.basename(f)}: {e}")
    print(f"[정리] 완료 — 남은 저장공간 {shutil.disk_usage(root).free / 1e9:.0f}GB")


def web_menu(root: str) -> None:
    """외부 공유용 웹 갤러리 설정 + 지금 올리기."""
    import webbrowser
    from harvester import netsync
    c = netsync.load_conf()
    if not c.get("site_id"):
        print("웹 갤러리 사이트 정보(netlify.json)가 없어요. Claude에게 '웹 갤러리 설정 파일' 을 다시 만들어 달라고 해주세요.")
        return
    if not c.get("token"):
        print("\n[웹] 처음 한 번만: Netlify '접근 키(토큰)'를 만들어서 붙여넣어 주세요.")
        print("  1) 지금 열리는 Netlify 페이지에서 'New access token' 누르기")
        print("  2) 이름은 아무거나 (예: 컷갤러리), 만료(Expiration)는 'No expiration' 추천")
        print("  3) 'Generate token' → 나온 긴 글자를 복사해서 아래에 붙여넣고 엔터")
        print("  (이 키는 이 컴퓨터의 netlify.json 에만 저장돼요. 다른 사람이나 채팅에 보여주지 마세요.)")
        webbrowser.open("https://app.netlify.com/user/applications#personal-access-tokens")
        tok = input("키 붙여넣기: ").strip()
        if not tok:
            return
        c["token"] = tok
        netsync.save_conf(c)
    # 👍 했는데 아직 누끼가 없는 사진부터 만들고 올리기 (갤러리를 안 켜도)
    from harvester import finish
    cfg = load_cfg()
    for lib in _libraries(root):
        files = finish.pending(lib, cfg)
        if files:
            print(f"[웹] {os.path.basename(lib)}: 아직 누끼가 없는 👍 사진 {len(files)}장부터 만들게요")
            try:
                make_cutouts(lib, files, cfg)
            except Exception as e:
                print(f"[완성본] 누끼를 만들지 못했어요: {e}\n   (누끼 전 사진은 원본 크롭으로 먼저 올라가요)")
    try:
        netsync.sync(root)
    except Exception as e:
        print(f"[웹] 올리기 실패: {e}")
        if "키" in str(e):
            c.pop("token", None)
            netsync.save_conf(c)
        return
    url = netsync.share_url(c)
    print(f"\n[웹] 공유 링크 (이 링크를 받은 사람만 볼 수 있어요):\n   {url}")
    print("   갤러리(5번)를 켜 두면 👍로 누끼가 만들어질 때마다 30초 안에 자동으로 반영돼요.")
    webbrowser.open(url)


def open_gallery(root: str, lib: str) -> None:
    """로컬 서버로 갤러리 열기 (👍/👎 저장되도록)."""
    import webbrowser
    from harvester import server
    from harvester.gallery import write_gallery
    from harvester import trash, taste
    try:                                    # 예전에 평가했는데 기록에서 사라진 것 되살리기 (자동 백업에서)
        allp = []
        for pj in glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
            with open(pj, encoding="utf-8") as f:
                allp += [p for p in json.load(f) if os.path.exists(os.path.join(lib, p["file"]))]
        r = taste.restore_lost_votes(lib, allp)
        if r:
            print(f"[평가] 기록에서 사라졌던 평가 {r}개를 자동 백업에서 되살렸어요")
    except Exception as e:
        print(f"[평가] 사라진 평가 확인 건너뜀: {e}")
    n = trash.purge_disliked(lib)
    if n:
        print(f"[정리] 👎 누른 {n}장을 갤러리에서 뺐어요 (원본은 그대로, 파일은 _cache/삭제됨 으로)")
    cfg = load_cfg()
    try:
        from harvester import importer
        importer.retag(lib, cfg)               # 새로 생긴 표정 분류(예: 겁먹음)를 가져온 사진에도 반영
    except Exception as e:
        print(f"[가져온 사진] 표정 분류 다시 붙이기 건너뜀: {e}")
    write_gallery(lib)
    url = server.gallery_url(root, lib, os.path.join(HERE, "models"), cfg)
    # 예전에 만든 완성본은 사람에 맞춰 한 번 다시 자르기 (뒤에서 조용히)
    import threading
    from harvester import finish
    threading.Thread(target=finish.migrate_outputs, args=(lib,), daemon=True).start()
    print(f"[갤러리] {url}\n   👍/👎 누르는 동안 이 검은 창은 켜 두세요.")
    try:
        from harvester import netsync
        if netsync.ready():
            netsync.start_auto(root)               # 외부 공유 갤러리 자동 반영
            print(f"[웹] 외부 공유 갤러리도 자동으로 맞춰둘게요 → {netsync.share_url(netsync.load_conf())}")
    except Exception as e:
        print(f"[웹] 자동 반영 시작 못 함: {e}")
    if (cfg.get("finish") or {}).get("auto", True):
        print("   👍 누른 컷은 이 창에서 자동으로 배경 누끼를 따서 _완성 폴더에 저장해요.")
        n = server.queue_pending(lib)
        if n:
            print(f"   👍 컷 {n}장도 이어서 (다시) 만들게요.")
    webbrowser.open(url)


def _libraries(root: str) -> list[str]:
    return sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(os.path.join(d, "_cache")))


def _split_sources(raw: str) -> list[str]:
    """주소/파일 경로 나누기. 따옴표로 감싼 경로("C:\\...\\a b.mp4")와 띄어쓰기 있는 파일 경로도 그대로."""
    out, cur, q = [], "", False
    for ch in raw:
        if ch == '"':
            q = not q
            continue
        if ch.isspace() and not q:
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    if len(out) > 1 and not all(o.startswith("http") or os.path.exists(o) for o in out) and os.path.exists(raw.strip('" ')):
        return [raw.strip('" ')]                         # 따옴표 없이 붙여넣은, 띄어쓰기 있는 파일 경로
    return out


def _choose_library(root: str) -> str | None:
    libs = _libraries(root)
    if not libs:
        print("아직 결과 폴더가 없어요. 먼저 1번이나 2번으로 수집해주세요.")
        return None
    for i, d in enumerate(libs, 1):
        print(f"  {i}) {os.path.basename(d)}")
    s = input("번호: ").strip()
    return libs[int(s) - 1] if s.isdigit() and 0 < int(s) <= len(libs) else None


def menu(parser) -> None:
    root = os.path.join(HERE, "library")
    while True:
        print("\n━━━━━━━━ 치지직 표정 수집기 ━━━━━━━━")
        print(" 1) 테스트로 짧게 수집  (방송 앞·중간·뒤 3분씩 4구간만 받아서)")
        print(" 2) 전체 수집")
        print(" 3) 다시 고르기  (👍/👎 평가나 config.yaml 바꾼 뒤 — 재분석 없이 몇 초)")
        print(" 5) 갤러리 열기  (👍/👎 평가 → 취향 학습)")
        print(" 6) 결과 폴더 열기")
        print(" 7) 👍 컷 완성본 한꺼번에 만들기  (배경 누끼)")
        print(" 8) 모아둔 사진 가져오기  (캠 영역만 잘라서 갤러리에 → 평가)")
        print(" 9) 외부 공유용 웹 갤러리  (누끼 완성본 → 인터넷 링크로 공유)")
        print("10) 다 쓴 영상 지우기  (저장공간 확보 — 분석 끝난 영상만)")
        print(" 0) 끝내기")
        try:
            c = input("번호: ").strip()
        except EOFError:
            return
        try:
            if c in ("1", "2"):
                recs = _load_speed(root)
                if c == "2" and recs:
                    print("  " + estimate_text(recs[-1]))
                raw = input("치지직 다시보기 주소 또는 내 컴퓨터의 영상 파일 경로 (여러 개면 띄어쓰기로): ").strip()
                url = _split_sources(raw)
                if not url:
                    continue
                args = ["run", *url, "--out", root]
                if any(os.path.isfile(u) for u in url):     # 내 컴퓨터 영상: 어느 스트리머 폴더에 넣을지
                    libs = _libraries(root)
                    if libs:
                        print("이 영상의 사진을 넣을 스트리머 폴더:")
                        for i, d in enumerate(libs, 1):
                            print(f"  {i}) {os.path.basename(d)}")
                        sel = input(f"번호 (엔터 = 1번 {os.path.basename(libs[0])}, 새 이름은 직접 입력): ").strip()
                        name = (os.path.basename(libs[int(sel) - 1]) if sel.isdigit() and 0 < int(sel) <= len(libs)
                                else (sel or os.path.basename(libs[0])))
                    else:
                        name = input("스트리머 이름 (폴더 이름): ").strip() or "local"
                    args += ["--channel", name]
                if c == "1":
                    args.append("--test")
                rng = input("특정 구간만? 예) 1:20:00-2:00:00  (그냥 엔터 = 안 함): ").strip()
                if rng and "-" in rng:
                    s, e = rng.split("-", 1)
                    args = [x for x in args if x != "--test"] + ["--start", s, "--end", e]
                a = parser.parse_args(args)
                for lib in a.func(a) or []:
                    open_gallery(root, lib)
            elif c == "3":
                lib = _choose_library(root)
                if lib:
                    a = parser.parse_args(["reselect", lib])
                    a.func(a)
                    open_gallery(root, lib)
            elif c == "5":
                lib = _choose_library(root)
                if lib:
                    open_gallery(root, lib)
            elif c == "6":
                os.makedirs(root, exist_ok=True)
                open_path(root)
            elif c == "7":
                lib = _choose_library(root)
                if lib:
                    a = parser.parse_args(["finish", lib])
                    a.func(a)
                    open_path(os.path.join(lib, "_완성"))
            elif c == "8":
                src = input("가져올 폴더 경로 (폴더를 이 창에 끌어다 놓아도 돼요): ").strip().strip('"')
                if not src:
                    continue
                libs = _libraries(root)
                print("어느 스트리머 갤러리에 넣을까요?")
                for i, d in enumerate(libs, 1):
                    print(f"  {i}) {os.path.basename(d)}")
                default = os.path.basename(os.path.abspath(src))
                pick = input(f"번호 (그냥 엔터 = 새로 '{default}'): ").strip()
                name = os.path.basename(libs[int(pick) - 1]) if pick.isdigit() and 0 < int(pick) <= len(libs) else default
                a = parser.parse_args(["import", src, "--name", name, "--out", root])
                for lib in a.func(a) or []:
                    open_gallery(root, lib)
            elif c == "9":
                web_menu(root)
            elif c == "10":
                clean_videos(root)
            elif c == "0":
                return
        except SystemExit as e:
            if e.code not in (0, None):
                print(e)
        except KeyboardInterrupt:
            print("\n(중단)")
        except Exception as e:  # 메뉴는 죽지 않게
            import traceback
            traceback.print_exc()
            print(f"\n⚠ 오류: {e}\n위 메시지를 Claude에게 보여주세요.")


def build_parser():
    p = argparse.ArgumentParser(description="치지직 다시보기 표정·손동작 수집기")
    p.add_argument("--no-update", action="store_true", help="시작할 때 업데이트 확인 안 함")
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="VOD 분석 + 수집")
    r.add_argument("sources", nargs="+", help="치지직 VOD URL / 영상 파일 / URL 목록 .txt")
    r.add_argument("--out", default=os.path.join(HERE, "library"), help="결과 루트 폴더")
    r.add_argument("--channel", help="스트리머 폴더 이름 (기본: 치지직 채널명)")
    r.add_argument("--config", help="내 설정 파일 (기본: config.yaml)")
    r.add_argument("--start", help="분석 시작 (예: 1:20:00). URL이면 이 구간만 다운로드")
    r.add_argument("--end", help="분석 끝 (예: 3:00:00)")
    r.add_argument("--test", action="store_true",
                   help="테스트 모드: 방송 앞·중간·뒤에서 짧은 구간 몇 개만 자동으로 골라 받고 분석")
    r.add_argument("--test-segments", type=int, default=4, help="테스트 구간 수 (기본 4)")
    r.add_argument("--test-minutes", type=float, default=3, help="테스트 구간 하나 길이(분, 기본 3)")
    r.add_argument("--fps", type=float, help="초당 분석 프레임 (설정값 덮어쓰기)")
    r.add_argument("--roi", default="auto", help="캠 영역: auto | full | x,y,w,h (원본 픽셀)")
    r.add_argument("--max-height", type=int, default=None, help="다운로드 최대 해상도 (기본: 제한 없음 = 최고 화질)")
    r.add_argument("--cookies-from-browser", help="성인/구독자 전용 VOD: chrome, edge, firefox …")
    r.add_argument("--reanalyze", action="store_true", help="캐시 무시하고 다시 분석")
    r.add_argument("--delete-video", action="store_true", help="끝나면 받은 영상 삭제 (reselect 불가)")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("reselect", help="설정만 바꿔 다시 고르기 (분석 캐시 사용)")
    s.add_argument("library", help="스트리머 폴더 (예: library/스트리머명)")
    s.add_argument("--vod", help="특정 VOD id만")
    s.add_argument("--config")
    s.set_defaults(func=cmd_reselect)

    c = sub.add_parser("clean", help="배경/마이크/이어폰 지우기")
    c.add_argument("library")
    c.add_argument("--backend", choices=["comfyui", "rembg"], default="comfyui")
    c.add_argument("--workflow", help="ComfyUI 워크플로 (Export API 포맷 JSON)")
    c.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    c.add_argument("--remove", default="microphone. headphones. earphones. earbuds. headset.",
                   help="PROMPT 노드에 넣을 '지울 물건' 텍스트")
    c.add_argument("--rembg-model", default="birefnet-portrait")
    c.add_argument("--only", help="일부 폴더만 (예: 표정/폭소)")
    c.add_argument("--full", action="store_true", help="캠 크롭 대신 원본 전체 프레임을 처리")
    c.add_argument("--overwrite", action="store_true")
    c.set_defaults(func=cmd_clean)

    fz = sub.add_parser("finish", help="👍 컷 완성본 만들기 (배경 누끼)")
    fz.add_argument("library")
    fz.add_argument("--all", action="store_true", help="👍 상관없이 전부")
    fz.set_defaults(func=cmd_finish)

    im = sub.add_parser("import", help="모아둔 사진 가져오기 (캠 영역만 잘라서 갤러리에)")
    im.add_argument("folder")
    im.add_argument("--name", help="넣을 스트리머 폴더 이름 (기본: 가져올 폴더 이름)")
    im.add_argument("--out", default=os.path.join(HERE, "library"))
    im.add_argument("--config")
    im.set_defaults(func=cmd_import)

    u = sub.add_parser("update", help="새 버전 받기")
    u.set_defaults(func=cmd_update)

    g = sub.add_parser("gallery", help="index.html 다시 만들기")
    g.add_argument("library")

    def _gallery(a):
        from harvester.gallery import write_gallery
        print(write_gallery(a.library))
    g.set_defaults(func=_gallery)
    return p


def main():
    parser = build_parser()
    a = parser.parse_args()
    bootstrap(skip_update=a.no_update or a.cmd == "update")
    if a.cmd is None:
        menu(parser)
    else:
        a.func(a)


if __name__ == "__main__":
    main()
