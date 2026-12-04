"""분석 → 선택 → 베스트 프레임 재선정 → 폴더 저장 → 갤러리."""
from __future__ import annotations

import json
import time
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from . import scoring, video
from .analyze import Analyzer
from .camfind import FaceFinder, find_cam
from .gallery import write_gallery
from .sources import safe_name


# ── 이미지 저장 (Windows 한글 경로 대응) ─────────────────────

def imwrite(path: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}h{t % 3600 // 60:02d}m{t % 60:02d}s"


# ── 1) 분석 ──────────────────────────────────────────────────

def parse_roi(s: str | None):
    if not s or s == "auto":
        return "auto"
    if s in ("full", "none"):
        return None
    x, y, w, h = (int(v) for v in s.split(","))
    return x, y, w, h


class _QuietBar:
    """여러 프로세스로 나눠 분석할 때: 막대는 본 창 하나만, 여기선 진행 수만 보냄."""
    def __init__(self, cb):
        self.cb = cb

    def update(self, n=1):
        self.cb(n)

    def set_postfix_str(self, *_a, **_k):
        pass

    def close(self):
        pass


def analyze_video(segments: list[dict], cfg: dict, models: dict, roi_opt="auto",
                  progress=None, seg_ids: list[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """segments: [{file, offset, start, end}] — 시간 t는 방송(VOD) 기준으로 기록.
    progress: 주면 자체 진행 막대 대신 progress(n) 호출 (병렬 분석용). seg_ids: 행에 적을 원래 구간 번호."""
    a = cfg["analysis"]
    fps = float(a["fps"])
    chunk = float(a["roi_chunk_min"]) * 60
    infos = {g["file"]: video.probe(g["file"]) for g in segments}

    img_an = Analyzer(models, video_mode=False)
    vid_an = Analyzer(models, video_mode=True)
    finder = FaceFinder(models.get("_dir", "models"), img_an)
    rows: list[dict] = []
    rois: list[dict] = []
    preview: list = []
    last_roi, last_print = None, None
    redetect_armed = True
    miss_limit = max(3, int(round(3 * fps)))           # 3초 동안 얼굴이 안 보이면
    total = int(sum(g["end"] - g["start"] for g in segments) * fps)
    if progress is None:
        print(f"[분석] 프레임 {total:,}장 (초당 {fps:g}장) — 막대 오른쪽에 남은 시간이 나와요")
        bar = tqdm(total=total, unit="장", desc="분석", dynamic_ncols=True,
                   bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt}장 [경과 {elapsed}, 남은 {remaining}] {postfix}")
    else:
        bar = _QuietBar(progress)
    try:
        for si, g in enumerate(segments):
            path, off, info = g["file"], float(g["offset"]), infos[g["file"]]
            seg_rows_from = len(rows)
            c0, seg_end = float(g["start"]), min(float(g["end"]), info.duration)
            while c0 < seg_end:
                c1 = min(seg_end, c0 + chunk)
                if roi_opt == "auto":
                    bar.set_postfix_str(f"캠 위치 찾는 중 ({sources_hms(off + c0)})")
                    scale = 1280 / info.width if info.width > 1280 else 1.0
                    samples = []
                    # 지금 시점의 레이아웃이 중요하니 앞으로 1분 안에서만 샘플 (나중 전환은 '얼굴 사라짐'으로 잡음)
                    win_end = min(c1, c0 + float(a.get("roi_window_sec", 60)))
                    for ts in np.linspace(c0, win_end, int(a["roi_samples"]) + 2)[1:-1]:
                        fr = video.grab_frame(path, float(ts), 1280 if scale < 1 else None)
                        if fr is not None:
                            samples.append(fr)
                    dbg: dict = {}
                    found = find_cam(samples, finder, float(a["roi_expand_x"]), float(a["roi_expand_y"]), dbg)
                    if found == "notfound":
                        roi = last_roi
                    else:
                        roi = None if found is None else tuple(int(round(v / scale)) // 2 * 2 for v in found)
                        last_roi = roi
                        kind = "캠 풀화면" if roi is None else dbg.get("kind", "")
                        if (roi, kind) != last_print:
                            tqdm.write(f"[캠] {sources_hms(off + c0)}~ {kind} {roi or ''}  (검출기: {finder.name})")
                            last_print = (roi, kind)
                            if samples:
                                preview.append((off + c0, samples[len(samples) // 2], found if found else None))
                else:
                    roi = roi_opt
                rois.append({"start": off + c0, "end": off + c1, "roi": roi})
                rx, ry, rw, rh = roi if roi else (0, 0, info.width, info.height)
                bar.set_postfix_str(f"{sources_hms(off + c0)}~{sources_hms(off + c1)} 표정 분석")
                prev = None
                next_c0, miss = c1, 0
                for t, frame in video.iter_frames(path, fps, c0, c1, roi, int(a["width"]), info):
                    r = vid_an.process(frame, int((off + t) * 1000))
                    # 화면 레이아웃이 바뀌어 캠 자리에서 얼굴이 사라지면 → 바로 캠 위치 다시 찾기
                    if r.get("face"):
                        miss, redetect_armed = 0, True
                    else:
                        miss += 1
                        if (roi_opt == "auto" and redetect_armed and miss >= miss_limit
                                and c1 - t > 5 and t - c0 > 2):
                            redetect_armed = False          # 자리 비움이면 얼굴이 다시 보일 때까지 반복 안 함
                            next_c0 = t
                            tqdm.write(f"[캠] {sources_hms(off + t)} 얼굴이 사라져서 캠 위치를 다시 찾아요")
                            break
                    # 움직임 크기: 직전 샘플 대비 캠 영역 변화 (큰 액션일수록 큼)
                    small = cv2.cvtColor(cv2.resize(frame, (64, max(8, 64 * frame.shape[0] // frame.shape[1])),
                                                    interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
                    r["motion"] = float(np.abs(small - prev).mean() / 255) if prev is not None else np.nan
                    prev = small
                    r.update(t=round(off + t, 3), seg=seg_ids[si] if seg_ids else si, rx=rx, ry=ry, rw=rw, rh=rh)
                    rows.append(r)
                    bar.update(1)
                c0 = next_c0
            # 오디오 (이 구간만)
            if len(rows) > seg_rows_from:
                bar.set_postfix_str("소리 크기 분석 중")
                at, adb = video.audio_loudness(path, start=float(g["start"]), end=seg_end)
                ts_local = np.array([r["t"] - off for r in rows[seg_rows_from:]])
                vals = np.interp(ts_local, at, adb) if len(at) else np.full(len(ts_local), np.nan)
                for r, v in zip(rows[seg_rows_from:], vals):
                    r["audio_db"] = float(v)
    finally:
        bar.close()
        img_an.close()
        vid_an.close()

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("프레임을 하나도 읽지 못했어요. 영상 파일을 확인해주세요.")
    for c in ("fx0", "fy0", "fx1", "fy1", "yaw", "pitch", "roll", "audio_db", "motion", "hand_area"):
        if c not in df:
            df[c] = np.nan

    meta = {"fps": fps, "rois": rois, "_preview": preview, "face_rate": float(df["face"].mean()),
            "segments": [{**g, "width": infos[g["file"]].width, "height": infos[g["file"]].height,
                          "fps_src": infos[g["file"]].fps, "duration": infos[g["file"]].duration}
                         for g in segments]}
    return df, meta


# ── 1-b) 여러 프로세스로 나눠 분석 (CPU 코어를 여러 개 써서 빠르게) ─────────

def analysis_workers(cfg: dict) -> int:
    w = cfg["analysis"].get("workers", "auto")
    if str(w).lower() == "auto":
        n = os.cpu_count() or 2
        return 3 if n >= 16 else 2 if n >= 6 else 1          # 컴퓨터를 너무 몰아붙이지 않게 넉넉히
    return max(1, int(w))


def _split(segments: list[dict], n: int, min_part: float = 600.0) -> list[list[tuple[int, dict]]]:
    """전체 길이를 n등분 (각 조각 최소 10분). 반환: 일꾼별 [(원래 구간 번호, 잘린 구간), …]."""
    total = sum(float(g["end"]) - float(g["start"]) for g in segments)
    n = max(1, min(n, int(total // min_part)))
    size = total / n
    parts: list[list[tuple[int, dict]]] = [[] for _ in range(n)]
    pos = 0.0
    for si, g in enumerate(segments):
        s0, e0 = float(g["start"]), float(g["end"])
        while s0 < e0 - 1e-6:
            k = min(n - 1, int(pos // size))
            cut = min(e0, s0 + ((k + 1) * size - pos)) if k < n - 1 else e0
            parts[k].append((si, {**g, "start": s0, "end": cut}))
            pos += cut - s0
            s0 = cut
    return [p for p in parts if p]


def _analyze_part(args):
    part, cfg, models, roi_opt, q = args
    from . import system
    system.lower_priority()                         # 분석은 낮은 우선순위 → 화면·다른 작업이 먼저
    video.require_ffmpeg()                          # 새 프로세스라 ffmpeg 설정을 다시 잡음
    df, meta = analyze_video([g for _, g in part], cfg, models, roi_opt,
                             progress=lambda n: q.put(n), seg_ids=[si for si, _ in part])
    return df, meta


def analyze_any(segments: list[dict], cfg: dict, models: dict, roi_opt="auto") -> tuple[pd.DataFrame, dict]:
    """영상이 길면 여러 프로세스로 나눠 동시에 분석, 짧으면 그대로."""
    n = analysis_workers(cfg)
    parts = _split(segments, n) if n > 1 else []
    if len(parts) <= 1:
        return analyze_video(segments, cfg, models, roi_opt)
    import multiprocessing as mp
    import queue as _queue
    from concurrent.futures import ProcessPoolExecutor
    fps = float(cfg["analysis"]["fps"])
    total = int(sum(float(g["end"]) - float(g["start"]) for g in segments) * fps)
    print(f"[분석] 프레임 {total:,}장 (초당 {fps:g}장) — {len(parts)}개로 나눠 동시에 분석해요")
    ctx = mp.get_context("spawn")
    with ctx.Manager() as mgr:
        q = mgr.Queue()
        bar = tqdm(total=total, unit="장", desc="분석", dynamic_ncols=True,
                   bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt}장 [경과 {elapsed}, 남은 {remaining}] {postfix}")
        bar.set_postfix_str(f"{len(parts)}개 동시 진행")
        try:
            with ProcessPoolExecutor(max_workers=len(parts), mp_context=ctx) as ex:
                futs = [ex.submit(_analyze_part, (p, cfg, models, roi_opt, q)) for p in parts]
                while not all(f.done() for f in futs):
                    try:
                        bar.update(q.get(timeout=0.5))
                    except _queue.Empty:
                        pass
                results = [f.result() for f in futs]
            while True:
                try:
                    bar.update(q.get_nowait())
                except _queue.Empty:
                    break
        finally:
            bar.close()
    dfs = [r[0] for r in results]
    df = pd.concat(dfs, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
    rois = sorted([x for r in results for x in r[1]["rois"]], key=lambda x: x["start"])
    preview = sorted([x for r in results for x in r[1]["_preview"]], key=lambda x: x[0])
    infos = {g["file"]: video.probe(g["file"]) for g in segments}
    meta = {"fps": fps, "rois": rois, "_preview": preview, "face_rate": float(df["face"].mean()),
            "segments": [{**g, "width": infos[g["file"]].width, "height": infos[g["file"]].height,
                          "fps_src": infos[g["file"]].fps, "duration": infos[g["file"]].duration}
                         for g in segments]}
    return df, meta


# ── 2) 베스트 프레임 재선정 ──────────────────────────────────

def sources_hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def save_cam_preview(preview: list, out_path: str) -> None:
    """캠 인식 결과 확인용 이미지 (초록 박스 = 표정 분석에 쓰는 영역)."""
    tiles = []
    for t, fr, box in preview[:6]:
        im = fr.copy()
        if box:
            x, y, w, h = box
            cv2.rectangle(im, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 3)
        else:
            cv2.rectangle(im, (2, 2), (im.shape[1] - 3, im.shape[0] - 3), (0, 255, 0), 3)
        cv2.putText(im, sources_hms(t), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        tiles.append(cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1]))))
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
        if len(tiles) == 1:
            imwrite(out_path, tiles[0])
            return
        rows = [np.hstack(tiles[i:i + 2] + ([np.zeros_like(tiles[0])] if len(tiles[i:i + 2]) == 1 else []))
                for i in range(0, len(tiles), 2)]
        imwrite(out_path, np.vstack(rows))


def _roi_of(row) -> tuple[int, int, int, int]:
    return int(row["rx"]), int(row["ry"]), int(row["rw"]), int(row["rh"])


def _face_px(feat: dict, roi) -> tuple[int, int, int, int] | None:
    if not feat.get("face"):
        return None
    rx, ry, rw, rh = roi
    return (int(rx + feat["fx0"] * rw), int(ry + feat["fy0"] * rh),
            int(rx + feat["fx1"] * rw), int(ry + feat["fy1"] * rh))


def _sharpness(rgb: np.ndarray, box) -> float:
    x0, y0, x1, y1 = box
    crop = rgb[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (160, max(8, int(160 * g.shape[0] / max(1, g.shape[1])))))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _scaled_roi(row, seg: dict) -> tuple[int, int, int, int]:
    """분석용(낮은 화질) 영상에서 찾은 캠 영역을 저장용 원본 화질 좌표로."""
    rx, ry, rw, rh = _roi_of(row)
    k = float(seg.get("scale") or 1.0)
    if k == 1.0:
        return rx, ry, rw, rh
    W, H = int(seg["width"]), int(seg["height"])
    x0, y0 = max(0, int(rx * k)), max(0, int(ry * k))
    x1, y1 = min(W, int(round((rx + rw) * k))), min(H, int(round((ry + rh) * k)))
    return x0, y0, max(2, x1 - x0), max(2, y1 - y0)


def grab_for(seg: dict, pick: dict, cfg: dict) -> list:
    """장면 앞뒤 burst 프레임 (원본 주소면 그 부분만 받아옴, 끊기면 다시)."""
    sel = cfg["selection"]
    w = float(sel["refine_window"])
    info = video.VideoInfo(seg["width"], seg["height"], seg["fps_src"], seg["duration"])
    off = float(seg["offset"])
    for attempt in range(3 if seg.get("headers") is not None or str(seg["file"]).startswith("http") else 1):
        fr = video.grab_burst(seg["file"], pick["t"] - off - w, 2 * w, float(sel["refine_fps"]), info,
                              seg.get("headers"))
        if fr:
            return [(off + t, f) for t, f in fr]
        time.sleep(1.5 * (attempt + 1))
    return []


def refine(seg: dict, pick: dict, row, base_row: pd.Series,
           cfg: dict, an: Analyzer, burst: list | None = None) -> tuple[float, np.ndarray, dict, tuple] | None:
    sel = cfg["selection"]
    roi = _scaled_roi(row, seg)
    rx, ry, rw, rh = roi
    if burst is None:
        burst = grab_for(seg, pick, cfg)
    if not burst:
        return None
    aw = int(cfg["analysis"]["width"])
    feats, sharp = [], []
    for t, fr in burst:
        crop = fr[ry:ry + rh, rx:rx + rw]
        small = cv2.resize(crop, (min(aw, rw), int(rh * min(aw, rw) / rw)), interpolation=cv2.INTER_AREA)
        f = an.process(small)
        feats.append(f)
        box = _face_px(f, roi)
        sharp.append(_sharpness(fr, box) if box else 0.0)
    fdf = pd.DataFrame(feats)
    for c in ("yaw", "pitch", "roll"):
        if c not in fdf:
            fdf[c] = np.nan
    v = scoring.raw_variables(fdf)
    base = pd.DataFrame([base_row.reindex(v.columns)] * len(v), index=v.index)
    var = scoring.with_baseline(v, base)

    cat = pick["category"]
    if pick["axis"] == "표정":
        sc = scoring.expression_scores(var, {cat: cfg["expressions"][cat]})[cat].to_numpy()
    elif pick["axis"] == "손동작":
        sc = scoring.gesture_scores(fdf, {cat: cfg["gestures"][cat]})[cat].to_numpy()
    else:
        sc = fdf["face"].fillna(0).to_numpy().astype(float) * pick["score"]
    # 이 ±0.5초 안에서 표정이 '가장 크게 터진' 프레임 (얼굴 변화 상위 5개 합 + 입 + 고개)
    dcols = [f"d_{c[3:]}" for c in fdf.columns if c.startswith("bs_") and f"d_{c[3:]}" in var]
    dz = var[dcols].clip(lower=0).fillna(0).to_numpy() if dcols else np.zeros((len(var), 1))
    inten = np.sort(dz, axis=1)[:, -5:].sum(axis=1)
    inten = inten + var["jawOpen"].fillna(0).to_numpy() if "jawOpen" in var else inten
    inten = inten + (var["head_move"].fillna(0).to_numpy() / 30.0)
    if "hand_area" in fdf:
        inten = inten + fdf["hand_area"].fillna(0).to_numpy() * 4
    in_n = inten / inten.max() if inten.max() > 0 else inten
    sh = np.array(sharp)
    sh_n = sh / sh.max() if sh.max() > 0 else sh
    # 눈 감는 게 목적인 컷이 아니면, 반쯤 감긴 프레임은 피함 (썸네일에서 졸려 보임)
    eye_tags = {"눈감음", "윙크", "눈질끈"}
    blink_pen = np.zeros(len(var))
    if not (set(pick.get("tags", [pick["category"]])) & eye_tags) and "blink" in var:
        blink_pen = ((var["blink"].fillna(0).to_numpy() - 0.35) / 0.35).clip(0, 1)
    if pick["axis"] == "은근":
        # 은근한 표정: 그 표정이 가장 분명한 프레임, 단 크게 움직인 프레임보다 선명하고 눈 뜬 프레임
        sc = scoring.expression_scores(var, {cat: cfg["expressions"][cat]})[cat].to_numpy()
        dt = np.array([abs(t - pick["t"]) for t, _ in burst])
        total = sc + 0.5 * sh_n - 1.2 * blink_pen - 0.3 * dt
        k = int(np.argmax(total))
        return burst[k][0], burst[k][1], feats[k], roi
    if pick["axis"] == "일상":
        # 평범한 컷: 크게 터진 프레임이 아니라 선명하고 눈 뜬, 원래 시각에 가까운 프레임
        dt = np.array([abs(t - pick["t"]) for t, _ in burst])
        total = sc + 0.6 * sh_n - 1.2 * blink_pen - 0.3 * dt
        k = int(np.argmax(total))
        return burst[k][0], burst[k][1], feats[k], roi
    good = sc >= 0.5 * pick["score"]
    if not good.any():
        k = int(np.argmin([abs(t - pick["t"]) + 2 * bp for (t, _), bp in zip(burst, blink_pen)]))
    else:
        total = np.where(good, 0.5 * sc + 0.6 * in_n + 0.25 * sh_n - 0.8 * blink_pen, -9)
        k = int(np.argmax(total))
    return burst[k][0], burst[k][1], feats[k], roi


# ── 3) 내보내기 ──────────────────────────────────────────────

def _merge_moments(picks: list[dict], gap: float = 2.0) -> list[dict]:
    """같은 순간(±gap초)에 여러 분류가 잡히면 한 장으로 합치고 태그만 모음."""
    order = {"표정": 0, "손동작": 1, "큰리액션": 2}
    out: list[dict] = []
    for p in sorted(picks, key=lambda p: -p["exag"]):
        hit = next((m for m in out if abs(m["t"] - p["t"]) < gap), None)
        if hit:
            for tg in [p["category"]] + p.get("tags", []):
                if tg not in hit["tags"]:
                    hit["tags"].append(tg)
            continue
        out.append({**p, "tags": [p["category"]] + [x for x in p.get("tags", []) if x != p["category"]]})
    for m in out:
        m["tags"].sort(key=lambda tg: 9 if tg == "큰리액션" else 0)
        if len(m["tags"]) > 1 and "큰리액션" in m["tags"]:
            m["tags"].remove("큰리액션")
        m["_order"] = order.get(m["axis"], 9)
    return out


def _cam_crop(frame: np.ndarray, roi, box, cfg) -> tuple[np.ndarray, list[int]]:
    """캠 영역만 잘라냄. 캠을 못 찾아 화면 전체가 잡혀 있으면 얼굴 기준으로 잘라냄."""
    H, W = frame.shape[:2]
    rx, ry, rw, rh = roi
    if box and rw * rh > 0.6 * W * H:
        x0, y0, x1, y1 = box
        fw, fh = x1 - x0, y1 - y0
        if fw < 0.22 * W:
            a = cfg["analysis"]
            cw, ch = fw * float(a["roi_expand_x"]), fh * float(a["roi_expand_y"])
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.35 * fh
            rx = int(np.clip(cx - cw / 2, 0, max(0, W - cw)))
            ry = int(np.clip(cy - ch / 2, 0, max(0, H - ch)))
            rw, rh = int(min(W - rx, cw)), int(min(H - ry, ch))
    return frame[ry:ry + rh, rx:rx + rw], [rx, ry, rw, rh]


def export(df: pd.DataFrame, meta: dict, vmeta: dict, cfg: dict, models: dict,
           lib_dir: str, keep_t: list[float] | None = None) -> list[dict]:
    """keep_t: 이미 👍/🤷 받아서 그대로 두는 컷의 시각 — 그 근처는 다시 뽑지 않음."""
    from . import taste
    out_root = os.path.dirname(os.path.abspath(lib_dir))
    model = taste.train(taste.all_votes(out_root))
    fb = taste.load_feedback(lib_dir)
    disliked = [v["t"] for v in fb if v["vote"] < 0 and v["vod_id"] == vmeta["id"]] + list(keep_t or [])
    if model:
        likes, dislikes = taste.top_traits(model)
        print(f"[취향] 👍 {model['n_pos']} · 🤷 {model.get('n_mid', 0)} · 👎 {model['n_neg']} 학습 반영"
              + (f" — 좋아함: {', '.join(likes)}" if likes else "")
              + (f" / 싫어함: {', '.join(dislikes)}" if dislikes else ""))
    else:
        n = len(taste.all_votes(out_root))
        if n:
            print(f"[취향] 평가 {n}개 — 👍·👎 각각 {taste.MIN_EACH}개 이상이면 학습을 시작해요")
    picks, base = scoring.select(df, cfg, meta["fps"], model,
                                 exclude=(lambda x: any(abs(x - d) < 2.0 for d in disliked)) if disliked else None)
    moments = _merge_moments(picks)
    print(f"[선택] 장면 {len(moments)}개 → 장면마다 가장 크게 터진 프레임 다시 고르는 중…")

    an = Analyzer(models, video_mode=False)
    finder = FaceFinder(models.get("_dir", "models"), an)
    hashes: list[tuple[int, set]] = []
    saved = []
    vid = vmeta["id"]
    save_full = bool(cfg["selection"].get("save_full_frame", False))
    # 분석은 낮은 화질로 했으면 → 저장할 장면은 원본(최고 화질) 영상 주소에서 바로 가져옴
    segs = meta["segments"]
    if vmeta.get("hq"):
        from . import sources
        print(f"[원본] {vmeta['hq'].get('height')}p 원본 영상 주소 가져오는 중… (고른 장면만 받아요)")
        try:
            src = sources.hq_source(vmeta["hq"])
        except Exception as e:
            raise SystemExit(f"{e}\n인터넷 연결을 확인하고 메뉴 3) 다시 고르기 를 누르면 분석 없이 이어서 저장해요.")
        ui = video.url_info(src["file"], src["headers"])
        want = int(vmeta["hq"].get("height") or 0)
        if not ui["ok"] or (want and ui["height"] < want):
            # 이 컴퓨터의 ffmpeg가 스트림을 바로 못 읽으면 → 예전 방식(원본 전체 받기)으로 안전하게
            why = "주소를 열 수 없음" if not ui["ok"] else f"{ui['height']}p 밖에 안 보임"
            print(f"[원본] 원본 영상에서 장면만 바로 가져올 수 없어요 ({why}) → 원본 화질 영상을 통째로 받아서 저장할게요")
            full, _m = sources.fetch(vmeta["hq"]["url"], os.path.dirname(os.path.abspath(lib_dir)),
                                     vmeta["hq"].get("cookies"), None, None, analysis_height=None)
            f0 = full[0]
            inf = video.probe(f0["file"])
            src = {"file": f0["file"], "headers": None, "width": inf.width, "height": inf.height,
                   "fps_src": inf.fps, "duration": inf.duration}
        segs = []
        for g in meta["segments"]:
            k = src["width"] / float(g["width"]) if src["width"] and g.get("width") else 1.0
            segs.append({**g, "file": src["file"], "headers": src["headers"], "width": src["width"],
                         "height": src["height"], "fps_src": src["fps_src"],
                         "duration": src["duration"] or g.get("duration"), "scale": k})
        print(f"[원본] {src['width']}x{src['height']} 원본에서 저장해요 (분석용 화질의 {k:.2f}배)")

    order = sorted(moments, key=lambda x: x["t"])
    def seg_of(p):
        row = df.iloc[p["idx"]]
        return segs[int(row.get("seg", 0)) if "seg" in row else 0]
    # 원본 주소에서 받을 땐 몇 장면씩 미리 받아두기 (기다리는 시간 줄이기)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=4) if (vmeta.get("hq") and str(segs[0]["file"]).startswith("http")) else None
    ahead = 6
    futs: dict[int, object] = {}
    def prefetch(i):
        if pool is not None and i < len(order) and i not in futs:
            futs[i] = pool.submit(grab_for, seg_of(order[i]), order[i], cfg)
    missed = 0
    try:
        for i, p in enumerate(tqdm(order, desc="저장", unit="장", dynamic_ncols=True,
                      bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt}장 [경과 {elapsed}, 남은 {remaining}] {postfix}")):
            for j in range(i, i + ahead):
                prefetch(j)
            row = df.iloc[p["idx"]]
            seg = seg_of(p)
            burst = futs.pop(i).result() if i in futs else None
            if pool is not None and not burst:
                missed += 1
                continue
            res = refine(seg, p, row, base.iloc[p["idx"]], cfg, an, burst)
            if res is None:
                continue
            t, frame, feat, roi = res
            box = _face_px(feat, roi)
            rx_, ry_, rw_, rh_ = roi
            bad = box is None or (box[3] - ry_) > 0.97 * rh_ or (box[1] - ry_) < -0.02 * rh_
            if bad:
                # 캠 자리에서 얼굴이 안 보이거나 잘림 (레이아웃 전환 등) → 전체 화면에서 얼굴 찾아 그 주변으로
                dets = finder.detect(frame)
                if not dets:
                    continue
                box = tuple(int(v) for v in max(dets, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
                roi = (0, 0, frame.shape[1], frame.shape[0])
            if box:
                x0, y0, x1, y1 = box
                fc = cv2.cvtColor(frame[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_RGB2GRAY)
                if fc.size:
                    h = dhash(fc)
                    tg = set(p["tags"])
                    if any(hamming(h, o) <= cfg["selection"]["dedup_hamming"] and (tg & ot) for o, ot in hashes):
                        continue
                    hashes.append((h, tg))
            cam, crop = _cam_crop(frame, roi, box, cfg)
            face_n = None
            if box:
                cx0, cy0, cw, ch = crop
                face_n = [round((box[0] - cx0) / cw, 4), round((box[1] - cy0) / ch, 4),
                          round((box[2] - cx0) / cw, 4), round((box[3] - cy0) / ch, 4)]

            # 이름: 과장도_태그_시각_VOD.png  → 이름순 정렬 = 큰 리액션 순
            pct = min(99, int(p["pct"] * 100))
            fname = f"{pct:02d}_{'-'.join(p['tags'][:3])}_{fmt_time(t)}_{vid}.png"
            imwrite(os.path.join(lib_dir, fname), cam)
            rel_full = None
            if save_full:
                rel_full = f"_원본프레임/{fname}"
                imwrite(os.path.join(lib_dir, rel_full), frame)
            saved.append({**{k: p[k] for k in ("axis", "category", "score", "tags", "exag", "pct", "like", "feat")},
                          "t": round(t, 2), "time": fmt_time(t), "file": fname, "full_file": rel_full,
                          "vod_id": vid, "vod_title": vmeta.get("title"), "vod_url": vmeta.get("url"),
                          "roi": crop, "face": face_n, "calm": bool(p.get("calm"))})
    finally:
        an.close()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    if missed:
        print(f"  ⚠ {missed}장면은 원본 영상에서 받아오지 못해서 건너뛰었어요 (메뉴 3) 다시 고르기 로 다시 시도할 수 있어요)")
    return saved


# ── 전체 실행 ────────────────────────────────────────────────

def library_dir(out_root: str, vmeta: dict, channel_override: str | None) -> str:
    ch = channel_override or vmeta.get("channel") or "local"
    return os.path.join(out_root, safe_name(ch, 40))


def cache_dir(lib: str, vid: str) -> str:
    return os.path.join(lib, "_cache", vid)


def rated_previous(lib: str, vid: str) -> list[dict]:
    """다시 고르기 전에: 이미 👍/🤷 받은 컷은 그대로 남김 (새 기준에 안 맞아도 사라지지 않게)."""
    from . import taste
    pj = os.path.join(cache_dir(lib, vid), "picks.json")
    if not os.path.exists(pj):
        return []
    with open(pj, encoding="utf-8") as f:
        old = json.load(f)
    fb = taste.load_feedback(lib)
    return [p for p in old if taste.vote_of(fb, p["vod_id"], p["t"]) > 0
            and os.path.exists(os.path.join(lib, p["file"]))]


def remove_previous(lib: str, vid: str, keep: set | None = None) -> None:
    pj = os.path.join(cache_dir(lib, vid), "picks.json")
    if not os.path.exists(pj):
        return
    with open(pj, encoding="utf-8") as f:
        for p in json.load(f):
            if keep and p.get("file") in keep:
                continue
            for k in ("file", "full_file"):
                if p.get(k):
                    fp = os.path.join(lib, p[k])
                    if os.path.exists(fp):
                        os.remove(fp)
    # 예전 버전의 분류 폴더(표정/손동작/썸넬각 등)가 비었으면 정리
    for dp, dns, fns in sorted(os.walk(lib, topdown=False), key=lambda x: -len(x[0])):
        if dp != lib and not os.path.basename(dp).startswith("_cache") and "_cache" not in dp.split(os.sep):
            try:
                if not os.listdir(dp):
                    os.rmdir(dp)
            except OSError:
                pass


LAST_RUN: dict = {}


def run_one(segments: list[dict], vmeta: dict, cfg: dict, models: dict, out_root: str,
            channel: str | None, roi_opt, reanalyze: bool) -> str:
    import time
    LAST_RUN.clear()
    t_start = time.time()
    lib = library_dir(out_root, vmeta, channel)
    cd = cache_dir(lib, vmeta["id"])
    os.makedirs(cd, exist_ok=True)
    feat_p, meta_p = os.path.join(cd, "features.csv.gz"), os.path.join(cd, "meta.json")

    if os.path.exists(feat_p) and os.path.exists(meta_p) and not reanalyze:
        print("[캐시] 이전 분석 결과를 재사용해요 (--reanalyze 로 무시)")
        df = pd.read_csv(feat_p)
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)["analysis"]
    else:
        df, meta = analyze_any(segments, cfg, models, roi_opt)
        LAST_RUN["analyze_sec"] = time.time() - t_start
        LAST_RUN["video_sec"] = sum(float(g["end"]) - float(g["start"]) for g in meta["segments"])
        save_cam_preview(meta.pop("_preview", []), os.path.join(cd, "캠인식_확인.png"))
        df.to_csv(feat_p, index=False, float_format="%.4f")
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"video": vmeta, "analysis": meta}, f, ensure_ascii=False, indent=2)
        print(f"[분석] 얼굴 검출률 {meta['face_rate'] * 100:.0f}%")
        if meta["face_rate"] < 0.2:
            print("  ⚠ 얼굴이 거의 안 잡혔어요. 캠이 작거나 가려졌다면 --roi x,y,w,h 로 캠 영역을 직접 지정해보세요.")

    missing = [g["file"] for g in meta["segments"] if not os.path.exists(g["file"])]
    if missing and not vmeta.get("hq"):
        if str(vmeta.get("url", "")).startswith("http"):
            # 받은 영상을 지웠어도: 치지직 원본 스트림에서 고른 장면만 가져오면 됨
            vmeta = {**vmeta, "hq": {"url": vmeta["url"], "height": max(int(g.get("height") or 0) for g in meta["segments"]),
                                     "cookies": None}}
            print("[원본] 받은 영상 파일은 지워져 있어서, 치지직 원본에서 고른 장면만 바로 가져올게요")
        else:
            raise SystemExit(f"원본 영상이 없어서 저장할 수 없어요: {missing[0]}")
    kept = rated_previous(lib, vmeta["id"])
    if kept:
        print(f"[유지] 이미 👍/🤷 평가한 {len(kept)}장은 그대로 두고 나머지만 다시 골라요")
    remove_previous(lib, vmeta["id"], keep={p["file"] for p in kept})
    t_ex = time.time()
    saved = kept + export(df, meta, vmeta, cfg, models, lib, keep_t=[p["t"] for p in kept])
    LAST_RUN["export_sec"] = time.time() - t_ex
    with open(os.path.join(cd, "picks.json"), "w", encoding="utf-8") as f:
        json.dump(saved, f, ensure_ascii=False, indent=2)
    write_gallery(lib)
    counts = pd.Series([tg for s in saved for tg in s["tags"]]).value_counts() if saved else pd.Series(dtype=int)
    print(f"[완료] {len(saved)}장 저장 → {lib}")
    print("   " + " · ".join(f"{k} {v}" for k, v in counts.items()))
    return lib
