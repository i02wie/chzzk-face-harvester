"""이미 모아둔 사진(방송 스크린샷 등)을 가져와서 캠 영역만 잘라 갤러리에 넣기.

- 방송 화면 전체 스크린샷: 스트리머 얼굴을 찾아 캠 영역만 크롭
    · 같은 레이아웃(같은 해상도·비슷한 얼굴 위치) 스크린샷이 3장 이상이면 서로 비교해서 캠 테두리를 찾음
    · 아니면 얼굴 주변으로 크롭 (누끼 캠처럼)
- 이미 캠만 잘라둔 사진(얼굴이 크게 나온 사진)은 그대로
- 얼굴이 없는 사진은 건너뜀
- 표정 분석 → 태그·과장도·취향 점수까지 붙여서, 갤러리에서 👍/🤷/👎 평가 가능
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from . import scoring, taste
from .analyze import Analyzer
from .camfind import FaceFinder, find_cam
from .sources import safe_name

EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _read(path: str) -> np.ndarray | None:
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _imwrite(path: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())


def _scaled(rgb: np.ndarray, width: int = 1280) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    if w <= width:
        return rgb, 1.0
    s = width / w
    return cv2.resize(rgb, (width, int(round(h * s))), interpolation=cv2.INTER_AREA), s


def _face_crop(W: int, H: int, box, ex: float, ey: float):
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0, y1 - y0
    cw, ch = fw * ex, fh * ey
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.35 * fh
    rx = int(np.clip(cx - cw / 2, 0, max(0, W - cw)))
    ry = int(np.clip(cy - ch / 2, 0, max(0, H - ch)))
    return rx, ry, int(min(W - rx, cw)), int(min(H - ry, ch))


def _descriptor(rgb: np.ndarray, box) -> np.ndarray | None:
    """얼굴+머리 색 분포 (같은 사람인지 대충 비교용: 피부톤·머리색·셔츠 일부)."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0, y1 - y0
    X0, Y0 = int(max(0, x0 - 0.1 * fw)), int(max(0, y0 - 0.35 * fh))
    X1, Y1 = int(min(W, x1 + 0.1 * fw)), int(min(H, y1 + 0.6 * fh))
    crop = rgb[Y0:Y1, X0:X1]
    if crop.size < 300:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).flatten()
    return h / (h.sum() + 1e-9)


def _similar(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def list_images(src: str) -> list[str]:
    out = []
    for dp, dns, fns in os.walk(src):
        dns[:] = [d for d in dns if not d.startswith((".", "_"))]
        out += [os.path.join(dp, f) for f in fns if f.lower().endswith(EXTS)]
    return sorted(out)


def import_folder(src: str, lib: str, cfg: dict, models: dict) -> list[dict]:
    a = cfg["analysis"]
    ex_, ey_ = float(a["roi_expand_x"]), float(a["roi_expand_y"])
    files = list_images(src)
    if not files:
        raise SystemExit(f"사진을 찾지 못했어요: {src}")
    vod_id = "import_" + safe_name(os.path.basename(os.path.abspath(src)), 30).replace(" ", "_")
    from . import trash
    gone = trash.deleted_sources(lib)
    if gone:
        before = len(files)
        files = [f for f in files if os.path.normcase(os.path.abspath(f)) not in gone]
        if before != len(files):
            print(f"[가져오기] 👎로 지운 사진 {before - len(files)}장은 다시 가져오지 않아요")
    # 사진 번호(t)는 예전에 가져온 번호를 그대로 써야 평가가 다른 사진으로 옮겨가지 않음
    prev_t: dict[str, float] = {}
    pj = os.path.join(lib, "_cache", vod_id, "picks.json")
    if os.path.exists(pj):
        with open(pj, encoding="utf-8") as fh:
            for p in json.load(fh):
                if p.get("source"):
                    prev_t[os.path.normcase(os.path.abspath(p["source"]))] = float(p["t"])
    for d in trash.load_deleted(lib):
        if d.get("source") and d.get("vod_id") == vod_id:
            prev_t[os.path.normcase(os.path.abspath(d["source"]))] = float(d["t"])
    next_t = max(prev_t.values(), default=-1.0) + 1.0
    print(f"[가져오기] {len(files)}장 — 1) 얼굴 찾기")

    an = Analyzer(models, video_mode=False)
    finder = FaceFinder(models.get("_dir", "models"), an)
    cands = []                                  # (path, W, H, [박스...], [색 분포...])
    for f in tqdm(files, desc="얼굴 찾기", unit="장", dynamic_ncols=True):
        rgb = _read(f)
        if rgb is None:
            continue
        H, W = rgb.shape[:2]
        small, s = _scaled(rgb)
        dets = finder.detect(small)
        if not dets and s < 1.0:                # 아주 작은 캠은 원본 크기로 한 번 더
            dets, s = finder.detect(rgb), 1.0
        boxes = [tuple(v / s for v in b) for b in dets]
        cands.append((f, W, H, boxes, [_descriptor(rgb, b) for b in boxes]))

    # 스트리머 얼굴 기준 만들기: 얼굴이 하나뿐인 사진들 (게임 캐릭터·그림이 섞이지 않은 것)
    refs = [d[0] for (_, _, _, b, d) in cands if len(b) == 1 and d[0] is not None]
    ref = np.median(np.array(refs), axis=0) if len(refs) >= 3 else None
    info = []                                   # (path, W, H, 고른 박스 or None)
    for f, W, H, boxes, descs in cands:
        if not boxes:
            info.append((f, W, H, None))
            continue
        if ref is not None and len(boxes) > 1:
            # 얼굴이 여러 개면(게임 캐릭터·아바타 등) 스트리머와 가장 닮은 얼굴
            sims = [(_similar(d, ref) if d is not None else -1.0) for d in descs]
            box = boxes[int(np.argmax(sims))]
        else:
            box = max(boxes, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
        info.append((f, W, H, box))

    # 같은 레이아웃끼리 묶어서 캠 테두리 찾기
    groups: dict[tuple, list[int]] = {}
    for i, (f, W, H, box) in enumerate(info):
        if box is None or (box[2] - box[0]) > 0.22 * W:
            continue
        cx, cy = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
        groups.setdefault((W, H, round(cx * 10), round(cy * 10)), []).append(i)
    rois: dict[int, tuple] = {}
    multi = [g for g in groups.values() if len(g) >= 3]
    if multi:
        print(f"[가져오기] 2) 같은 화면 배치끼리 비교해서 캠 테두리 찾기 ({len(multi)}묶음)")
    for g in multi:
        idx = g[:: max(1, len(g) // 8)][:8]
        samples, s = [], 1.0
        for i in idx:
            rgb = _read(info[i][0])
            if rgb is not None:
                sm, s = _scaled(rgb)
                samples.append(sm)
        if len(samples) < 3 or len({x.shape for x in samples}) != 1:
            continue
        found = find_cam(samples, finder, ex_, ey_)
        if isinstance(found, tuple):
            roi = tuple(int(round(v / s)) for v in found)
            for i in g:
                rois[i] = roi

    print("[가져오기] 3) 캠 영역 자르고 표정 분석")
    cd = os.path.join(lib, "_cache", vod_id)
    tmp_dir = os.path.join(cd, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    rows, metas = [], []
    for i, (f, W, H, box) in enumerate(tqdm(info, desc="자르기·분석", unit="장", dynamic_ncols=True)):
        if box is None:
            continue
        rgb = _read(f)
        if rgb is None:
            continue
        fw = box[2] - box[0]
        if fw > 0.22 * W:                       # 이미 캠만 잘라둔 사진 → 그대로
            crop = (0, 0, W, H)
            kind = "그대로"
        else:
            r = rois.get(i)
            inside = r and r[0] <= box[0] and r[1] <= box[1] and box[2] <= r[0] + r[2] and box[3] <= r[1] + r[3]
            crop = r if inside else _face_crop(W, H, box, ex_, ey_)
            kind = "캠 테두리" if inside else "얼굴 주변"
        x, y, w, h = crop
        cam = rgb[y:y + h, x:x + w]
        aw = int(a["width"])
        small = cv2.resize(cam, (min(aw, w), int(h * min(aw, w) / w)), interpolation=cv2.INTER_AREA) if w > aw else cam
        r = an.process(small)
        key = os.path.normcase(os.path.abspath(f))
        if key not in prev_t:
            prev_t[key] = next_t
            next_t += 1.0
        r.update(t=prev_t[key], seg=0, rx=x, ry=y, rw=w, rh=h, motion=np.nan)
        rows.append(r)
        face_n = [round((box[0] - x) / w, 4), round((box[1] - y) / h, 4),
                  round((box[2] - x) / w, 4), round((box[3] - y) / h, 4)]
        tmp = os.path.join(tmp_dir, f"{len(metas):05d}.png")
        _imwrite(tmp, cam)                      # 메모리에 쌓지 않고 바로 저장
        metas.append({"src": f, "crop": [int(v) for v in crop], "face": face_n, "kind": kind, "tmp": tmp})
    an.close()
    if not rows:
        raise SystemExit("얼굴이 있는 사진을 하나도 못 찾았어요.")

    df = pd.DataFrame(rows)
    for c in ("fx0", "fy0", "fx1", "fy1", "yaw", "pitch", "roll", "hand_area"):
        if c not in df:
            df[c] = np.nan
    # 기준선 = 가져온 사진 전체의 중앙값 (모아둔 사진은 서로 다른 날이라 이동 기준선 대신)
    v = scoring.raw_variables(df)
    base = pd.DataFrame([v.median()] * len(v), index=v.index)
    var = scoring.with_baseline(v, base)
    ex = scoring.exclusive(scoring.expression_scores(var, cfg["expressions"]),
                           scoring.prefer_of(cfg["expressions"]), cfg["expression_min_score"])
    ge = scoring.exclusive(scoring.gesture_scores(df, cfg["gestures"]))
    exa, comps = scoring.exaggeration(df, var, cfg.get("exaggeration", {}), 1.0, return_parts=True)
    pct = exa.rank(pct=True).to_numpy()
    F = taste.feature_frame(var, comps, ex, ge, df)
    model = taste.train(taste.all_votes(os.path.dirname(os.path.abspath(lib))))
    like = taste.predict(model, F) if model else np.full(len(df), np.nan)

    # 예전에 가져온 결과 지우고 다시 저장
    old = os.path.join(cd, "picks.json")
    if os.path.exists(old):
        with open(old, encoding="utf-8") as fh:
            for p in json.load(fh):
                fp = os.path.join(lib, p["file"])
                if os.path.exists(fp):
                    os.remove(fp)
    os.makedirs(cd, exist_ok=True)

    saved = []
    thr_e, thr_g = cfg["expression_min_score"], cfg["gesture_min_score"]
    for k, m in enumerate(metas):
        tags = [c for c in ex.columns if ex.iat[k, ex.columns.get_loc(c)] >= thr_e]
        tags += [c for c in ge.columns if ge.iat[k, ge.columns.get_loc(c)] >= thr_g]
        if not tags:
            tags = ["모아둔것"]
        stem = os.path.splitext(os.path.basename(m["src"]))[0]
        p100 = min(99, int(pct[k] * 100))
        fname = safe_name(f"{p100:02d}_{'-'.join(tags[:3])}_{stem}", 120) + ".png"
        os.replace(m["tmp"], os.path.join(lib, fname))
        saved.append({"axis": "가져옴", "category": tags[0], "tags": tags, "score": 1.0,
                      "exag": float(exa.iat[k]), "pct": float(pct[k]),
                      "like": None if np.isnan(like[k]) else round(float(like[k]), 3),
                      "feat": {c: round(float(F.iat[k, j]), 4) for j, c in enumerate(F.columns)},
                      "t": float(df["t"].iat[k]), "time": stem, "file": fname, "full_file": None,
                      "vod_id": vod_id, "vod_title": os.path.basename(os.path.abspath(src)), "vod_url": None,
                      "roi": m["crop"], "face": m["face"], "source": m["src"], "crop_kind": m["kind"]})
    with open(old, "w", encoding="utf-8") as fh:
        json.dump(saved, fh, ensure_ascii=False, indent=1)
    remember_rules(cd, cfg)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    skipped = len(files) - len(saved)
    kinds = pd.Series([s["crop_kind"] for s in saved]).value_counts().to_dict()
    print(f"[가져오기] {len(saved)}장 저장 → {lib}"
          + (f"  (얼굴 없는 사진 {skipped}장은 건너뜀)" if skipped else ""))
    print("   자른 방식: " + " · ".join(f"{k} {v}" for k, v in kinds.items()))
    return saved


# 가져온 뒤에 새로 생긴 표정 분류 (rules.json 이 없는 예전 가져오기용)
ADDED_LATER = {"겁먹음", "정면오므림"}


def _known_path(pj: str) -> str:
    return os.path.join(os.path.dirname(pj), "rules.json")


def remember_rules(cache_dir: str, cfg: dict) -> None:
    """가져올 때 있던 표정 분류 목록을 저장 → 나중에 새로 생긴 분류만 덧붙일 수 있게."""
    with open(os.path.join(cache_dir, "rules.json"), "w", encoding="utf-8") as f:
        json.dump(sorted(cfg["expressions"]), f, ensure_ascii=False)


def retag(lib: str, cfg: dict, verbose: bool = True) -> int:
    """이미 가져온 사진에 '가져온 뒤 새로 생긴' 표정 분류를 덧붙이기 (저장해둔 수치로 계산, 재분석 없음).
    기존 태그는 지우지 않고, 저장된 수치가 다 있는 표정만 계산해요. 파일 이름은 그대로."""
    import glob
    import pandas as pd
    from . import scoring
    thr = cfg["expression_min_score"]
    changed = 0
    for pj in glob.glob(os.path.join(lib, "_cache", "import_*", "picks.json")):
        with open(pj, encoding="utf-8") as f:
            picks = json.load(f)
        rows = [{k[2:]: v for k, v in (p.get("feat") or {}).items() if k.startswith("v_")} for p in picks]
        if not rows:
            continue
        var = pd.DataFrame(rows)
        try:
            with open(_known_path(pj), encoding="utf-8") as f:
                known = set(json.load(f))
        except (OSError, ValueError):
            known = set(cfg["expressions"]) - ADDED_LATER
        spec = {n: t for n, t in cfg["expressions"].items() if n not in known
                and all(k.startswith("_") or k in var.columns for k in t)}
        if not spec:
            continue
        if not spec:
            continue
        ex = scoring.expression_scores(var, spec)
        n0 = changed
        for i, p in enumerate(picks):
            tags = list(p.get("tags") or [])
            new = [c for c in ex.columns if ex.iat[i, ex.columns.get_loc(c)] >= thr and c not in tags]
            if new:
                tags = [t for t in tags if t != "모아둔것"] + new
                p["tags"], p["category"] = tags, tags[0]
                changed += 1
        if changed > n0:
            with open(pj + ".tmp", "w", encoding="utf-8") as f:
                json.dump(picks, f, ensure_ascii=False)
            os.replace(pj + ".tmp", pj)
        with open(_known_path(pj), "w", encoding="utf-8") as f:     # 이번에 본 분류는 다음부터 건너뜀
            json.dump(sorted(known | set(spec)), f, ensure_ascii=False)
    if verbose and changed:
        print(f"[가져온 사진] {changed}장에 새 표정 분류를 붙였어요")
    return changed
