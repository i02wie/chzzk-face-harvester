"""'평소 얼굴' 기준선 → 변화량 → 표정/손동작 점수 → 장면 선택."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bs(df: pd.DataFrame, name: str) -> pd.Series:
    col = f"bs_{name}"
    return df[col] if col in df else pd.Series(np.nan, index=df.index)


def _mean(df, *names):
    return pd.concat([_bs(df, n) for n in names], axis=1).mean(axis=1)


def raw_variables(df: pd.DataFrame) -> pd.DataFrame:
    """blendshape를 사람이 읽기 쉬운 변수로 묶음."""
    v = pd.DataFrame(index=df.index)
    face = df["face"].astype(bool) if "face" in df else pd.Series(False, index=df.index)

    # 원시 blendshape 전부 (설정에서 이름 그대로 쓸 수 있게)
    for c in df.columns:
        if c.startswith("bs_"):
            v[c[3:]] = df[c]

    v["smile"] = _mean(df, "mouthSmileLeft", "mouthSmileRight")
    v["smile_asym"] = (_bs(df, "mouthSmileLeft") - _bs(df, "mouthSmileRight")).abs()
    v["blink"] = _mean(df, "eyeBlinkLeft", "eyeBlinkRight")
    v["blink_max"] = pd.concat([_bs(df, "eyeBlinkLeft"), _bs(df, "eyeBlinkRight")], axis=1).max(axis=1)
    v["blink_asym"] = (_bs(df, "eyeBlinkLeft") - _bs(df, "eyeBlinkRight")).abs()
    v["eyeWide"] = _mean(df, "eyeWideLeft", "eyeWideRight")
    v["squint"] = _mean(df, "eyeSquintLeft", "eyeSquintRight")
    v["browDown"] = _mean(df, "browDownLeft", "browDownRight")
    v["browInnerUp"] = _bs(df, "browInnerUp")
    v["browUp"] = pd.concat([_bs(df, "browInnerUp"),
                             _mean(df, "browOuterUpLeft", "browOuterUpRight")], axis=1).max(axis=1)
    v["frown"] = _mean(df, "mouthFrownLeft", "mouthFrownRight")
    v["sneer"] = _mean(df, "noseSneerLeft", "noseSneerRight")
    v["upperLip"] = _mean(df, "mouthUpperUpLeft", "mouthUpperUpRight")
    v["tension"] = pd.concat([_mean(df, "mouthPressLeft", "mouthPressRight"), v["sneer"],
                              _mean(df, "mouthStretchLeft", "mouthStretchRight")], axis=1).max(axis=1)
    gaze_r = _mean(df, "eyeLookOutRight", "eyeLookInLeft")
    gaze_l = _mean(df, "eyeLookOutLeft", "eyeLookInRight")
    v["side_gaze"] = (gaze_r - gaze_l).abs()
    v["eyeLookUp"] = _mean(df, "eyeLookUpLeft", "eyeLookUpRight")
    v["brow_asym"] = (_bs(df, "browOuterUpLeft") - _bs(df, "browOuterUpRight")).abs()
    v["mouthRoll"] = _mean(df, "mouthRollLower", "mouthRollUpper")
    # 얼굴을 찡그려 쥐어짜는 정도 (눈 질끈 감을 때 같이 움직이는 근육)
    v["scrunch"] = pd.concat([v["browDown"], v["sneer"],
                              _mean(df, "cheekSquintLeft", "cheekSquintRight")], axis=1).max(axis=1)
    for k in ("yaw", "pitch", "roll"):
        v[k] = df[k] if k in df else np.nan
    # 카메라를 정면으로 보는지: 고개 각도(좌우·위아래 중 큰 쪽, 도)와 시선이 가운데서 벗어난 정도(0~1)
    v["head_turn"] = pd.concat([v["yaw"].abs(), v["pitch"].abs()], axis=1).max(axis=1)
    v["gaze_off"] = pd.concat([v["side_gaze"], _mean(df, "eyeLookDownLeft", "eyeLookDownRight"),
                               v["eyeLookUp"]], axis=1).max(axis=1)
    v = v.copy()
    v.loc[~face] = np.nan
    return v


def baseline(v: pd.DataFrame, fps: float, baseline_min: float) -> pd.DataFrame:
    """이동 중앙값 기준선 (스트리머마다, 조명·자세가 바뀌어도 따라감)."""
    win = max(5, int(baseline_min * 60 * fps))
    base = v.rolling(win, center=True, min_periods=max(3, win // 20)).median()
    return base.fillna(v.median())


def with_baseline(v: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    d = (v - base).add_prefix("d_")
    pose = pd.DataFrame({f"{k}_d": (v[k] - base[k]).abs() for k in ("yaw", "pitch", "roll")}, index=v.index)
    pose["head_move"] = pose[["yaw_d", "pitch_d", "roll_d"]].max(axis=1)
    return pd.concat([v, d, pose], axis=1).copy()


def derive_variables(df: pd.DataFrame, fps: float, baseline_min: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = raw_variables(df)
    base = baseline(v, fps, baseline_min)
    return with_baseline(v, base), base


def _ramp(x: pd.Series, lo: float, hi: float) -> pd.Series:
    if hi == lo:
        return (x >= hi).astype(float)
    return ((x - lo) / (hi - lo)).clip(0, 1)


_WARNED: set = set()


def expression_scores(var: pd.DataFrame, spec: dict) -> pd.DataFrame:
    s = pd.DataFrame(index=var.index)
    for name, terms in spec.items():
        parts = []
        for key, rng in terms.items():
            if key.startswith("_"):
                continue
            if key not in var:
                if key not in _WARNED:
                    print(f"  (설정 확인: 표정 '{name}' 의 '{key}' 값을 이 영상에서 못 찾아서 그 표정은 건너뛰어요)")
                    _WARNED.add(key)
                parts.append(pd.Series(0.0, index=var.index))
                continue
            parts.append(_ramp(var[key], float(rng[0]), float(rng[1])).fillna(0.0))  # 값 없음 = 조건 불충족
        s[name] = pd.concat(parts, axis=1).min(axis=1).fillna(0.0) if parts else 0.0
    return s


def gesture_scores(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    s = pd.DataFrame(index=df.index)
    for name, key in spec.items():
        col = f"g_{key}"
        s[name] = df[col].fillna(0.0) if col in df else 0.0
    return s


def prefer_of(spec: dict) -> set:
    """설정에서 _prefer: true 인 분류들 (겹칠 때 우선)."""
    return {n for n, t in spec.items() if isinstance(t, dict) and t.get("_prefer")}


def exclusive(scores: pd.DataFrame, prefer: set | None = None, thr: float = 0.6) -> pd.DataFrame:
    """한 순간은 가장 강한 하나의 분류에만 (같은 컷이 폭소/놀람 둘 다 들어가는 것 방지).
    prefer: 더 구체적인 분류(예: 정면오므림 ⊂ 입내밀기) — 기준을 넘으면 겹치는 일반 분류보다 우선."""
    if scores.empty:
        return scores
    arr = scores.to_numpy()
    cmp = arr.copy()
    for j, c in enumerate(scores.columns):
        if prefer and c in prefer:
            cmp[:, j] = cmp[:, j] + np.where(arr[:, j] >= thr, 1.0, 0.0)
    keep = cmp == cmp.max(axis=1, keepdims=True)
    return pd.DataFrame(np.where(keep, arr, 0.0), index=scores.index, columns=scores.columns)


def exaggeration(df: pd.DataFrame, var: pd.DataFrame, w: dict, fps: float, return_parts: bool = False):
    """'얼마나 과장되고 큼직한가' — 썸네일 각 점수.
    분류 확신도가 아니라 변화의 '크기'를 본다: 얼굴 찌그러짐, 입 크기, 고개, 몸 움직임, 손, 카메라로 다가옴, 소리."""
    face = df["face"].astype(bool)
    # 눈 깜빡임·시선 이동은 '과장'이 아니라서 제외 (말하다 눈 감은 컷이 위로 올라오는 것 방지)
    bs = [c for c in df.columns if c.startswith("bs_") and c != "bs__neutral"
          and not c.startswith(("bs_eyeBlink", "bs_eyeLook"))]
    x = df[bs].where(face)
    med = x.median()
    mad = (x - med).abs().median() * 1.4826 + 0.03
    z = ((x - med) / mad).clip(lower=0).fillna(0).to_numpy()
    expr = pd.Series(np.sort(z, axis=1)[:, -5:].mean(axis=1) / 6.0, index=df.index).clip(upper=2)

    mouth = (var["jawOpen"] if "jawOpen" in var else pd.Series(0, index=df.index)).fillna(0) / 0.6
    head = (var["head_move"] / 30.0).fillna(0).clip(upper=2)

    win = max(5, int(3 * 60 * fps))
    mo = df["motion"] if "motion" in df else pd.Series(np.nan, index=df.index)
    mo_med = mo.rolling(win, center=True, min_periods=3).median()
    mo_mad = (mo - mo_med).abs().rolling(win, center=True, min_periods=3).median() * 1.4826 + 0.004
    motion = ((mo - mo_med) / mo_mad / 6.0).clip(0, 2).fillna(0)

    ha = df["hand_area"] if "hand_area" in df else pd.Series(0.0, index=df.index)
    hands = (ha.fillna(0) * 8).clip(upper=1.5) + 0.2 * (df["n_hands"] > 0)

    fa = ((df["fx1"] - df["fx0"]) * (df["fy1"] - df["fy0"])).where(face)
    fa_base = fa.rolling(max(5, int(10 * 60 * fps)), center=True, min_periods=3).median()
    lean = ((fa / fa_base - 1.0) / 0.5).clip(0, 2).fillna(0)

    audio = (df["audio_z"].clip(lower=0) / 3.0).clip(upper=2).fillna(0) if "audio_z" in df else 0

    comps = pd.DataFrame({"face": expr, "mouth": mouth, "head": head, "motion": motion, "hands": hands,
                          "lean": lean, "audio": audio if not np.isscalar(audio) else 0.0}, index=df.index).fillna(0)
    total = (w.get("face", 1.0) * expr + w.get("mouth", 0.6) * mouth + w.get("head", 0.5) * head
             + w.get("motion", 0.6) * motion + w.get("hands", 0.5) * hands + w.get("lean", 0.4) * lean
             + w.get("audio", 0.4) * audio)
    if return_parts:
        return total.fillna(0), comps
    return total.fillna(0)


def audio_z(db: pd.Series, fps: float, window_min: float = 5) -> pd.Series:
    win = max(5, int(window_min * 60 * fps))
    med = db.rolling(win, center=True, min_periods=3).median()
    mad = (db - med).abs().rolling(win, center=True, min_periods=3).median() * 1.4826 + 1.0
    return ((db - med) / mad).fillna(0)


def _kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """간단한 k-means (k-means++ 시작). 반환: (묶음 번호, 묶음 중심)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    c = [X[rng.integers(n)]]
    d2 = ((X - c[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        c.append(X[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
    C = np.array(c)
    lab = np.zeros(n, int)
    for _ in range(iters):
        dist = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = dist.argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C


def everyday_moments(df: pd.DataFrame, var: pd.DataFrame, comps: pd.DataFrame, t: np.ndarray,
                     face_mask: np.ndarray, skip: np.ndarray, picks: list[dict], n: int, gap: float) -> list[int]:
    """평범한 일상 표정 n장: 눈 뜨고, 정면 가깝고, 몸 안 흔들리는 순간 중 '생김새가 서로 다른' 것들."""
    blink = var["blink"].fillna(1).to_numpy() if "blink" in var else np.zeros(len(df))
    yaw = df["yaw"].abs().fillna(0).to_numpy() if "yaw" in df else np.zeros(len(df))
    body = (comps["motion"] + comps["head"] + comps["audio"]).to_numpy()
    ok = face_mask & ~skip & (blink < 0.30) & (yaw < 25) & (body < np.quantile(body[face_mask], 0.6) if face_mask.any() else True)
    taken = np.array([p["t"] for p in picks]) if picks else np.zeros(0)
    if taken.size:
        ok &= np.min(np.abs(t[:, None] - taken[None, :]), axis=1) >= gap
    idx = np.flatnonzero(ok)
    if len(idx) < n:
        return []
    if len(idx) > 20000:                                   # 너무 많으면 고르게 줄여서
        idx = idx[np.linspace(0, len(idx) - 1, 20000).astype(int)]
    cols = [c for c in df.columns if c.startswith("bs_") and not c.startswith(("bs_eyeBlink", "bs__neutral"))]
    X = df.iloc[idx][cols].fillna(0).to_numpy(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-3)
    lab, C = _kmeans(X, n)
    fa = ((df["fx1"] - df["fx0"]) * (df["fy1"] - df["fy0"])).fillna(0).to_numpy()
    fa = fa / (np.quantile(fa[face_mask], 0.9) + 1e-9) if face_mask.any() else fa
    chosen: list[int] = []
    sizes = np.bincount(lab, minlength=n)
    for j in np.argsort(-sizes):                           # 자주 나오는 얼굴부터
        mem = np.flatnonzero(lab == j)
        if not len(mem):
            continue
        dist = np.sqrt(((X[mem] - C[j]) ** 2).sum(1))
        g = idx[mem]
        # 묶음을 잘 대표하고(가운데), 얼굴 크고, 차분한 순간
        q = -dist / (dist.std() + 1e-6) + 0.8 * np.clip(fa[g], 0, 1.2) - 0.5 * body[g] - 1.5 * blink[g]
        for m in np.argsort(-q):
            k = int(g[m])
            if all(abs(t[k] - t[c]) >= gap for c in chosen):
                chosen.append(k)
                break
    return chosen


def pick_moments(t: np.ndarray, score: np.ndarray, rank: np.ndarray, thr: float,
                 min_run: int, min_gap: float, max_n: int) -> list[int]:
    """score>=thr 구간마다 rank가 가장 높은 지점을 뽑고, 시간 간격 두고 상위 max_n개."""
    active = score >= thr
    idx = np.flatnonzero(active)
    if not len(idx):
        return []
    # 연속 구간으로 묶기 (min_run==1이면 1샘플 끊김은 같은 구간으로 봄)
    max_step = 1 if min_run > 1 else 2
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > max_step) + 1)
    cand = [int(r[np.argmax(rank[r])]) for r in runs if len(r) >= min_run]
    cand.sort(key=lambda k: -rank[k])
    chosen: list[int] = []
    for k in cand:
        if all(abs(t[k] - t[c]) >= min_gap for c in chosen):
            chosen.append(k)
        if len(chosen) >= max_n:
            break
    return chosen


def select(df: pd.DataFrame, cfg: dict, fps: float, taste_model: dict | None = None,
           exclude=None) -> tuple[list[dict], pd.DataFrame]:
    """분류마다 '과장도'가 큰 순간을 우선으로 뽑는다. 취향 모델이 있으면 👍 받을 만한 컷을 더 위로.
    exclude(t) -> True 이면 그 순간은 건너뜀 (👎 받은 컷)."""
    from . import taste
    sel = cfg["selection"]
    var, base = derive_variables(df, fps, cfg["analysis"]["baseline_window_min"])
    if "audio_db" in df:
        df = df.assign(audio_z=audio_z(df["audio_db"], fps))
    ex = exclusive(expression_scores(var, cfg["expressions"]), prefer_of(cfg["expressions"]), cfg["expression_min_score"])
    ge = exclusive(gesture_scores(df, cfg["gestures"]))
    exa_s, comps = exaggeration(df, var, cfg.get("exaggeration", {}), fps, return_parts=True)
    exa = exa_s.to_numpy()
    # 과장도 백분위 (이 VOD 안에서 상위 몇 %인지) — 파일 이름 숫자
    pct = pd.Series(exa).rank(pct=True).to_numpy()
    F = taste.feature_frame(var, comps, ex, ge, df)
    if taste_model:
        like = taste.predict(taste_model, F)            # 0~1: 👍 받을 확률
        boost = 0.4 + 1.2 * like                         # 과장도 × 취향
    else:
        like = np.full(len(df), np.nan)
        boost = np.ones(len(df))
    skip = np.array([bool(exclude(x)) for x in df["t"].to_numpy()]) if exclude else np.zeros(len(df), bool)
    t = df["t"].to_numpy()
    face_mask = df["face"].to_numpy() > 0
    min_pct = float(sel.get("min_exaggeration_pct", 0)) / 100

    def add(axis, name, k, cat_score):
        picks.append({"axis": axis, "category": name, "idx": int(k), "t": float(t[k]),
                      "score": float(cat_score), "exag": float(exa[k]), "pct": float(pct[k]),
                      "like": None if np.isnan(like[k]) else round(float(like[k]), 3),
                      "feat": {c: round(float(F.iat[k, j]), 4) for j, c in enumerate(F.columns)}})

    # 잔잔한 컷 순위: 얼굴 표정은 분명한데 몸·고개·손·소리는 조용한 순간
    body = (comps["motion"] + comps["head"] + 0.5 * comps["hands"] + 0.5 * comps["lean"] + comps["audio"]).to_numpy()
    calm_rank = (0.4 + 0.6 * np.clip(comps["face"].to_numpy(), 0, 1)) / (1.0 + body)

    picks: list[dict] = []
    for axis, scores, thr, spec in (
        ("표정", ex, cfg["expression_min_score"], cfg["expressions"]),
        ("손동작", ge, cfg["gesture_min_score"], cfg["gestures"]),
    ):
        for name in scores.columns:
            s = scores[name].to_numpy()
            # 분류는 '문턱'만 넘으면 되고, 순위는 과장도가 결정
            rank = exa * (0.6 + 0.4 * s) * boost
            opt = spec[name] if isinstance(spec[name], dict) else {}
            if not opt.get("_skip_exag_filter"):
                ok = pct >= min_pct
                if taste_model:                              # 취향상 확실히 좋아할 컷은 과장도 낮아도 살림
                    ok = ok | (like >= 0.8)
                rank = np.where(ok, rank, -1.0)
            rank = np.where(skip, -1.0, rank)
            min_run = int(opt.get("_min_run", 1))
            max_n = int(opt.get("_max", sel["max_per_category"]))
            # 이 스트리머에게 늘 있는 표정이면(평소 모습) 특별하지 않으니 가장 센 몇 장만
            rate = float((s[face_mask] >= thr).mean()) if face_mask.any() else 0.0
            common = float(sel.get("common_rate", 0.02))
            if rate > common:
                max_n = min(max_n, max(3, int(round(sel["max_per_category"] * common / rate))))
            # 자리의 일부(calm_share)는 '과장도'가 아니라 '표정이 얼마나 또렷한지'로 채움
            # → 크게 움직이지 않아도 표정이 분명한 잔잔한 컷도 남음
            calm = 0.0 if (opt.get("_skip_exag_filter") or axis != "표정") else float(sel.get("calm_share", 0))
            n_main = max_n - int(round(max_n * calm))
            gap = sel["min_gap_sec"]
            chosen = pick_moments(t, np.where(rank >= 0, s, 0), rank, thr, min_run, gap, n_main)
            for k in chosen:
                add(axis, name, k, s[k])
            target = len(chosen) + (max_n - n_main)
            if target > len(chosen):
                rank2 = np.where(skip, -1.0, s * calm_rank * boost)
                for k in pick_moments(t, np.where(rank2 >= 0, s, 0), rank2, thr, min_run, gap, max_n * 4):
                    if len(chosen) >= target:
                        break
                    if all(abs(t[k] - t[c]) >= gap for c in chosen):
                        chosen.append(k)
                        add(axis, name, k, s[k])
                        picks[-1]["calm"] = True

    # 큰리액션: 분류는 안 되지만 과장도 최상위인 순간
    n_big = int(sel.get("big_reactions", 0))
    if n_big > 0 and len(exa):
        thr = float(np.quantile(exa, 0.97))
        taken = np.array([p["t"] for p in picks]) if picks else np.zeros(0)
        cnt = 0
        big_rank = np.where(skip, -1.0, exa * boost)
        for k in pick_moments(t, np.where(skip, 0, exa), big_rank, thr, 1, sel["min_gap_sec"] * 2, n_big * 3):
            if taken.size and np.min(np.abs(taken - t[k])) < sel["min_gap_sec"]:
                continue
            add("큰리액션", "큰리액션", k, 1.0)
            cnt += 1
            if cnt >= n_big:
                break

    # 은근: 크게 터지진 않았지만 뜻이 담긴 표정 (살짝 썩소, 살짝 갸웃 …)
    #   기준(min_score)엔 못 미치지만 분명히 드러나 있고, 0.7초 이상 유지되고, 몸은 차분할 때
    n_sub = int(sel.get("subtle_per_category", 0))
    if n_sub > 0:
        lo = float(sel.get("subtle_min_score", 0.3))
        skip_cats = set(sel.get("subtle_skip", []))
        blink_v = var["blink"].fillna(1).to_numpy() if "blink" in var else np.zeros(len(df))
        taken = np.array([p["t"] for p in picks]) if picks else np.zeros(0)
        far = (np.min(np.abs(t[:, None] - taken[None, :]), axis=1) >= sel["min_gap_sec"]) if taken.size \
            else np.ones(len(t), bool)
        thr_e = cfg["expression_min_score"]
        for name in ex.columns:
            if name in skip_cats:
                continue
            s = ex[name].to_numpy()
            cand = face_mask & ~skip & far & (s >= lo) & (s < thr_e) & (blink_v < 0.45)
            if not cand.any():
                continue
            rank = np.where(cand, s * calm_rank * boost, -1.0)
            for k in pick_moments(t, np.where(cand, s, 0), rank, lo, 2, sel["min_gap_sec"], n_sub):
                add("은근", name, k, s[k])
                picks[-1]["subtle"] = True

    # 일상: 평소의 평범한 얼굴도 다양하게 (방송 전체에서, 서로 다르게 생긴 얼굴끼리 묶어 묶음마다 1장)
    n_day = int(sel.get("everyday", 0))
    if n_day > 0:
        for k in everyday_moments(df, var, comps, t, face_mask, skip, picks, n_day, float(sel["min_gap_sec"])):
            add("일상", "일상", k, 1.0)

    # 같은 시점에 표정+손동작이 겹치면 태그로 서로 표시
    for p in picks:
        k = p["idx"]
        tags = [c for c in ex.columns if ex.at[df.index[k], c] >= cfg["expression_min_score"]]
        tags += [c for c in ge.columns if ge.at[df.index[k], c] >= cfg["gesture_min_score"]]
        if p.get("subtle"):
            tags = [p["category"], "은근"]
        p["tags"] = tags
    return picks, base
