"""취향 학습: 갤러리에서 누른 👍/👎로 '내가 썸네일로 고르는 컷'을 배워서 순위에 반영.

- 평가는 스트리머 폴더마다 _cache/feedback.json 에 쌓임
- 학습은 모든 스트리머 폴더의 평가를 합쳐서 (특징이 각 스트리머의 평소 얼굴 대비 값이라 서로 통함)
- 작은 로지스틱 회귀 (numpy만 사용). 평가가 적을 땐 강하게 규제해서 과하게 휘둘리지 않음
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time

import numpy as np
import pandas as pd

MIN_EACH = 3          # 👍, 👎 각각 최소 몇 개부터 학습
FEEDBACK = "feedback.json"


# ── 특징 ─────────────────────────────────────────────────────

VAR_KEYS = ["smile", "d_smile", "jawOpen", "eyeWide", "d_eyeWide", "blink", "squint", "browUp", "d_browUp",
            "browDown", "d_browDown", "frown", "d_frown", "sneer", "tension", "mouthPucker", "cheekPuff",
            "side_gaze", "head_move", "smile_asym", "brow_asym", "eyeLookUp", "mouthRoll", "scrunch"]


def feature_frame(var: pd.DataFrame, comps: pd.DataFrame, ex: pd.DataFrame, ge: pd.DataFrame,
                  df: pd.DataFrame) -> pd.DataFrame:
    F = pd.DataFrame(index=var.index)
    for c in comps.columns:
        F[f"x_{c}"] = comps[c]
    for k in VAR_KEYS:
        if k in var:
            F[f"v_{k}"] = var[k]
    F["v_hands"] = (df["n_hands"] > 0).astype(float)
    for c in ex.columns:
        F[f"e_{c}"] = ex[c]
    for c in ge.columns:
        F[f"g_{c}"] = ge[c]
    return F.fillna(0.0).astype(float)


# ── 평가 저장/읽기 ───────────────────────────────────────────

def feedback_path(lib: str) -> str:
    return os.path.join(lib, "_cache", FEEDBACK)


_FB_LOCK = threading.RLock()       # 평가 저장은 한 번에 하나씩 (동시에 누르면 서로 덮어써서 평가가 사라졌음)


def load_feedback(lib: str, strict: bool = False) -> list[dict]:
    """평가 기록 읽기. 파일이 잠깐 잠겨 있으면(윈도우에서 저장 중) 기다렸다 다시 읽음.
    strict=True: 파일이 있는데 못 읽으면 빈 목록 대신 오류 (저장할 때 — 빈 목록으로 덮어써 평가가 날아가지 않게)."""
    path = feedback_path(lib)
    last = None
    for _ in range(20):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as e:
            last = e
            time.sleep(0.1)
    if strict:
        raise RuntimeError(f"평가 기록을 읽지 못했어요 (잠시 뒤 다시 눌러주세요): {last}")
    return []


def _write_feedback(lib: str, fb: list[dict]) -> None:
    os.makedirs(os.path.dirname(feedback_path(lib)), exist_ok=True)
    _backup(lib)
    tmp = feedback_path(lib) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(fb, f, ensure_ascii=False)
    for i in range(20):                    # 윈도우: 다른 곳에서 읽는 중이면 바꿔치기가 잠깐 막힘
        try:
            os.replace(tmp, feedback_path(lib))
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.1)


def _backup(lib: str, keep: int = 50) -> None:
    """평가 기록 자동 백업: 10분마다 한 벌씩, 최근 50벌 보관 (_cache/평가백업)."""
    import shutil
    import time
    src = feedback_path(lib)
    if not os.path.exists(src):
        return
    d = os.path.join(lib, "_cache", "평가백업")
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H") + f"{int(time.strftime('%M')) // 10}0"
    dst = os.path.join(d, f"feedback_{stamp}.json")
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
        olds = sorted(f for f in os.listdir(d) if f.startswith("feedback_"))
        for f in olds[:-keep]:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass


def save_vote(lib: str, file: str, vote: float) -> dict | None:
    """갤러리에서 누른 평가 저장. vote: 1(👍) / 0.5(🤷 애매) / -1(👎) / 0(취소)."""
    pick = None
    for pj in glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
        with open(pj, encoding="utf-8") as f:
            for p in json.load(f):
                if p.get("file") == file:
                    pick = p
                    break
        if pick:
            break
    if pick is None:
        return None
    with _FB_LOCK:
        old = load_feedback(lib, strict=True)
        fb = [v for v in old if not _same(v, pick["vod_id"], pick["t"])]
        if vote:
            fb.append({"vod_id": pick["vod_id"], "t": pick["t"], "file": file, "vote": float(vote),
                       "tags": pick.get("tags", []),
                       "feat": pick.get("feat", {})})
        elif len(fb) < len(old):           # 취소한 것 기록 (백업에서 되살릴 때 다시 살아나지 않게)
            _log_cancel(lib, pick["vod_id"], pick["t"])
        _write_feedback(lib, fb)
    return {"ok": True, "n": len(fb)}


def save_unrated_votes(lib: str, files: list[str], vote: float) -> list[str]:
    """아직 평가 안 한 사진들에 한꺼번에 같은 평가를 저장 (한 번만 씀). 실제로 평가한 파일 목록 반환.
    이미 👍/🤷/👎 한 사진은 절대 건드리지 않음."""
    want = set(files)
    picks = []
    for pj in glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
        with open(pj, encoding="utf-8") as f:
            picks += [p for p in json.load(f) if p.get("file") in want]
    with _FB_LOCK:
        return _save_unrated(lib, picks, vote)


def _save_unrated(lib: str, picks: list[dict], vote: float) -> list[str]:
    fb = load_feedback(lib, strict=True)
    done = []
    for pick in picks:
        if vote_of(fb, pick["vod_id"], pick["t"]) != 0:
            continue
        fb.append({"vod_id": pick["vod_id"], "t": pick["t"], "file": pick["file"], "vote": float(vote),
                   "tags": pick.get("tags", []), "feat": pick.get("feat", {})})
        done.append(pick["file"])
    if done:
        _write_feedback(lib, fb)
    return done


# ── 사라진 평가 되살리기 ─────────────────────────────────────

def _cancel_path(lib: str) -> str:
    return os.path.join(lib, "_cache", "평가취소.json")


def _log_cancel(lib: str, vod_id: str, t: float) -> None:
    try:
        with open(_cancel_path(lib), encoding="utf-8") as f:
            log = json.load(f)
    except (OSError, ValueError):
        log = []
    log.append({"vod_id": vod_id, "t": t, "at": time.time()})
    with open(_cancel_path(lib), "w", encoding="utf-8") as f:
        json.dump(log[-5000:], f)


def restore_lost_votes(lib: str, picks: list[dict]) -> int:
    """자동 백업(_cache/평가백업)에는 있는데 지금 기록에서 사라진 평가를 되살림.
    지금 갤러리에 있는 '평가 안 한' 사진만, 직접 취소한 적 없는 것만. 되살린 개수 반환."""
    d = os.path.join(lib, "_cache", "평가백업")
    if not os.path.isdir(d):
        return 0
    try:
        with open(_cancel_path(lib), encoding="utf-8") as f:
            cancels = json.load(f)
    except (OSError, ValueError):
        cancels = []
    with _FB_LOCK:
        fb = load_feedback(lib, strict=True)
        found: dict[tuple, dict] = {}           # (방송, 시각) → 그 순간의 가장 최근 평가
        for name in sorted(os.listdir(d)):          # 오래된 것 → 최근 것 (최근 평가가 이김)
            if not name.startswith("feedback_"):
                continue
            try:
                with open(os.path.join(d, name), encoding="utf-8") as f:
                    for v in json.load(f):
                        found[(v["vod_id"], round(float(v["t"]), 2))] = v
            except (OSError, ValueError, KeyError, TypeError):
                continue
        by_vod: dict[str, list[dict]] = {}
        for (vid, _), v in found.items():
            by_vod.setdefault(vid, []).append(v)
        cur: dict[str, list[dict]] = {}
        for v in fb:
            cur.setdefault(v["vod_id"], []).append(v)
        can: dict[str, list[dict]] = {}
        for c in cancels:
            can.setdefault(c.get("vod_id"), []).append(c)
        add = []
        for p in picks:
            vid = p["vod_id"]
            if vote_of(cur.get(vid, []), vid, p["t"]) != 0 or any(_same(c, vid, p["t"]) for c in can.get(vid, [])):
                continue
            best = None
            for v in by_vod.get(vid, []):
                if v.get("vote") and _same(v, vid, p["t"]) and (best is None or abs(v["t"] - p["t"]) < abs(best["t"] - p["t"])):
                    best = v
            if best is not None:
                add.append(best)
        if add:
            _write_feedback(lib, fb + add)
    return len(add)


def _tol(vod_id: str) -> float:
    """같은 순간으로 볼 시간 차이.
    방송 컷: 다시 고르기를 하면 베스트 프레임이 조금 달라질 수 있어서 ±2초.
    가져온 사진: t가 사진 번호라서 정확히 같아야 함 (옆 사진과 섞이지 않게)."""
    return 0.01 if str(vod_id).startswith("import") else 2.0


def _same(v: dict, vod_id: str, t: float) -> bool:
    return v["vod_id"] == vod_id and abs(v["t"] - t) < _tol(vod_id)


def vote_of(feedback: list[dict], vod_id: str, t: float) -> float:
    best = None
    for v in feedback:
        if _same(v, vod_id, t) and (best is None or abs(v["t"] - t) < abs(best["t"] - t)):
            best = v
    return float(best["vote"]) if best else 0.0


def all_votes(out_root: str) -> list[dict]:
    out = []
    for lib in glob.glob(os.path.join(out_root, "*")):
        if os.path.isdir(os.path.join(lib, "_cache")):
            out += [v for v in load_feedback(lib) if v.get("feat")]
    return out


# ── 학습 / 예측 ──────────────────────────────────────────────

def train(votes: list[dict]) -> dict | None:
    pos = sum(v["vote"] >= 0.75 for v in votes)
    neg = sum(v["vote"] < 0 for v in votes)
    mid = len(votes) - pos - neg
    if pos < MIN_EACH or neg < MIN_EACH:
        return None
    names = sorted({k for v in votes for k in v["feat"]})
    X = np.array([[float(v["feat"].get(k, 0.0)) for k in names] for v in votes])
    # 👍 = 1, 🤷 애매 = 0.5 (좋지도 싫지도 않음), 👎 = 0
    y = np.array([1.0 if v["vote"] >= 0.75 else (0.5 if v["vote"] > 0 else 0.0) for v in votes])
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    lam = 4.0 / max(1.0, len(votes) / 20)        # 평가가 적을수록 강하게 규제
    w, b = np.zeros(Z.shape[1]), float(np.log((pos + 1) / (neg + 1)))
    wt = np.where(y > 0.75, len(y) / (2 * pos), np.where(y < 0.25, len(y) / (2 * neg), 1.0))  # 👍/👎 수가 달라도 균형
    for _ in range(600):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * wt
        w -= 0.1 * (Z.T @ g / len(y) + lam * w / len(y))
        b -= 0.1 * g.mean()
    acc = float((((Z @ w + b) > 0) == (y > 0.5)).mean())
    return {"names": names, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": b,
            "n_pos": pos, "n_neg": neg, "n_mid": mid, "train_acc": acc}


def predict(model: dict, F: pd.DataFrame) -> np.ndarray:
    X = np.column_stack([F[k].to_numpy() if k in F else np.zeros(len(F)) for k in model["names"]])
    Z = (X - np.array(model["mu"])) / np.array(model["sd"])
    return 1 / (1 + np.exp(-(Z @ np.array(model["w"]) + model["b"])))


def top_traits(model: dict, n: int = 3) -> tuple[list[str], list[str]]:
    """사람이 읽을 수 있게: 좋아하는 특징 / 싫어하는 특징."""
    label = {"x_face": "얼굴 크게 찌그러짐", "x_mouth": "입 크게", "x_head": "고개 움직임", "x_motion": "몸 움직임",
             "x_hands": "손 크게", "x_lean": "카메라로 다가옴", "x_audio": "소리 큼", "v_blink": "눈 감김",
             "v_smile": "웃음", "v_jawOpen": "입 벌림", "v_eyeWide": "눈 크게", "v_browDown": "인상 씀",
             "v_hands": "손 나옴", "v_side_gaze": "곁눈질", "v_head_move": "고개 돌림"}
    pairs = sorted(zip(model["w"], model["names"]))

    def nice(k):
        return label.get(k) or (k[2:] if k[:2] in ("e_", "g_") else None)
    likes = [nice(k) for w, k in reversed(pairs) if w > 0.05 and nice(k)][:n]
    dislikes = [nice(k) for w, k in pairs if w < -0.05 and nice(k)][:n]
    return likes, dislikes
