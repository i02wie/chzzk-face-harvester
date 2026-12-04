"""👍 받은 컷 '완성본' 만들기: 마이크 지우기 + 배경 누끼.

원본 보존 규칙 (가장 중요)
- 마이크 영역(마스크) 밖의 픽셀은 원본에서 그대로 복사한다. AI가 만든 픽셀은 마스크 안에만 들어간다.
- 누끼는 색을 건드리지 않고 투명도(알파)만 붙인다.
- 저장 직전에 원본과 비교해서 마스크 밖에 바뀐 픽셀이 하나라도 있으면 저장하지 않는다.

사용 모델 (처음 한 번 자동 다운로드)
- YOLOE-11L-seg : 글자("microphone")로 물체 찾기
- MobileSAM     : 찾은 마이크 외곽선 정밀하게 따기
- LaMa          : 마이크 자리 자연스럽게 채우기
- BiRefNet-portrait (rembg) : 사람 누끼
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import urllib.request

import cv2
import numpy as np

OUT_DIR = "_완성"
ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
URLS = {
    "yoloe-11l-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11l-seg.pt",
    "mobile_sam.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/mobile_sam.pt",
    "big-lama.pt": "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
}


# ── 준비 ─────────────────────────────────────────────────────

def has_nvidia() -> bool:
    import shutil
    return shutil.which("nvidia-smi") is not None


def rembg_packages() -> list[str]:
    """NVIDIA 그래픽카드가 있으면 GPU판 (CUDA 라이브러리까지 pip로 같이 받아서 따로 설치할 것 없음)."""
    return ["rembg", "onnxruntime-gpu[cuda,cudnn]"] if has_nvidia() else ["rembg[cpu]"]


def ensure_rembg() -> None:
    try:
        import onnxruntime  # noqa: F401
        import rembg  # noqa: F401
        if has_nvidia() and "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            raise ImportError
    except ImportError:
        print("[완성본] 누끼 도구 설치 중…" + (" (NVIDIA 그래픽카드용)" if has_nvidia() else ""))
        if has_nvidia():   # CPU판이 먼저 깔려 있으면 GPU판과 충돌해서 정리
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"])
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                            *rembg_packages()])
        if r.returncode != 0:
            raise RuntimeError("누끼 도구 설치 실패 — 위 메시지를 Claude에게 보여주세요")


def ensure_deps(need_mic: bool = True) -> None:
    if not need_mic:                    # 누끼만이면 rembg만 있으면 됨
        ensure_rembg()
        return
    missing = []
    for mod, pkg in (("torch", "torch"), ("ultralytics", "ultralytics")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[완성본] 처음 한 번 AI 도구 설치 중… ({', '.join(missing)}) — 몇 분 걸려요")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing])
        if r.returncode != 0:
            raise RuntimeError("AI 도구 설치 실패 — 위 메시지를 Claude에게 보여주세요")
    ensure_rembg()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")


def _download(url: str, path: str) -> None:
    for attempt in range(4):
        try:
            return _download_once(url, path)
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  다운로드가 끊겨서 다시 시도해요 ({attempt + 1}/3): {e}")


def _download_once(url: str, path: str) -> None:
    from tqdm import tqdm
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        total = int(r.headers.get("Content-Length", 0))
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=f"  {os.path.basename(path)}", dynamic_ncols=True)
        with open(path + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                bar.update(len(b))
        bar.close()
    os.replace(path + ".part", path)


def ensure_models(model_dir: str) -> dict[str, str]:
    d = os.path.join(model_dir, "finish")
    paths = {}
    for name, url in URLS.items():
        p = os.path.join(d, name)
        if not os.path.exists(p) or os.path.getsize(p) < 100000:
            print(f"[완성본] 모델 받는 중 (처음 한 번): {name}")
            _download(url, p)
        paths[name] = p
    return paths


# ── 모델 ─────────────────────────────────────────────────────

def wants_mic(cfg: dict | None) -> bool:
    f = (cfg or {}).get("finish", {})
    return bool(f.get("remove_mic", False) or f.get("remove_earphones", False))


class Finisher:
    def __init__(self, model_dir: str, cfg: dict | None = None):
        self.cfg = (cfg or {}).get("finish", {})
        self.need_mic = wants_mic(cfg)
        ensure_deps(self.need_mic)
        self._rembg = None
        if not self.need_mic:            # 기본: 배경 누끼만 (마이크용 AI 모델은 안 받음)
            return
        self.paths = ensure_models(model_dir)
        import torch
        from ultralytics import SAM, YOLOE
        self.torch = torch
        d = torch.load(os.path.join(ASSET_DIR, "prompts_yoloe11l.pt"), weights_only=False)
        self.names = d["names"]
        self.groups = d["groups"]
        self.yolo = YOLOE(self.paths["yoloe-11l-seg.pt"])
        self.yolo.set_classes(self.names, d["pe"])
        self.sam = SAM(self.paths["mobile_sam.pt"])
        self.lama = torch.jit.load(self.paths["big-lama.pt"], map_location="cpu").eval()

    # 물체 후보 (마이크 / 이어폰)
    def candidates(self, rgb: np.ndarray, group: str = "mic", conf: float = 0.03) -> list[tuple]:
        want = {i for i, n in enumerate(self.names) if n in self.groups[group]}
        r = self.yolo.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=conf, imgsz=640, verbose=False)[0]
        out = []
        for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            if int(c) in want:
                out.append((tuple(float(v) for v in b), float(s)))
        return out

    def sam_mask(self, rgb: np.ndarray, box) -> np.ndarray | None:
        H, W = rgb.shape[:2]
        r = self.sam.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), bboxes=[list(box)], verbose=False)[0]
        if r.masks is None:
            return None
        m = (r.masks.data.cpu().numpy()[0] > 0.5).astype(np.uint8)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        # 안전장치: 마스크가 상자 안에 대부분 있고, 크기가 그럴듯해야 함
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        ex = np.zeros_like(m)
        ex[max(0, y0 - bh // 8):y1 + bh // 8, max(0, x0 - bw // 8):x1 + bw // 8] = 1
        area = int(m.sum())
        if area < 0.12 * bw * bh or area > 1.25 * bw * bh or (m & ex).sum() < 0.85 * area:
            return None
        grow = max(2, int(round(min(bw, bh) * 0.06)))          # 가장자리 그림자·테두리까지 살짝
        return cv2.dilate(m, np.ones((grow * 2 + 1, grow * 2 + 1), np.uint8))

    def inpaint(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """마스크 주변 창만 LaMa로 채움 (해상도 유지 + 빠름)."""
        ys, xs = np.nonzero(mask)
        H, W = mask.shape
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        py, px = max(16, (y1 - y0)), max(16, (x1 - x0))
        Y0, Y1, X0, X1 = max(0, y0 - py), min(H, y1 + py), max(0, x0 - px), min(W, x1 + px)
        win = rgb[Y0:Y1, X0:X1].astype(np.float32) / 255
        mw = mask[Y0:Y1, X0:X1].astype(np.float32)
        h, w = mw.shape
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        win = np.pad(win, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mw = np.pad(mw, ((0, ph), (0, pw)))
        t = self.torch
        with t.no_grad():
            out = self.lama(t.from_numpy(win).permute(2, 0, 1)[None], t.from_numpy(mw)[None, None])
        out = (out[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)[:h, :w]
        full = rgb.copy()
        full[Y0:Y1, X0:X1] = out
        return full

    def alpha(self, rgb: np.ndarray) -> np.ndarray:
        from PIL import Image
        from rembg import new_session, remove
        if self._rembg is None:
            try:
                import onnxruntime as ort
                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()            # pip로 받은 CUDA 라이브러리 불러오기
            except Exception:
                pass
            print("[완성본] 누끼 모델 준비 중 (처음 한 번 약 1GB 다운로드)…")
            last = None
            for attempt in range(4):              # 큰 파일이라 중간에 끊기면 다시 받기
                try:
                    self._rembg = new_session(self.cfg.get("cutout_model", "birefnet-portrait"))
                    break
                except Exception as e:
                    last = e
                    print(f"  다운로드가 끊겨서 다시 시도해요 ({attempt + 1}/4)")
            if self._rembg is None:
                raise RuntimeError(f"누끼 모델을 받지 못했어요: {last}")
            try:
                prov = self._rembg.inner_session.get_providers()
                print("[완성본] 누끼: " + ("그래픽카드(GPU) 사용 ✓" if "CUDAExecutionProvider" in prov
                                         else "CPU 사용 (그래픽카드를 못 써서 느릴 수 있어요)"))
            except Exception:
                pass
        m = remove(Image.fromarray(rgb), session=self._rembg, only_mask=True, post_process_mask=False)
        return np.array(m.convert("L"))

    # 한 장 완성
    def finish(self, rgb: np.ndarray, mic_box, ear_boxes=()) -> tuple[np.ndarray, dict]:
        rep = {"mic": False, "changed_px": 0, "check": "ok", "warn": None}
        mask = np.zeros(rgb.shape[:2], np.uint8)
        for box in ([mic_box] if mic_box is not None else []) + list(ear_boxes):
            m = self.sam_mask(rgb, box)
            if m is not None:
                mask |= m
        work = rgb
        if mask.any():
            filled = self.inpaint(rgb, mask)
            work = rgb.copy()
            work[mask > 0] = filled[mask > 0]          # ← 마스크 안만 바꿈
            rep["mic"] = True
        # 검사: 마스크 밖이 원본과 완전히 같은가
        changed = np.any(work != rgb, axis=2)
        if (changed & (mask == 0)).any():
            raise RuntimeError("원본 보존 검사 실패 (마스크 밖 픽셀이 바뀜) — 저장하지 않았어요")
        rep["changed_px"] = int(changed.sum())
        a = self.alpha(work)
        rgba = np.dstack([work, a])
        if not np.array_equal(rgba[..., :3][mask == 0], rgb[mask == 0]):
            raise RuntimeError("원본 보존 검사 실패 (누끼 단계) — 저장하지 않았어요")
        return rgba, rep


# ── 마이크 위치 정하기 (같은 방송의 여러 컷으로 투표) ──────────

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _prior_ok(box_n, face_n) -> bool:
    """마이크는 거의 항상 얼굴보다 아래, 얼굴 가까이에 있음 (배경 물체 오검출 제외)."""
    cx, cy = (box_n[0] + box_n[2]) / 2, (box_n[1] + box_n[3]) / 2
    if face_n:
        fcx, fcy = (face_n[0] + face_n[2]) / 2, (face_n[1] + face_n[3]) / 2
        fw = face_n[2] - face_n[0]
        return cy > fcy and abs(cx - fcx) < 2.0 * fw
    return cy > 0.45


def vote_mic_box(fin: Finisher, items: list[tuple[np.ndarray, list | None]], group: str = "mic"):
    """items: [(이미지 RGB, 얼굴 박스(0~1) 또는 None)] — 같은 캠 영역에서 나온 컷들.
    여러 장에서 같은 자리에 반복해서 잡히는 것만 인정. 반환: 정규화 박스(0~1) 또는 None."""
    hits = []          # (정규화 박스, conf, 이미지 번호)
    for i, (img, face) in enumerate(items):
        H, W = img.shape[:2]
        for b, s in fin.candidates(img, group):
            bn = (b[0] / W, b[1] / H, b[2] / W, b[3] / H)
            if group != "mic" or _prior_ok(bn, face):
                hits.append((bn, s, i))
    clusters: list[dict] = []
    for bn, s, i in sorted(hits, key=lambda h: -h[1]):
        for c in clusters:
            if _iou(bn, c["ref"]) > 0.35:
                c["boxes"].append(bn)
                c["imgs"].add(i)
                c["conf"] += s
                break
        else:
            clusters.append({"ref": bn, "boxes": [bn], "imgs": {i}, "conf": s})
    if not clusters:
        return None
    best = max(clusters, key=lambda c: (len(c["imgs"]), c["conf"]))
    n = len(items)
    need = 1 if n == 1 else max(2, int(np.ceil(0.25 * n)))
    if len(best["imgs"]) < need or (n == 1 and best["conf"] < 0.25):
        return None
    b = np.median(np.array(best["boxes"]), axis=0)
    w, h = b[2] - b[0], b[3] - b[1]
    return [float(max(0, b[0] - 0.08 * w)), float(max(0, b[1] - 0.06 * h)),
            float(min(1, b[2] + 0.08 * w)), float(min(1, b[3] + 0.06 * h))]


# ── 라이브러리 단위 처리 ─────────────────────────────────────

def _read_rgb(path: str) -> np.ndarray | None:
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _write_png(path: str, rgba: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if ok:
        with open(path + ".tmp", "wb") as f:
            f.write(buf.tobytes())
        os.replace(path + ".tmp", path)


def _picks(lib: str) -> dict[str, dict]:
    out = {}
    for pj in glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
        with open(pj, encoding="utf-8") as f:
            for p in json.load(f):
                out[p["file"]] = p
    return out


def mic_box_for(fin: Finisher, lib: str, pick: dict, all_picks: dict[str, dict], group: str = "mic"):
    """같은 VOD·같은 캠 영역의 컷들로 마이크 위치를 정하고 _cache/VOD/mic.json 에 저장해 재사용."""
    key = f"{group}:" + ",".join(str(v) for v in pick.get("roi", []))
    cpath = os.path.join(lib, "_cache", pick["vod_id"], "mic.json")
    try:
        with open(cpath, encoding="utf-8") as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    if key not in cache:
        same = [p for p in all_picks.values() if p["vod_id"] == pick["vod_id"] and p.get("roi") == pick.get("roi")]
        same = sorted(same, key=lambda p: -p.get("exag", 0))[:24]
        items = []
        for p in same:
            img = _read_rgb(os.path.join(lib, p["file"]))
            if img is not None:
                items.append((img, p.get("face")))
        print(f"[완성본] {pick['vod_id']} 캠의 {'마이크' if group == 'mic' else '이어폰'} 위치 찾는 중 (같은 방송 컷 {len(items)}장으로 투표)…")
        cache[key] = vote_mic_box(fin, items, group)
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        with open(cpath, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        print("   → " + ("찾음" if cache[key] else "확실하지 않아서 지우지 않을게요 (누끼만)"))
    return cache[key]


def finish_one(fin: Finisher, lib: str, file: str, all_picks: dict[str, dict] | None = None) -> dict:
    all_picks = all_picks or _picks(lib)
    pick = all_picks.get(file)
    if pick is None:
        raise RuntimeError("사진 정보를 찾지 못함")
    rgb = _read_rgb(os.path.join(lib, file))
    if rgb is None:
        raise RuntimeError("사진을 읽지 못함")
    H, W = rgb.shape[:2]
    boxes = []
    if fin.need_mic and fin.cfg.get("remove_mic", False):
        bn = mic_box_for(fin, lib, pick, all_picks, "mic")
        if bn:
            boxes.append([bn[0] * W, bn[1] * H, bn[2] * W, bn[3] * H])
    ear = []
    if fin.need_mic and fin.cfg.get("remove_earphones", False):
        en = mic_box_for(fin, lib, pick, all_picks, "earphone")
        if en:
            ear.append([en[0] * W, en[1] * H, en[2] * W, en[3] * H])
    rgba, rep = fin.finish(rgb, boxes[0] if boxes else None, ear)
    rep["mic_on"] = fin.need_mic
    face = pick.get("face")
    if rep["mic"] and face and boxes:
        fx0, fy0, fx1, fy1 = face[0] * W, face[1] * H, face[2] * W, face[3] * H
        b = boxes[0]
        ov = max(0, min(b[2], fx1) - max(b[0], fx0)) * max(0, min(b[3], fy1) - max(b[1], fy0))
        if ov > 0.18 * (fx1 - fx0) * (fy1 - fy0):
            rep["warn"] = "마이크가 얼굴(입·턱)을 가려서 그 부분은 AI가 새로 그렸어요 — 확인 필요"
    _write_png(os.path.join(lib, OUT_DIR, file), rgba)
    save_info(lib, file, rep)
    return rep


def _info_path(lib: str) -> str:
    return os.path.join(lib, "_cache", "finish.json")


def load_info(lib: str) -> dict:
    try:
        with open(_info_path(lib), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_info(lib: str, file: str, rep: dict | None) -> None:
    info = load_info(lib)
    if rep is None:
        info.pop(file, None)
    else:
        info[file] = rep
    os.makedirs(os.path.dirname(_info_path(lib)), exist_ok=True)
    with open(_info_path(lib) + ".tmp", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    os.replace(_info_path(lib) + ".tmp", _info_path(lib))


def remove_output(lib: str, file: str) -> None:
    p = os.path.join(lib, OUT_DIR, file)
    if os.path.exists(p):
        os.remove(p)
    save_info(lib, file, None)


def pending(lib: str, cfg: dict | None = None) -> list[str]:
    """👍 받았는데 아직 완성본이 없는 사진들 + 지금 설정과 다르게 만들어진 완성본(예: 마이크 지우기 끈 뒤)."""
    from . import taste
    fb = taste.load_feedback(lib)
    picks = _picks(lib)
    info = load_info(lib)
    mic_now = wants_mic(cfg)
    out = []
    for file, p in picks.items():
        if taste.vote_of(fb, p["vod_id"], p["t"]) < 0.75:
            continue
        exists = os.path.exists(os.path.join(lib, OUT_DIR, file))
        rep = info.get(file, {})
        made_with_mic = bool(rep.get("mic_on", rep.get("mic", False)))
        if not exists or (cfg is not None and made_with_mic != mic_now):
            out.append(file)
    return sorted(out)
