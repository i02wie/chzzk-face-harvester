"""방송 화면에서 스트리머 캠 영역 자동 찾기.

1) 얼굴 후보 찾기: YuNet(작은 얼굴에 강함) → OpenCV Haar → MediaPipe 순으로 가능한 것 사용
2) 여러 프레임에서 '같은 자리에 계속 있는 얼굴'만 스트리머로 인정 (게임 속 캐릭터 얼굴 제외)
3) 캠 테두리 맞추기: 바깥(게임)은 프레임마다 변하고 안쪽(방/사람)은 거의 그대로인 직선 경계를 찾음
   - 사각형 캠: 네 변이 다 잡혀서 캠 영역에 딱 맞게 잘림
   - 누끼(배경 지운) 캠: 보통 아래 잘린 선만 잡힘 → 나머지 변은 얼굴 기준으로 넉넉하게
"""
from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


class FaceFinder:
    def __init__(self, model_dir: str, mp_analyzer=None):
        self.yunet = None
        self.haar = None
        self.mp = mp_analyzer
        p = os.path.join(model_dir, "face_detection_yunet_2023mar.onnx")
        try:
            if not os.path.exists(p) or os.path.getsize(p) < 10000:
                print("[모델] 캠 찾기용 얼굴 검출 모델 받는 중… (처음 한 번)")
                urllib.request.urlretrieve(YUNET_URL, p + ".part")
                os.replace(p + ".part", p)
            self.yunet = cv2.FaceDetectorYN.create(p, "", (320, 320), 0.6, 0.3, 50)
        except Exception:
            self.yunet = None
        if self.yunet is None:
            for cand in (getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml",
                         os.path.join(model_dir, "haarcascade_frontalface_default.xml")):
                if cand and os.path.exists(cand):
                    c = cv2.CascadeClassifier(cand)
                    if not c.empty():
                        self.haar = c
                        break

    @property
    def name(self) -> str:
        return "yunet" if self.yunet else "haar" if self.haar else "mediapipe" if self.mp else "none"

    def detect(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
        found = self._detect_primary(rgb)
        if not found and self.mp is not None and (self.yunet is not None or self.haar is not None):
            from .analyze import find_face_in_frame
            b = find_face_in_frame(self.mp, rgb)
            found = [b] if b else []
        return found

    def _detect_primary(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
        h, w = rgb.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if faces is None:
                return []
            return [(float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])) for f in faces]
        if self.haar is not None:
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            fs = self.haar.detectMultiScale(g, 1.08, 5, minSize=(max(18, w // 80), max(18, w // 80)))
            # Haar 박스는 이마~턱 중심이라 살짝 넓혀서 랜드마크 박스와 비슷하게
            return [(x - 0.05 * s, y - 0.05 * s, x + 1.05 * s, y + 1.15 * s) for x, y, s, _ in fs]
        if self.mp is not None:
            from .analyze import find_face_in_frame
            b = find_face_in_frame(self.mp, rgb)
            return [b] if b else []
        return []


def _persistent_face(dets: list[list[tuple]], n_frames: int):
    """프레임 여러 장에서 같은 자리에 반복해서 나오는 얼굴 묶음 찾기."""
    clusters: list[dict] = []
    for fi, boxes in enumerate(dets):
        for b in boxes:
            cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0] + b[3] - b[1]) / 2
            for c in clusters:
                if (abs(cx - c["cx"]) < 0.5 * c["s"] and abs(cy - c["cy"]) < 0.5 * c["s"]
                        and 0.6 < s / c["s"] < 1.6):
                    c["boxes"].append(b)
                    c["frames"].add(fi)
                    break
            else:
                clusters.append({"cx": cx, "cy": cy, "s": s, "boxes": [b], "frames": {fi}})
    if not clusters:
        return None, 0.0
    best = max(clusters, key=lambda c: (len(c["frames"]), c["s"]))
    support = len(best["frames"]) / max(1, n_frames)
    if len(best["frames"]) < min(2, n_frames) or support < 0.3:
        return None, support
    return tuple(np.median(np.array(best["boxes"]), axis=0)), support


def _border(score_fn, cands: list[int]) -> tuple[int | None, float]:
    best, best_s = None, 0.0
    for c in cands:
        s = score_fn(c)
        if s > best_s:
            best, best_s = c, s
    return best, best_s


def find_cam(frames: list[np.ndarray], finder: FaceFinder, ex: float = 3.4, ey: float = 3.2,
             debug: dict | None = None):
    """frames: 같은 장면 구간에서 뽑은 RGB 프레임들 (같은 크기).
    반환: (x, y, w, h) 또는 None(=캠이 화면 대부분이라 전체 사용)."""
    if not frames:
        return None
    H, W = frames[0].shape[:2]
    dets = [finder.detect(f) for f in frames]
    face, support = _persistent_face(dets, len(frames))
    if debug is not None:
        debug.update(detector=finder.name, detections=dets, face=face, support=support)
    if face is None:
        return "notfound"
    fx0, fy0, fx1, fy1 = face
    fw, fh = fx1 - fx0, fy1 - fy0
    if fw > 0.22 * W:            # 얼굴이 화면의 큰 부분 = 캠 풀화면(저챗 등)
        return None

    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames])
    tstd = grays.std(axis=0)                                  # 시간에 따라 얼마나 변하나
    gx = np.median(np.abs(np.stack([cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) for g in grays])), axis=0)
    gy = np.median(np.abs(np.stack([cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) for g in grays])), axis=0)

    ys0, ys1 = int(max(0, fy0 - 0.1 * fh)), int(min(H, fy1 + 0.5 * fh))
    xs0, xs1 = int(max(0, fx0 - 0.3 * fw)), int(min(W, fx1 + 0.3 * fw))
    pad = 3
    many_frames = len(frames) >= 3

    def edge_thr(a):
        return max(12.0, 3.0 * float(np.median(a)) if a.size else 12.0)

    thr_x = edge_thr(gx[ys0:ys1, :])
    thr_y = edge_thr(gy[:, xs0:xs1])

    def v_score(x, outside_left: bool):
        if x - pad - 4 < 0 or x + pad + 4 >= W:
            return 0.0
        col = gx[ys0:ys1, x - 1:x + 2].max(axis=1)
        frac = float((col > thr_x).mean())
        L = tstd[ys0:ys1, x - pad - 4:x - pad].mean()
        R = tstd[ys0:ys1, x + pad:x + pad + 4].mean()
        out, inn = (L, R) if outside_left else (R, L)
        contrast = max(0.0, (out - inn) / (out + inn + 1.0)) if many_frames else 0.5
        return frac * contrast

    def h_score(y, outside_top: bool):
        if y - pad - 4 < 0 or y + pad + 4 >= H:
            return 0.0
        row = gy[y - 1:y + 2, xs0:xs1].max(axis=0)
        frac = float((row > thr_y).mean())
        T = tstd[y - pad - 4:y - pad, xs0:xs1].mean()
        B = tstd[y + pad:y + pad + 4, xs0:xs1].mean()
        out, inn = (T, B) if outside_top else (B, T)
        contrast = max(0.0, (out - inn) / (out + inn + 1.0)) if many_frames else 0.5
        return frac * contrast

    MIN_S = 0.18
    L, ls = _border(lambda x: v_score(x, True), list(range(int(max(0, fx0 - 5 * fw)), int(fx0 - 0.15 * fw))))
    R, rs = _border(lambda x: v_score(x, False), list(range(int(fx1 + 0.15 * fw), int(min(W, fx1 + 5 * fw)))))
    T, ts = _border(lambda y: h_score(y, True), list(range(int(max(0, fy0 - 3 * fh)), int(fy0 - 0.15 * fh))))
    B, bs = _border(lambda y: h_score(y, False), list(range(int(fy1 + 0.15 * fh), int(min(H, fy1 + 5 * fh)))))

    cx = (fx0 + fx1) / 2
    cy = (fy0 + fy1) / 2 + 0.35 * fh
    hw, hh = fw * ex / 2, fh * ey / 2
    # 경계를 못 찾은 변: 얼굴 기준 여유, 화면 끝에 가까우면 화면 끝까지
    def pick(found, score, fallback, edge, near):
        if found is not None and score >= MIN_S:
            return found, True
        return (edge if abs(fallback - edge) < near else fallback), False

    x0, kL = pick(L, ls, cx - hw, 0, 0.6 * fw)
    x1, kR = pick(R, rs, cx + hw, W, 0.6 * fw)
    y0, kT = pick(T, ts, cy - hh, 0, 0.6 * fh)
    y1, kB = pick(B, bs, cy + hh, H, 0.6 * fh)
    x0, y0 = int(np.clip(x0, 0, W - 2)), int(np.clip(y0, 0, H - 2))
    x1, y1 = int(np.clip(x1, x0 + 2, W)), int(np.clip(y1, y0 + 2, H))
    if debug is not None:
        debug.update(borders={"left": (L, round(ls, 3)), "right": (R, round(rs, 3)),
                              "top": (T, round(ts, 3)), "bottom": (B, round(bs, 3))},
                     snapped={"left": kL, "right": kR, "top": kT, "bottom": kB},
                     kind="사각형 캠" if sum((kL, kR, kT, kB)) >= 3 else "누끼/테두리 없는 캠")
    w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    if w * h > 0.6 * W * H:
        return None
    return x0, y0, w, h
