"""얼굴(blendshape 52개, 고개 각도) + 손(제스처, 커스텀 손동작) 특징 추출, 페이스캠 위치 탐지."""
from __future__ import annotations

import math

import numpy as np

CANNED = ["Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou"]
CUSTOM = ["hand_on_face", "head_grab", "both_hands_up", "finger_heart", "two_hand_heart"]
GESTURE_COLS = [f"g_{n}" for n in CANNED + CUSTOM]


def _ramp(x: float, lo: float, hi: float) -> float:
    if hi == lo:
        return float(x >= hi)
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _euler(m: np.ndarray) -> tuple[float, float, float]:
    r = np.asarray(m)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], sy))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


def custom_gestures(hands_px: list[np.ndarray], face_box: tuple | None) -> dict[str, float]:
    """hands_px: 손마다 (21,2) 픽셀 좌표.  face_box: (x0,y0,x1,y1) 픽셀 또는 None."""
    out = {k: 0.0 for k in CUSTOM}
    if not hands_px:
        return out

    def hand_size(h):
        return max(1.0, _dist(h[0], h[9]))

    # 손가락 하트 (한 손): 엄지·검지 끝이 맞닿고, 중지·약지·새끼는 접힘
    for h in hands_px:
        hs = hand_size(h)
        touch = _ramp(_dist(h[4], h[8]) / hs, 0.45, 0.15)
        curled = min(_ramp(_dist(h[t], h[0]) / max(1.0, _dist(h[p], h[0])), 1.15, 0.95)
                     for t, p in ((12, 10), (16, 14), (20, 18)))
        index_out = _ramp(_dist(h[8], h[0]) / max(1.0, _dist(h[5], h[0])), 1.0, 1.3)
        out["finger_heart"] = max(out["finger_heart"], min(touch, curled, index_out))

    if len(hands_px) >= 2:
        a, b = hands_px[0], hands_px[1]
        hs = (hand_size(a) + hand_size(b)) / 2
        idx = _ramp(_dist(a[8], b[8]) / hs, 0.6, 0.25)
        thb = _ramp(_dist(a[4], b[4]) / hs, 0.6, 0.25)
        gap = _ramp(((a[4][1] + b[4][1]) / 2 - (a[8][1] + b[8][1]) / 2) / hs, 0.3, 0.8)
        out["two_hand_heart"] = min(idx, thb, gap)

    if face_box is None:
        return out
    x0, y0, x1, y1 = face_box
    fw, fh = x1 - x0, y1 - y0
    on_face = []
    for h in hands_px:
        # 얼굴가리기: 손 랜드마크가 얼굴 박스(10% 확장) 안에 얼마나 들어와 있나
        ex0, ex1 = x0 - 0.1 * fw, x1 + 0.1 * fw
        ey0, ey1 = y0 + 0.1 * fh, y1 + 0.15 * fh
        inside = np.mean([(ex0 <= p[0] <= ex1) and (ey0 <= p[1] <= ey1) for p in h])
        on_face.append(inside)
        out["hand_on_face"] = max(out["hand_on_face"], _ramp(inside, 0.25, 0.6))
        # 머리감싸기: 손이 이마 위~정수리 쪽에
        cx0, cx1 = x0 - 0.5 * fw, x1 + 0.5 * fw
        cy0, cy1 = y0 - 1.2 * fh, y0 + 0.2 * fh
        crown = np.mean([(cx0 <= p[0] <= cx1) and (cy0 <= p[1] <= cy1) for p in h])
        out["head_grab"] = max(out["head_grab"], _ramp(crown, 0.3, 0.7))
    if len(hands_px) >= 2:
        # 만세: 두 손목이 모두 턱보다 위, 얼굴을 가리고 있지는 않음
        up = min(_ramp((y1 - h[0][1]) / fh, 0.0, 0.6) for h in hands_px[:2])
        not_face = _ramp(max(on_face[:2]), 0.4, 0.2)
        out["both_hands_up"] = min(up, not_face)
    return out


class Analyzer:
    """MediaPipe FaceLandmarker + GestureRecognizer 묶음."""

    def __init__(self, models: dict[str, str], video_mode: bool):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self.mp = mp
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        self.video_mode = video_mode
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=models["face_landmarker.task"]),
            running_mode=mode, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.hands = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
            base_options=mpp.BaseOptions(model_asset_path=models["gesture_recognizer.task"]),
            running_mode=mode, num_hands=2,
            min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45))
        self._last_ts = -1

    def close(self):
        self.face.close()
        self.hands.close()

    def _img(self, rgb: np.ndarray):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def face_box(self, rgb: np.ndarray) -> tuple[float, float, float, float] | None:
        """IMAGE 모드 전용: 얼굴 박스(픽셀)만."""
        res = self.face.detect(self._img(rgb))
        if not res.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        xs = [p.x * w for p in res.face_landmarks[0]]
        ys = [p.y * h for p in res.face_landmarks[0]]
        return min(xs), min(ys), max(xs), max(ys)

    def process(self, rgb: np.ndarray, ts_ms: int | None = None) -> dict:
        h, w = rgb.shape[:2]
        img = self._img(rgb)
        if self.video_mode:
            ts_ms = max(int(ts_ms), self._last_ts + 1)
            self._last_ts = ts_ms
            fr = self.face.detect_for_video(img, ts_ms)
            hr = self.hands.recognize_for_video(img, ts_ms)
        else:
            fr = self.face.detect(img)
            hr = self.hands.recognize(img)

        row: dict = {"face": 0, "n_hands": 0}
        face_box = None
        if fr.face_landmarks:
            lm = fr.face_landmarks[0]
            xs = np.array([p.x for p in lm]) * w
            ys = np.array([p.y for p in lm]) * h
            face_box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            row.update(face=1, fx0=face_box[0] / w, fy0=face_box[1] / h,
                       fx1=face_box[2] / w, fy1=face_box[3] / h)
            if fr.face_blendshapes:
                for c in fr.face_blendshapes[0]:
                    row[f"bs_{c.category_name}"] = float(c.score)
            if fr.facial_transformation_matrixes:
                row["yaw"], row["pitch"], row["roll"] = _euler(fr.facial_transformation_matrixes[0])

        hands_px = []
        row["hand_area"] = 0.0
        for g in GESTURE_COLS:
            row[g] = 0.0
        if hr.hand_landmarks:
            row["n_hands"] = len(hr.hand_landmarks)
            for i, hl in enumerate(hr.hand_landmarks):
                pts = np.array([[p.x * w, p.y * h] for p in hl])
                hands_px.append(pts)
                # 손이 화면에서 차지하는 크기 (카메라 쪽으로 손을 크게 뻗을수록 큼)
                span = pts.max(axis=0) - pts.min(axis=0)
                row["hand_area"] = max(row["hand_area"], float(span[0] * span[1]) / (w * h))
                if hr.gestures and i < len(hr.gestures) and hr.gestures[i]:
                    top = hr.gestures[i][0]
                    if top.category_name in CANNED:
                        k = f"g_{top.category_name}"
                        row[k] = max(row[k], float(top.score))
        for k, v in custom_gestures(hands_px, face_box).items():
            row[f"g_{k}"] = v
        return row


# ── 페이스캠 위치 찾기 ───────────────────────────────────────

def _tiles(w: int, h: int, n: int, overlap: float = 0.25):
    tw, th = w / n * (1 + overlap), h / n * (1 + overlap)
    for iy in range(n):
        for ix in range(n):
            x0 = min(w - tw, ix * w / n - (tw - w / n) / 2)
            y0 = min(h - th, iy * h / n - (th - h / n) / 2)
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            yield x0, y0, int(min(w, x0 + tw)), int(min(h, y0 + th))


def find_face_in_frame(an: Analyzer, rgb: np.ndarray) -> tuple | None:
    """작은 페이스캠(게임 방송 구석)도 잡도록 전체 → 2x2 → 3x3 타일 순으로 탐색."""
    h, w = rgb.shape[:2]
    box = an.face_box(rgb)
    if box:
        return box
    for n in (2, 3, 4):
        found = []
        for x0, y0, x1, y1 in _tiles(w, h, n):
            b = an.face_box(rgb[y0:y1, x0:x1])
            if b:
                found.append((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0))
        if found:
            return max(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return None


def roi_from_boxes(boxes: list[tuple], W: int, H: int, ex: float, ey: float) -> tuple | None:
    """얼굴 박스들의 중앙값으로 캠 영역(손 포함 여유) 계산. 화면 대부분이면 None(=전체 화면)."""
    if not boxes:
        return None
    b = np.median(np.array(boxes), axis=0)
    fw, fh = b[2] - b[0], b[3] - b[1]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2 + 0.35 * fh
    rw, rh = min(W, fw * ex), min(H, fh * ey)
    x0 = int(np.clip(cx - rw / 2, 0, W - rw))
    y0 = int(np.clip(cy - rh / 2, 0, H - rh))
    rw, rh = int(rw) // 2 * 2, int(rh) // 2 * 2
    if rw * rh > 0.6 * W * H:
        return None
    return x0, y0, rw, rh
