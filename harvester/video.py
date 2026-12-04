"""ffmpeg 기반 영상/오디오 입출력 도우미."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator

import numpy as np


FFMPEG = "ffmpeg"
FFPROBE: str | None = "ffprobe"
HWACCEL = True   # 그래픽카드로 영상 디코딩 (없으면 ffmpeg가 알아서 CPU로)


def require_ffmpeg() -> None:
    """시스템 ffmpeg가 있으면 그걸, 없으면 pip로 설치된 imageio-ffmpeg 내장 ffmpeg를 사용 (따로 설치 불필요)."""
    global FFMPEG, FFPROBE
    if shutil.which("ffmpeg"):
        FFMPEG = shutil.which("ffmpeg")
    else:
        try:
            import imageio_ffmpeg
            FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            raise SystemExit("ffmpeg를 찾을 수 없어요:  pip install imageio-ffmpeg")
    FFPROBE = shutil.which("ffprobe")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float


def _probe_ffmpeg(path: str) -> VideoInfo:
    """ffprobe 없이 ffmpeg -i 출력에서 해상도·fps·길이 읽기."""
    import re
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    d = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    v = re.search(r"Stream.*Video:.*?(\d{2,5})x(\d{2,5})", err)
    f = re.search(r"([\d.]+)\s*fps", err)
    if not (d and v):
        raise SystemExit(f"영상 정보를 읽지 못했어요: {path}")
    dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3))
    return VideoInfo(int(v.group(1)), int(v.group(2)), float(f.group(1)) if f else 30.0, dur)


def probe(path: str) -> VideoInfo:
    if not FFPROBE:
        return _probe_ffmpeg(path)
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:format=duration",
         "-of", "json", path],
        capture_output=True, text=True, check=True,
    ).stdout
    j = json.loads(out)
    s = j["streams"][0]

    def _rate(r: str) -> float:
        try:
            a, b = r.split("/")
            return float(a) / float(b) if float(b) else 0.0
        except Exception:
            return 0.0

    fps = _rate(s.get("avg_frame_rate", "0/0")) or _rate(s.get("r_frame_rate", "0/0")) or 30.0
    return VideoInfo(int(s["width"]), int(s["height"]), fps, float(j["format"]["duration"]))


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def crop_filter(roi: tuple[int, int, int, int] | None) -> str:
    if roi is None:
        return ""
    x, y, w, h = roi
    return f"crop={w}:{h}:{x}:{y},"


def _is_url(path: str) -> bool:
    return path.startswith(("http://", "https://"))


def iter_frames(path: str, fps: float, start: float, end: float,
                roi: tuple[int, int, int, int] | None, out_w: int,
                src: VideoInfo, headers: str | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """[start, end) 구간을 fps로 샘플링해 (시간, RGB 배열)을 내보냄. roi가 있으면 그 영역만 잘라서 축소.
    path 가 주소(URL)면 그 부분만 받아서 읽음 (headers: 주소에 필요한 HTTP 헤더)."""
    rw, rh = (roi[2], roi[3]) if roi else (src.width, src.height)
    out_w = _even(min(out_w, rw))
    out_h = _even(rh * out_w / rw)
    vf = f"{crop_filter(roi)}fps={fps},scale={out_w}:{out_h}"
    url = _is_url(path)
    hw = ["-hwaccel", "auto"] if (HWACCEL and not url) else []
    net = (["-headers", headers] if headers else []) + (
        ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5", "-rw_timeout", "30000000"]
        if url else [])
    if url:
        # 스트리밍(HLS 등)은 '조각' 단위로만 이동돼서 시각이 몇 초씩 어긋남 → 원래 시각표(copyts)로 정확히 잘라냄
        s0 = _url_start(path, headers)
        a, b = s0 + start, s0 + end
        vf = (f"trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS,"
              f"{crop_filter(roi)}fps={fps},scale={out_w}:{out_h}")
        cmd = [FFMPEG, "-v", "error", *net, "-ss", f"{max(0.0, start - 3):.3f}", "-copyts", "-i", path,
               "-an", "-vf", vf, "-frames:v", str(int((end - start) * fps) + 1),
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    else:
        cmd = [FFMPEG, "-v", "error", *hw, *net, "-ss", f"{start:.3f}", "-i", path,
               "-t", f"{max(0.0, end - start):.3f}", "-an", "-vf", vf,
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)
    n = out_w * out_h * 3
    i = 0
    if HWACCEL and not url and not _hw_ok(path):
        globals()["HWACCEL"] = False
        yield from iter_frames(path, fps, start, end, roi, out_w, src, headers)
        return
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield start + i / fps, np.frombuffer(buf, np.uint8).reshape(out_h, out_w, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


_URL_START: dict = {}


def url_info(path: str, headers: str | None) -> dict:
    """스트림 주소를 ffmpeg로 열어봄: 열리는지, 첫 시각(start), 가장 큰 영상 높이."""
    if path in _URL_START:
        return _URL_START[path]
    import re
    cmd = [FFMPEG, "-hide_banner", *(["-headers", headers] if headers else []), "-i", path]
    try:
        err = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=60).stderr
    except subprocess.TimeoutExpired:
        err = ""
    m = re.search(r"start:\s*(-?[\d.]+)", err)
    hs = [int(h) for line in err.splitlines() if "Video:" in line
          for _w, h in re.findall(r"\b(\d{3,5})x(\d{3,5})\b", line)]
    _URL_START[path] = {"ok": bool(hs), "start": float(m.group(1)) if m else 0.0,
                        "height": max(hs) if hs else 0, "log": err[-300:]}
    return _URL_START[path]


def _url_start(path: str, headers: str | None) -> float:
    """스트림의 첫 시각(start). 내려받은 mp4 는 이 시각을 0초로 맞춰 저장돼 있어서 그만큼 더해줘야 같은 장면."""
    return url_info(path, headers)["start"]


_HW_CHECKED: dict = {}


def _hw_ok(path: str) -> bool:
    """하드웨어 디코딩이 이 영상에서 문제없이 되는지 한 번만 확인."""
    if path in _HW_CHECKED:
        return _HW_CHECKED[path]
    r = subprocess.run([FFMPEG, "-v", "error", "-hwaccel", "auto", "-i", path, "-frames:v", "3",
                        "-f", "null", "-"], capture_output=True)
    _HW_CHECKED[path] = r.returncode == 0
    return _HW_CHECKED[path]


def grab_frame(path: str, t: float, scale_w: int | None = None) -> np.ndarray | None:
    """t초의 프레임 1장 (원본 해상도, scale_w가 있으면 축소)."""
    vf = ["-vf", f"scale={scale_w}:-2"] if scale_w else []
    cmd = [FFMPEG, "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", path,
           "-frames:v", "1", *vf, "-f", "image2pipe", "-vcodec", "png", "-"]
    data = subprocess.run(cmd, capture_output=True).stdout
    if not data:
        return None
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def grab_burst(path: str, t0: float, dur: float, fps: float, src: VideoInfo,
               headers: str | None = None) -> list[tuple[float, np.ndarray]]:
    """t0부터 dur초를 원본 해상도로 fps장씩 (베스트 프레임 재선정용)."""
    return list(iter_frames(path, fps, max(0.0, t0), t0 + dur, None, src.width, src, headers))


def audio_loudness(path: str, hop: float = 0.25, sr: int = 8000, start: float = 0.0,
                   end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """hop초 단위 RMS 음량(dB). 긴 VOD도 메모리 적게 쓰도록 스트리밍으로 계산. 시간은 파일 기준."""
    rng = ["-ss", f"{start:.3f}"] if start else []
    dur = ["-t", f"{end - start:.3f}"] if end else []
    cmd = [FFMPEG, "-v", "error", *rng, "-i", path, *dur, "-vn", "-ac", "1", "-ar", str(sr),
           "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 6)
    hop_n = int(sr * hop)
    chunk = hop_n * 400
    vals: list[np.ndarray] = []
    rest = np.zeros(0, np.float32)
    while True:
        buf = proc.stdout.read(chunk * 2)
        if not buf:
            break
        a = np.concatenate([rest, np.frombuffer(buf, np.int16).astype(np.float32) / 32768.0])
        k = len(a) // hop_n
        if k:
            blk = a[: k * hop_n].reshape(k, hop_n)
            vals.append(np.sqrt((blk ** 2).mean(axis=1) + 1e-10))
        rest = a[k * hop_n:]
    proc.wait()
    if not vals:
        return np.zeros(0), np.zeros(0)
    rms = np.concatenate(vals)
    db = 20 * np.log10(rms + 1e-6)
    t = start + (np.arange(len(db)) + 0.5) * hop
    return t, db
