"""모델 파일 준비 + 치지직 VOD 다운로드."""
from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np

MODEL_URLS = {
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "gesture_recognizer.task":
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
}


def ensure_models(model_dir: str) -> dict[str, str]:
    os.makedirs(model_dir, exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        p = os.path.join(model_dir, name)
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            print(f"[모델] {name} 받는 중… (처음 한 번)")
            tmp = p + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, p)
        paths[name] = p
    paths["_dir"] = model_dir
    return paths


def safe_name(s: str, limit: int = 60) -> str:
    """파일/폴더 이름으로 안전한 문자만 남김 (한글·영문·숫자·공백·_-.)."""
    s = re.sub(r"[^\w\s.\-]", "", s, flags=re.UNICODE).strip()
    s = re.sub(r"\s+", " ", s)
    return (s or "untitled")[:limit].rstrip(" .")


class DownloadWatcher:
    """다운로드 폴더 용량이 늘어나는 걸 1초마다 보여줌 (yt-dlp/ffmpeg가 조용히 받는 동안에도 진행 확인용)."""

    def __init__(self, folder: str, label: str):
        import threading
        import time
        self.folder, self.label = folder, label
        self.t0 = time.time()
        self.base = self._size()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _size(self) -> int:
        total = 0
        for fn in os.listdir(self.folder):
            try:
                total += os.path.getsize(os.path.join(self.folder, fn))
            except OSError:
                pass
        return total

    def _run(self):
        import sys
        import time
        last = self.base
        while not self._stop.wait(1.0):
            now = self._size()
            mb = max(0, now - self.base) / 1e6
            speed = max(0, now - last) / 1e6
            last = now
            el = int(time.time() - self.t0)
            sys.stdout.write(f"\r   {self.label}  {mb:8.1f} MB 받음  {speed:5.1f} MB/s  경과 {el // 60:02d}:{el % 60:02d}   ")
            sys.stdout.flush()

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=2)
        print()


def pick_test_ranges(duration: float, n: int, seg_sec: float) -> list[tuple[float, float]]:
    """긴 방송에서 앞·중간·뒤를 고르게 n구간 (오프닝/엔딩 5%는 건너뜀)."""
    if duration <= n * seg_sec * 1.5:
        return [(0.0, duration)]
    a, b = duration * 0.05, duration * 0.95
    centers = np.linspace(a + seg_sec / 2, b - seg_sec / 2, n)
    return [(float(c - seg_sec / 2), float(c + seg_sec / 2)) for c in centers]


def _segments_for_file(path: str, ranges) -> list[dict]:
    from .video import probe
    dur = probe(path).duration
    rs = ranges(dur) if ranges else None
    if not rs:
        return [{"file": path, "offset": 0.0, "start": 0.0, "end": dur}]
    return [{"file": path, "offset": 0.0, "start": max(0.0, s), "end": min(dur, e)} for s, e in rs]


def fetch(source: str, cache_root: str, cookies_browser: str | None = None,
          max_height: int = 1080, ranges=None) -> tuple[list[dict], dict]:
    """URL이면 yt-dlp로 받고, 로컬 파일이면 그대로 사용.
    ranges: (영상길이) -> [(시작초, 끝초), ...] 함수. 주면 그 구간만 받아서 분석 (URL이면 구간만 다운로드).
    반환: (분석 구간 목록, 메타). 구간 = {file, offset(방송 기준 시각 = 파일 0초), start, end(파일 기준)}"""
    if os.path.exists(source):
        path = os.path.abspath(source)
        stem = os.path.splitext(os.path.basename(source))[0]
        meta = {"id": safe_name(stem, 40), "title": stem, "channel": None, "url": None, "source": path}
        return _segments_for_file(path, ranges), meta

    import yt_dlp

    dl_dir = os.path.join(cache_root, "_downloads")
    os.makedirs(dl_dir, exist_ok=True)
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,          # 진행 표시는 DownloadWatcher가 담당
        "format": f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": os.path.join(dl_dir, "%(id)s.%(ext)s"),
        "concurrent_fragment_downloads": 8,
        "ffmpeg_location": _ffmpeg_path(),
    }
    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)

    print("[정보] VOD 정보 가져오는 중…")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=False)
    vid = str(info.get("id"))
    meta = {
        "id": safe_name(vid, 40),
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "url": info.get("webpage_url") or source,
        "upload_date": info.get("upload_date") or info.get("timestamp"),
        "duration": info.get("duration"),
    }
    rs = ranges(float(info["duration"])) if (ranges and info.get("duration")) else None

    segments = None
    full_mp4 = os.path.join(dl_dir, f"{vid}.mp4")
    if rs and not os.path.exists(full_mp4):
        # 구간만 받기 (전체 몇 GB를 받지 않아도 됨)
        from yt_dlp.utils import download_range_func
        sec_opts = dict(opts,
                        outtmpl=os.path.join(dl_dir, "%(id)s_%(section_start)d-%(section_end)d.%(ext)s"),
                        download_ranges=download_range_func(None, rs),
                        force_keyframes_at_cuts=False)  # 재인코딩 없이 그대로 잘라 받기 (빠름, 시각 ±1~2초)
        print(f"[다운로드] {meta['title']}  — {len(rs)}개 구간만: "
              + ", ".join(f"{_hms(s)}~{_hms(e)}" for s, e in rs))
        try:
            with DownloadWatcher(dl_dir, "구간 다운로드 중"), yt_dlp.YoutubeDL(sec_opts) as ydl:
                res = ydl.process_ie_result(info, download=True)
            segments = []
            for d in res.get("requested_downloads") or []:
                fp = d.get("filepath") or d.get("_filename")
                if fp and os.path.exists(fp):
                    segments.append({"file": os.path.abspath(fp), "offset": float(d.get("section_start") or 0),
                                     "start": 0.0, "end": None})
            segments.sort(key=lambda g: g["offset"])
            if not segments:
                raise RuntimeError("구간 파일이 만들어지지 않음")
        except Exception as e:  # 구간 다운로드가 안 되는 VOD면 전체를 받아서 구간만 분석
            print(f"  구간 다운로드 실패({e}) → 전체를 받은 뒤 구간만 분석할게요")
            segments = None

    if segments is None:
        if not os.path.exists(full_mp4):
            dur = info.get("duration")
            print(f"[다운로드] {meta['title']}  (전체"
                  + (f", 방송 {_hms(dur)} 분량 — 1080p 기준 대략 시간당 1~2GB" if dur else "") + ")")
            with DownloadWatcher(dl_dir, "다운로드 중"), yt_dlp.YoutubeDL(opts) as ydl:
                res = ydl.process_ie_result(info, download=True)
            fp = (res.get("requested_downloads") or [{}])[0].get("filepath")
            if fp and os.path.abspath(fp) != os.path.abspath(full_mp4) and os.path.exists(fp):
                full_mp4 = fp
        segments = _segments_for_file(os.path.abspath(full_mp4), (lambda d: rs) if rs else ranges)
    else:
        from .video import probe
        for g in segments:
            g["end"] = probe(g["file"]).duration

    meta["source"] = segments[0]["file"]
    with open(os.path.join(dl_dir, f"{meta['id']}.json"), "w", encoding="utf-8") as f:
        json.dump({**meta, "segments": segments}, f, ensure_ascii=False, indent=2)
    return segments, meta


def _ffmpeg_path() -> str:
    from . import video
    video.require_ffmpeg()
    return video.FFMPEG


def _hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
