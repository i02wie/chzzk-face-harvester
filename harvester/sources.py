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


def _ffmpeg_section(info: dict, start: float, end: float, out: str, label: str) -> bool:
    """치지직 스트림에서 [start, end] 구간만 ffmpeg로 바로 받기 (재인코딩 없음, % 진행 표시)."""
    import subprocess
    from tqdm import tqdm
    from . import video
    video.require_ffmpeg()
    fmts = info.get("requested_formats") or [info]
    if not all(f.get("url") for f in fmts):
        return False
    cmd = [video.FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1"]
    for f in fmts:
        hdr = "".join(f"{k}: {v}\r\n" for k, v in (f.get("http_headers") or {}).items())
        if hdr:
            cmd += ["-headers", hdr]
        cmd += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", f["url"]]
    if len(fmts) >= 2:
        cmd += ["-map", "0:v:0", "-map", "1:a:0?"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?"]
    tmp = out + ".part"
    cmd += ["-c", "copy", "-f", "mp4", tmp]
    dur = end - start
    bar = tqdm(total=round(dur), unit="초", desc=label, dynamic_ncols=True,
               bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt}초 [경과 {elapsed}, 남은 {remaining}]")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    for line in proc.stdout:
        if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
            try:
                sec = int(line.split("=", 1)[1]) / 1e6
            except ValueError:
                continue
            bar.n = round(min(dur, max(0.0, sec)))
            bar.refresh()
    proc.wait()
    err = proc.stderr.read()
    if proc.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 10000:
        bar.n = round(dur)
        bar.close()
        os.replace(tmp, out)
        return True
    bar.close()
    if os.path.exists(tmp):
        os.remove(tmp)
    print(f"  (ffmpeg 직접 받기 실패: {err.strip()[:200]})")
    return False


class _HookBar:
    """yt-dlp 다운로드 진행률(%)을 막대로 표시.
    조각 여러 개를 동시에 받을 때 여러 스레드가 한꺼번에 부르므로 잠금으로 보호하고,
    막대 표시에서 문제가 나도 다운로드는 절대 멈추지 않게 함."""

    def __init__(self):
        import threading
        self.bar = None
        self.name = None
        self.lock = threading.Lock()

    def __call__(self, d):
        try:
            with self.lock:
                self._update(d)
        except Exception:
            pass                                   # 진행 표시 오류는 무시 (다운로드는 계속)

    def close(self):
        with self.lock:
            if self.bar is not None:
                try:
                    self.bar.close()
                except Exception:
                    pass
            self.bar, self.name = None, None

    def _update(self, d):
        from tqdm import tqdm
        st = d.get("status")
        if st == "downloading":
            name = d.get("filename")
            if self.bar is None or name != self.name:
                if self.bar is not None:
                    self.bar.close()
                self.name = name
                kind = "영상" if (d.get("info_dict") or {}).get("vcodec", "none") != "none" else "소리"
                self.bar = tqdm(total=100, desc=f"다운로드({kind})", dynamic_ncols=True,
                                bar_format="{desc}: {percentage:3.0f}% |{bar}| {postfix} [경과 {elapsed}, 남은 {remaining}]")
            fc, fi = d.get("fragment_count"), d.get("fragment_index")
            tot = d.get("total_bytes") or d.get("total_bytes_estimate")
            pct = (fi / fc * 100) if fc and fi else (d.get("downloaded_bytes", 0) / tot * 100 if tot else 0)
            self.bar.n = min(100.0, round(pct, 1))
            got = (d.get("downloaded_bytes") or 0) / 1e9
            spd = (d.get("speed") or 0) / 1e6
            self.bar.set_postfix_str(f"{got:.2f}GB {spd:.1f}MB/s", refresh=False)
            self.bar.refresh()
        elif st == "finished" and self.bar is not None and d.get("filename") in (None, self.name):
            self.bar.n = 100
            self.bar.close()
            self.bar, self.name = None, None


def fetch(source: str, cache_root: str, cookies_browser: str | None = None,
          max_height: int | None = None, ranges=None, analysis_height: int | None = None) -> tuple[list[dict], dict]:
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
        # 기본: 올라와 있는 가장 높은 화질 (치지직 다시보기는 보통 1080p)
        "format": (f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b" if max_height
                   else "bv*+ba/b"),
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
        h = info.get("height") or max((f.get("height") or 0) for f in (info.get("requested_formats") or [info]))
        print(f"[다운로드] {meta['title']}  — {len(rs)}개 구간만 ({h}p 원본 화질): "
              + ", ".join(f"{_hms(s)}~{_hms(e)}" for s, e in rs))
        segments = []
        for i, (s0, e0) in enumerate(rs, 1):
            out = os.path.join(dl_dir, f"{safe_name(vid, 40)}_{int(s0)}-{int(e0)}.mp4")
            ok = os.path.exists(out) or _ffmpeg_section(info, s0, e0, out, f"구간 {i}/{len(rs)}")
            if not ok:
                segments = None
                break
            segments.append({"file": os.path.abspath(out), "offset": float(s0), "start": 0.0, "end": None})
        if segments is None:
            # 직접 받기가 안 되면 yt-dlp 구간 다운로드로 한 번 더
            from yt_dlp.utils import download_range_func
            sec_opts = dict(opts,
                            outtmpl=os.path.join(dl_dir, "%(id)s_%(section_start)d-%(section_end)d.%(ext)s"),
                            download_ranges=download_range_func(None, rs),
                            force_keyframes_at_cuts=False)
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

    # 빠른 방식: 분석용은 낮은 화질로 받고, 고른 장면만 나중에 원본(최고 화질)에서 바로 가져옴
    best_h = info.get("height") or max((f.get("height") or 0) for f in (info.get("requested_formats") or [info]))
    if (segments is None and analysis_height and not os.path.exists(full_mp4)
            and best_h and int(analysis_height) < best_h):
        ah = int(analysis_height)
        lq_mp4 = os.path.join(dl_dir, f"{vid}_{ah}p.mp4")
        lq_opts = dict(opts, format=f"bv*[height<={ah}]+ba/b[height<={ah}]",
                       outtmpl=os.path.join(dl_dir, f"%(id)s_{ah}p.%(ext)s"))
        if not os.path.exists(lq_mp4):
            dur = info.get("duration")
            need_space(dl_dir, dur, 1.5)                   # 720p ≈ 시간당 1.4GB
            print(f"[다운로드] {meta['title']}  (분석용 {ah}p"
                  + (f", 방송 {_hms(dur)} 분량" if dur else "")
                  + f") — 저장되는 사진은 {best_h}p 원본에서 따로 가져와요")
            hb = _HookBar()
            try:
                with yt_dlp.YoutubeDL(dict(lq_opts, progress_hooks=[hb])) as ydl:
                    lq_info = ydl.extract_info(source, download=False)
                    res = ydl.process_ie_result(lq_info, download=True)
            finally:
                hb.close()
            fp = (res.get("requested_downloads") or [{}])[0].get("filepath")
            if fp and os.path.exists(fp):
                lq_mp4 = fp
        if os.path.exists(lq_mp4):
            meta["hq"] = {"url": meta["url"], "height": best_h, "cookies": cookies_browser}
            segments = _segments_for_file(os.path.abspath(lq_mp4), (lambda d: rs) if rs else ranges)

    if segments is None:
        if not os.path.exists(full_mp4):
            need_space(dl_dir, info.get("duration"), 4.0)  # 1080p ≈ 시간당 3.7GB
            dur = info.get("duration")
            h = info.get("height") or max((f.get("height") or 0) for f in (info.get("requested_formats") or [info]))
            print(f"[다운로드] {meta['title']}  (전체 {h}p 원본 화질"
                  + (f", 방송 {_hms(dur)} 분량" if dur else "") + ")")
            hb = _HookBar()
            try:
                with yt_dlp.YoutubeDL(dict(opts, progress_hooks=[hb])) as ydl:
                    res = ydl.process_ie_result(info, download=True)
            finally:
                hb.close()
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


def need_space(folder: str, dur_sec, gb_per_hour: float) -> None:
    """받기 전에 저장공간 확인. 영상+소리를 따로 받았다가 합치느라 잠깐 두 배 가까이 필요해요."""
    import shutil
    if not dur_sec:
        return
    os.makedirs(folder, exist_ok=True)
    size = float(dur_sec) / 3600 * gb_per_hour
    need = size * 2.0 + 3.0
    free = shutil.disk_usage(folder).free / 1e9
    if free < need:
        raise SystemExit(
            f"저장공간이 부족해요: 남은 공간 {free:.0f}GB, 필요한 공간 약 {need:.0f}GB (영상 약 {size:.0f}GB)\n"
            f"  메뉴 10) 다 쓴 영상 지우기 로 분석이 끝난 영상을 지우거나, 다른 파일을 정리한 뒤 다시 해주세요.\n"
            f"  (공간이 꽉 차면 컴퓨터가 멈출 수 있어서 미리 멈췄어요)")
    if free < need + 10:
        print(f"[안내] 남은 저장공간 {free:.0f}GB — 이번 다운로드에 약 {need:.0f}GB가 잠깐 필요해요")


def hq_source(hq: dict) -> dict:
    """고른 장면을 가져올 원본(최고 화질) 영상 주소. 주소는 시간이 지나면 만료돼서 저장할 때마다 새로 받음."""
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "format": "bv*", "noprogress": True}
    if hq.get("cookies"):
        opts["cookiesfrombrowser"] = (hq["cookies"],)
    last = None
    for _ in range(3):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(hq["url"], download=False)
            f = (info.get("requested_formats") or [info])[0]
            if not f.get("url"):
                raise RuntimeError("영상 주소가 비어 있음")
            hdr = "".join(f"{k}: {v}\r\n" for k, v in (f.get("http_headers") or info.get("http_headers") or {}).items())
            return {"file": f["url"], "headers": hdr or None, "width": int(f.get("width") or 0),
                    "height": int(f.get("height") or 0), "fps_src": float(f.get("fps") or 30.0),
                    "duration": float(info.get("duration") or 0)}
        except Exception as e:  # 잠깐 끊긴 경우 다시
            last = e
    raise RuntimeError(f"원본 화질 영상 주소를 가져오지 못했어요: {last}")


def _ffmpeg_path() -> str:
    from . import video
    video.require_ffmpeg()
    return video.FFMPEG


def _hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
