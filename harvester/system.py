"""오래 걸리는 작업 중 컴퓨터를 안정적으로: 절전 막기 + 분석은 낮은 우선순위로."""
from __future__ import annotations

import contextlib
import os
import sys


def lower_priority() -> None:
    """이 프로세스(와 여기서 띄우는 ffmpeg)를 '낮은 우선순위'로 → 화면·다른 프로그램이 먼저."""
    try:
        if sys.platform == "win32":
            import ctypes
            BELOW_NORMAL = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)
        else:
            os.nice(5)
    except Exception:
        pass


@contextlib.contextmanager
def keep_awake():
    """작업하는 동안 Windows가 절전 모드로 들어가지 않게 (화면은 꺼져도 됨)."""
    on = False
    try:
        if sys.platform == "win32":
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            on = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        on = False
    try:
        yield on
    finally:
        if on:
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass
