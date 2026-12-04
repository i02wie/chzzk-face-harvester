"""배경 / 마이크 / 이어폰 지우기.

- comfyui : 실행 중인 ComfyUI에 내 워크플로(API 포맷 JSON)를 넣어 일괄 처리.
            마이크·이어폰 지우기(인페인팅)는 이쪽에서.
- rembg   : ComfyUI 없이 배경만 빠르게 제거 (BiRefNet). 마이크·헤드셋은 사람 일부로 남음.
"""
from __future__ import annotations

import io
import json
import os
import random
import time
import urllib.parse
import urllib.request
import uuid

from tqdm import tqdm

OUT_DIR = "_정리본"


def collect_images(lib: str, only: str | None, use_full: bool) -> list[str]:
    root = os.path.join(lib, "_원본프레임") if use_full else lib
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if not d.startswith("_")]
        for fn in fns:
            if fn.lower().endswith(".png"):
                rel = os.path.relpath(os.path.join(dp, fn), root)
                if only and not rel.replace(os.sep, "/").startswith(only.strip("/")):
                    continue
                out.append(rel)
    return sorted(out)


# ── ComfyUI ──────────────────────────────────────────────────

class Comfy:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.client_id = uuid.uuid4().hex

    def _req(self, path: str, data: bytes | None = None, headers: dict | None = None):
        req = urllib.request.Request(self.url + path, data=data, headers=headers or {})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    def check(self):
        try:
            self._req("/system_stats")
        except Exception as e:
            raise SystemExit(f"ComfyUI({self.url})에 연결할 수 없어요. ComfyUI를 먼저 켜주세요. ({e})")

    def upload(self, path: str) -> str:
        boundary = uuid.uuid4().hex
        name = f"harvest_{uuid.uuid4().hex[:10]}.png"
        with open(path, "rb") as f:
            img = f.read()
        body = io.BytesIO()
        for k, v in (("overwrite", "true"), ("type", "input")):
            body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
                   f"Content-Type: image/png\r\n\r\n".encode())
        body.write(img)
        body.write(f"\r\n--{boundary}--\r\n".encode())
        res = json.loads(self._req("/upload/image", body.getvalue(),
                                   {"Content-Type": f"multipart/form-data; boundary={boundary}"}))
        return f"{res['subfolder']}/{res['name']}" if res.get("subfolder") else res["name"]

    def run(self, workflow: dict) -> dict:
        res = json.loads(self._req("/prompt", json.dumps({"prompt": workflow, "client_id": self.client_id}).encode(),
                                   {"Content-Type": "application/json"}))
        if res.get("node_errors"):
            raise RuntimeError(json.dumps(res["node_errors"], ensure_ascii=False)[:800])
        pid = res["prompt_id"]
        while True:
            h = json.loads(self._req(f"/history/{pid}"))
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", []), ensure_ascii=False)[:800])
                if st.get("completed", True):
                    return h[pid]["outputs"]
            time.sleep(0.5)

    def download(self, img: dict) -> bytes:
        q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                    "type": img.get("type", "output")})
        return self._req(f"/view?{q}")


def _title(node: dict) -> str:
    return str(node.get("_meta", {}).get("title", "")).strip().upper()


def prepare_workflow(wf: dict) -> tuple[str, str | None, str | None]:
    """입력 노드 / 프롬프트 노드 / 출력 노드 id 찾기."""
    if "nodes" in wf and "links" in wf:
        raise SystemExit("워크플로가 일반 저장 형식이에요. ComfyUI 메뉴에서 'Export (API)' 로 저장한 JSON을 써주세요.")
    loads = [k for k, n in wf.items() if n.get("class_type") == "LoadImage"]
    titled = [k for k in loads if _title(wf[k]) == "INPUT"]
    if not loads:
        raise SystemExit("워크플로에 LoadImage 노드가 없어요.")
    inp = (titled or loads)[0]
    prompt = next((k for k, n in wf.items() if _title(n) == "PROMPT"), None)
    out = next((k for k, n in wf.items() if _title(n) == "OUTPUT"), None)
    return inp, prompt, out


def clean_comfyui(lib: str, workflow_path: str, url: str, remove_text: str | None,
                  only: str | None, use_full: bool, overwrite: bool) -> None:
    with open(workflow_path, encoding="utf-8") as f:
        base_wf = json.load(f)
    inp, prompt_node, out_node = prepare_workflow(base_wf)
    cz = Comfy(url)
    cz.check()
    src_root = os.path.join(lib, "_원본프레임") if use_full else lib
    files = collect_images(lib, only, use_full)
    print(f"[ComfyUI] {len(files)}장 처리")
    fails = 0
    for rel in tqdm(files, desc="ComfyUI", dynamic_ncols=True):
        dst = os.path.join(lib, OUT_DIR, rel)
        if os.path.exists(dst) and not overwrite:
            continue
        wf = json.loads(json.dumps(base_wf))
        wf[inp]["inputs"]["image"] = cz.upload(os.path.join(src_root, rel))
        if prompt_node and remove_text:
            for k in ("prompt", "text", "text_prompt", "string"):
                if k in wf[prompt_node]["inputs"] and isinstance(wf[prompt_node]["inputs"][k], str):
                    wf[prompt_node]["inputs"][k] = remove_text
        for n in wf.values():
            for k in ("seed", "noise_seed"):
                if isinstance(n.get("inputs", {}).get(k), int):
                    n["inputs"][k] = random.randint(0, 2 ** 31 - 1)
        try:
            outs = cz.run(wf)
        except RuntimeError as e:
            fails += 1
            tqdm.write(f"  ✗ {rel}: {e}")
            continue
        imgs = (outs.get(out_node, {}) if out_node else {}).get("images") or \
            [i for o in outs.values() for i in o.get("images", []) if i.get("type") == "output"]
        if not imgs:
            fails += 1
            tqdm.write(f"  ✗ {rel}: 출력 이미지가 없어요 (SaveImage 노드 확인)")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(cz.download(imgs[-1]))
    print(f"[완료] → {os.path.join(lib, OUT_DIR)}" + (f"  (실패 {fails}장)" if fails else ""))


# ── rembg (로컬, 배경만) ─────────────────────────────────────

def clean_rembg(lib: str, model: str, only: str | None, use_full: bool, overwrite: bool) -> None:
    try:
        from PIL import Image
        from rembg import new_session, remove
    except ImportError:
        from .finish import ensure_rembg
        ensure_rembg()
        from PIL import Image
        from rembg import new_session, remove
    session = new_session(model)
    src_root = os.path.join(lib, "_원본프레임") if use_full else lib
    files = collect_images(lib, only, use_full)
    print(f"[rembg:{model}] {len(files)}장 처리")
    for rel in tqdm(files, desc="배경제거", dynamic_ncols=True):
        dst = os.path.join(lib, OUT_DIR, rel)
        if os.path.exists(dst) and not overwrite:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(os.path.join(src_root, rel)) as im:
            remove(im.convert("RGB"), session=session, post_process_mask=True).save(dst)
    print(f"[완료] → {os.path.join(lib, OUT_DIR)}")
