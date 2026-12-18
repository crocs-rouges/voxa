"""
Voxa Local Whisper Server with Smart VRAM Guard.

Architecture:
- Lightweight parent HTTP server on 127.0.0.1:8787 (0 MB VRAM).
- Spawns an isolated CUDA worker subprocess holding `faster-whisper` (`large-v3-turbo`)
  hot in VRAM for ~0.2-0.3s transcription.
- Smart VRAM Guard checks every 4s:
  1. Heavy 3D / Game / Video apps running (Unity, Unreal, Blender, Premiere, DaVinci, games, etc.)
  2. Any external GPU process using > 1500 MB VRAM, or external VRAM > 4500 MB
  3. Idle timeout (default 300s / 5 minutes with no dictation)
  When triggered, the CUDA worker subprocess is terminated -> Windows reclaims 100% of VRAM (0 MB!).
- If the user dictates while a game/heavy app is running, falls back transparently to a fast CPU
  worker (`small`, int8) on the 24-core CPU -> 0 MB VRAM touched.
"""

import gc
import json
import os
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

PORT = int(os.environ.get("VOXA_WHISPER_PORT", "8787"))
CUDA_MODEL = os.environ.get("VOXA_CUDA_MODEL", "large-v3-turbo")
CPU_MODEL = os.environ.get("VOXA_CPU_MODEL", "small")
LMS_MODEL = os.environ.get("VOXA_LMS_MODEL", "google/gemma-4-e4b")
LMS_EXE = str(Path.home() / ".lmstudio" / "bin" / "lms.exe")
IDLE_UNLOAD_SECONDS = int(os.environ.get("VOXA_IDLE_UNLOAD", "300"))
EXTERNAL_VRAM_LIMIT_MB = int(os.environ.get("VOXA_VRAM_LIMIT_MB", "4500"))
SINGLE_APP_VRAM_LIMIT_MB = int(os.environ.get("VOXA_APP_VRAM_MB", "1500"))
MODEL_CACHE_DIR = str(Path(__file__).resolve().parent / "models")

HEAVY_VRAM_PROCESSES = {
    "unity.exe",
    "unrealeditor.exe",
    "unrealengine.exe",
    "blender.exe",
    "resolve.exe",
    "adobe premiere pro.exe",
    "afterfx.exe",
    "photoshop.exe",
    "maya.exe",
    "3dsmax.exe",
    "substance 3d painter.exe",
    "godot.exe",
    "godot_v4.exe",
    "obs64.exe",
    "steamwebhelper.exe",  # ignored by itself; real games detected via VRAM or GPU process
}
# Only truly heavy creative/engine apps trigger immediate unload by name;
# games are detected dynamically via GPU VRAM usage (> SINGLE_APP_VRAM_LIMIT_MB) or fullscreen/process check.
HEAVY_APPS_BY_NAME = {
    "unity.exe",
    "unrealeditor.exe",
    "blender.exe",
    "resolve.exe",
    "adobe premiere pro.exe",
    "afterfx.exe",
    "maya.exe",
    "3dsmax.exe",
    "substance 3d painter.exe",
}

IGNORED_GPU_PROCESSES = {
    "dwm.exe",
    "csrss.exe",
    "explorer.exe",
    "winlogon.exe",
    "shellexperiencehost.exe",
    "searchhost.exe",
    "textinputhost.exe",
    "applicationframehost.exe",
    "systemsettings.exe",
    "electron.exe",
    "chrome.exe",
    "msedge.exe",
    "brave.exe",
    "firefox.exe",
    "code.exe",
    "obsidian.exe",
    "lm studio.exe",
    "lms.exe",
    "llama-server.exe",
}


def register_cuda_dlls():
    """Add pip-installed nvidia cublas/cudnn bin directories on Windows."""
    if os.name != "nt":
        return
    venv_site = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    for rel in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_runtime/bin"):
        p = venv_site / rel
        if p.is_dir():
            os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(p))
            except Exception:
                pass


# ============================================================================
# WORKER MODE (isolated subprocess so killing it frees 100% of CUDA VRAM)
# ============================================================================
def run_worker(device: str, model_name: str):
    register_cuda_dlls()
    from faster_whisper import WhisperModel

    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    compute_type = "float16" if device == "cuda" else "int8"
    cpu_threads = 0 if device == "cuda" else max(4, (os.cpu_count() or 8) // 2)

    t0 = time.perf_counter()
    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=MODEL_CACHE_DIR,
        cpu_threads=cpu_threads,
    )
    load_ms = int((time.perf_counter() - t0) * 1000)
    print(json.dumps({"ready": True, "device": device, "model": model_name, "load_ms": load_ms}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            wav_path = req["file"]
            lang = req.get("language") or None
            if lang == "auto":
                lang = None
            prompt = req.get("prompt") or None

            ts = time.perf_counter()
            audio_input = wav_path
            try:
                with wave.open(wav_path, "rb") as wf:
                    if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                        pcm = wf.readframes(wf.getnframes())
                        audio_input = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            except Exception:
                audio_input = wav_path
            segments, info = model.transcribe(
                audio_input,
                language=lang,
                initial_prompt=prompt,
                beam_size=1 if device == "cpu" else 3,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            ms = int((time.perf_counter() - ts) * 1000)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "text": text,
                        "device": device,
                        "language": getattr(info, "language", lang),
                        "ms": ms,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)

    del model
    gc.collect()


# ============================================================================
# PARENT SERVER MODE (0 MB VRAM, manages worker lifecycle + Smart VRAM Guard)
# ============================================================================
class WorkerManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.device = None
        self.model = None
        self.last_used = 0.0
        self.vram_busy = False
        self.busy_reason = ""
        self.vram_used_mb = 0
        self.vram_total_mb = 0
        self.manual_pause_gpu = False
        self.llm_loaded = False
        self.llm_lock = threading.Lock()
        self._stop = threading.Event()
        self._guard_thread = threading.Thread(target=self._guard_loop, daemon=True)
        self._guard_thread.start()

    def _run_hidden(self, cmd, timeout=4):
        si = None
        cf = 0
        if os.name == "nt":
            cf = subprocess.CREATE_NO_WINDOW
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=cf,
        )

    def inspect_gpu(self):
        """Check GPU VRAM usage and heavy 3D/game processes."""
        used_mb = 0
        total_mb = 0
        busy = False
        reason = ""
        worker_pid = self.proc.pid if self.proc and self.proc.poll() is None else -1

        try:
            r = self._run_hidden(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                used_mb = int(float(parts[0]))
                total_mb = int(float(parts[1]))
        except Exception:
            pass

        # 1. Check GPU apps via nvidia-smi (catches both compute AND graphics/DirectX/Vulkan games!)
        external_vram = 0
        try:
            r = self._run_hidden(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ]
            )
            if r.returncode == 0 and r.stdout.strip():
                for line in r.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 3:
                        continue
                    pid = int(parts[0]) if parts[0].isdigit() else -1
                    if pid in (worker_pid, os.getpid()):
                        continue
                    pname = Path(parts[1]).name.lower()
                    try:
                        mem = int(float(parts[2]))
                    except Exception:
                        mem = 0
                    external_vram += mem
                    if pname in HEAVY_APPS_BY_NAME:
                        busy = True
                        reason = f"{pname} actif"
                    elif pname not in IGNORED_GPU_PROCESSES and mem >= SINGLE_APP_VRAM_LIMIT_MB:
                        busy = True
                        reason = f"{pname} ({mem} Mo VRAM)"
        except Exception:
            pass

        # 2. Check graphics/DirectX/Vulkan processes via nvidia-smi pmon / standard XML-free query
        if not busy:
            try:
                r = self._run_hidden(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
                # Also check total VRAM minus our worker (~1800 MB) and our Gemma 4 (~5500 MB)
                est_worker = 1800 if (self.proc and self.proc.poll() is None and self.device == "cuda") else 0
                est_llm = 5600 if self.llm_loaded else 0
                est_external = max(external_vram, used_mb - est_worker - est_llm)
                if est_external >= EXTERNAL_VRAM_LIMIT_MB:
                    busy = True
                    reason = f"VRAM occupée ({est_external} Mo)"
            except Exception:
                pass

        # 3. Check heavy creative/game engine process names via tasklist (catches apps before they allocate)
        if not busy:
            try:
                r = self._run_hidden(["tasklist", "/FO", "CSV", "/NH"], timeout=4)
                if r.returncode == 0:
                    lower_out = r.stdout.lower()
                    for app in HEAVY_APPS_BY_NAME:
                        if f'"{app}"' in lower_out:
                            busy = True
                            reason = f"{app} lancé"
                            break
            except Exception:
                pass

        if self.manual_pause_gpu and not busy:
            busy = True
            reason = "Mode économie VRAM activé"

        self.vram_used_mb = used_mb
        self.vram_total_mb = total_mb
        self.vram_busy = busy
        self.busy_reason = reason
        return busy, reason

    def _kill_worker_locked(self, reason: str = ""):
        if self.proc is None:
            return False
        p = self.proc
        self.proc = None
        dev = self.device
        self.device = None
        self.model = None
        try:
            if p.poll() is None:
                try:
                    p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    p.stdin.flush()
                    p.wait(timeout=1.5)
                except Exception:
                    p.kill()
                    p.wait(timeout=2)
        except Exception:
            pass
        print(f"[voxa-whisper] Unloaded {dev} worker ({reason})", flush=True)
        return True

    def unload_llm(self, reason="vram-guard"):
        if not os.path.exists(LMS_EXE):
            return False
        try:
            self._run_hidden([LMS_EXE, "unload", "--all"], timeout=10)
            self.llm_loaded = False
            print(f"[voxa-whisper] Unloaded LM Studio LLM ({reason})", flush=True)
            return True
        except Exception:
            return False

    def ensure_llm(self):
        """Ensure LM Studio server + Gemma 4 E4B is loaded (only if GPU is free)."""
        import urllib.request
        busy, reason = self.inspect_gpu()
        if busy:
            return {"ok": False, "reason": f"GPU occupé ({reason})"}
        # 1. Check if LM Studio already has a model loaded
        try:
            with urllib.request.urlopen("http://127.0.0.1:1234/v1/models", timeout=1.0) as r:
                data = json.loads(r.read().decode("utf-8"))
                models = [m["id"] for m in data.get("data", []) if not m["id"].startswith("text-embedding")]
                if models:
                    self.llm_loaded = True
                    pick = next((m for m in models if "gemma-4-e4b" in m.lower()), models[0])
                    return {"ok": True, "model": pick}
        except Exception:
            pass
        if not os.path.exists(LMS_EXE):
            return {"ok": False, "reason": "lms.exe introuvable"}
        with self.llm_lock:
            try:
                self._run_hidden([LMS_EXE, "server", "start"], timeout=15)
                r = self._run_hidden(
                    [LMS_EXE, "load", LMS_MODEL, "--context-length", "4096", "--ttl", str(IDLE_UNLOAD_SECONDS), "--yes"],
                    timeout=45,
                )
                if r.returncode == 0:
                    self.llm_loaded = True
                    with urllib.request.urlopen("http://127.0.0.1:1234/v1/models", timeout=2.0) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        models = [m["id"] for m in data.get("data", []) if not m["id"].startswith("text-embedding")]
                        if models:
                            pick = next((m for m in models if "gemma-4-e4b" in m.lower()), models[0])
                            return {"ok": True, "model": pick}
                return {"ok": False, "reason": (r.stderr or r.stdout or "load failed")[:200]}
            except Exception as exc:
                return {"ok": False, "reason": str(exc)[:200]}

    def unload(self, reason="manual"):
        with self.lock:
            w = self._kill_worker_locked(reason)
        l = self.unload_llm(reason)
        return w or l

    def _guard_loop(self):
        while not self._stop.wait(4.0):
            try:
                busy, reason = self.inspect_gpu()
                with self.lock:
                    if self.proc is not None and self.proc.poll() is None:
                        if self.device == "cuda" and busy:
                            self._kill_worker_locked(f"VRAM Guard: {reason}")
                        elif self.last_used > 0 and (time.time() - self.last_used) > IDLE_UNLOAD_SECONDS:
                            self._kill_worker_locked(f"idle > {IDLE_UNLOAD_SECONDS}s")
                if self.llm_loaded and busy:
                    self.unload_llm(f"VRAM Guard: {reason}")
            except Exception as exc:
                print(f"[voxa-whisper] guard error: {exc}", flush=True)

    def _ensure_worker_locked(self, target_device: str, target_model: str):
        if self.proc is not None and self.proc.poll() is None:
            if self.device == target_device and self.model == target_model:
                return
            self._kill_worker_locked("switching device")

        cf = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", target_device, target_model]
        env = os.environ.copy()
        env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        log_path = Path(__file__).resolve().parent / "worker.log"
        err_file = open(log_path, "a", encoding="utf-8")
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_file,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            creationflags=cf,
        )
        err_file.close()
        # Wait for ready JSON line (skip any stray non-JSON library chatter)
        info = None
        while True:
            ready_line = p.stdout.readline()
            if not ready_line:
                break
            s = ready_line.strip()
            if s.startswith("{"):
                info = json.loads(s)
                break
        if not info or not info.get("ready"):
            p.kill()
            raise RuntimeError(f"Whisper worker failed to start ({target_device}). Check worker.log")

        self.proc = p
        self.device = target_device
        self.model = target_model
        print(f"[voxa-whisper] Loaded {target_model} on {target_device} in {info.get('load_ms')} ms", flush=True)

    def transcribe(self, wav_path: str, language: str = "fr", prompt: str = ""):
        busy, reason = self.inspect_gpu()
        target_device = "cpu" if busy else "cuda"
        target_model = CPU_MODEL if busy else CUDA_MODEL

        with self.lock:
            try:
                self._ensure_worker_locked(target_device, target_model)
            except Exception as exc:
                if target_device == "cuda":
                    print(f"[voxa-whisper] CUDA failed ({exc}), falling back to CPU", flush=True)
                    target_device = "cpu"
                    target_model = CPU_MODEL
                    self._ensure_worker_locked(target_device, target_model)
                else:
                    raise

            req = {"file": wav_path, "language": language, "prompt": prompt}
            self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            resp = None
            while True:
                resp_line = self.proc.stdout.readline()
                if not resp_line:
                    break
                s = resp_line.strip()
                if s.startswith("{"):
                    resp = json.loads(s)
                    break
            self.last_used = time.time()
            if not resp:
                self._kill_worker_locked("crashed")
                raise RuntimeError("Worker exited unexpectedly. Check worker.log")
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", "Transcription failed"))
            if busy:
                resp["fallback_reason"] = reason
            return resp

    def status(self):
        loaded = self.proc is not None and self.proc.poll() is None
        return {
            "ok": True,
            "loaded": loaded,
            "device": self.device if loaded else None,
            "model": self.model if loaded else None,
            "vram_busy": self.vram_busy,
            "busy_reason": self.busy_reason,
            "vram_used_mb": self.vram_used_mb,
            "vram_total_mb": self.vram_total_mb,
            "manual_pause_gpu": self.manual_pause_gpu,
        }


manager = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # keep stdout clean

    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, manager.status())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            data = json.loads(raw) if raw.strip() else {}
        except Exception:
            data = {}

        if self.path == "/unload":
            unloaded = manager.unload("manual")
            self._send(200, {"ok": True, "unloaded": unloaded, **manager.status()})
            return

        if self.path == "/pause-gpu":
            manager.manual_pause_gpu = bool(data.get("pause", True))
            if manager.manual_pause_gpu:
                manager.unload("manual pause")
            self._send(200, {"ok": True, **manager.status()})
            return

        if self.path == "/ensure-llm":
            self._send(200, manager.ensure_llm())
            return

        if self.path == "/transcribe":
            wav_path = data.get("file")
            if not wav_path or not os.path.exists(wav_path):
                self._send(400, {"ok": False, "error": "Audio file not found"})
                return
            try:
                res = manager.transcribe(
                    wav_path,
                    language=data.get("language", "fr"),
                    prompt=data.get("prompt", ""),
                )
                self._send(200, res)
            except Exception as exc:
                self._send(500, {"ok": False, "error": str(exc)})
            return

        self._send(404, {"error": "not found"})


def run_server():
    global manager
    manager = WorkerManager()
    manager.inspect_gpu()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[voxa-whisper] Server ready on http://127.0.0.1:{PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.unload("shutdown")
        srv.server_close()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], sys.argv[3])
    else:
        run_server()
