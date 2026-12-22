# Voxa (Local GPU Edition): free voice dictation for Windows

Fork of [bennettc1213/voxa](https://github.com/bennettc1213/voxa) enhanced with a **100% local CUDA Whisper server + Smart VRAM Guard**, **LM Studio (`Gemma 4 E4B`) auto-cleanup**, **bilingual FR/EN & AZERTY support**, **single-tap toggle mode**, a **`Thinking...` overlay pill**, **silent background startup (`--hidden`)**, and **instant Windows shutdown**.

**Tap a key (or hold it). Speak. Done.** Clean text lands wherever your cursor is.

## What's new in this fork

- **Local GPU Whisper (`faster-whisper` `large-v3-turbo`, CUDA)** — zero API key, zero quota, 100% offline transcription in ~0.3–0.5s.
- **Smart VRAM Guard** (`local_whisper_server.py`) — runs as a lightweight HTTP server (`127.0.0.1:8787`, 0 MB VRAM idle) with an isolated CUDA worker subprocess. Automatically unloads Whisper (and LM Studio models) to **0 MB VRAM** when:
  - Heavy 3D / video apps launch (Unity, Unreal, Blender, Premiere, DaVinci, After Effects, Maya, Substance…),
  - Any game or external GPU app uses high VRAM (> 1.5 GB for a single app or > 4.5 GB external total),
  - Or after 5 minutes of inactivity.
  - Transparently falls back to CPU (`small`, int8) if you dictate while gaming or rendering.
- **LM Studio AI cleanup (`google/gemma-4-e4b`)** — auto-starts the LM Studio server and loads Gemma 4 E4B (with `--ttl 300`) when GPU is free for accurate self-correction removal, filler stripping, and automatic Markdown bullet-list formatting (`- `). Falls back cleanly if LM Studio isn't installed or GPU is busy.
- **Single-tap toggle + Hold-to-talk** — tap once (< 450 ms) to start & lock recording, tap again to stop and paste; holding (≥ 450 ms) still works as Push-to-Talk.
- **`Thinking...` floating overlay** — stays visible with an animated `Thinking...` label during transcription and AI cleanup.
- **Bilingual FR/EN & AZERTY support** — French set as default, FR/EN filler words, self-corrections, voice commands (`à la ligne`, `nouveau paragraphe`, `tiret` / `nouvelle puce`, `appuie sur entrée`), wake word (`Dis Voxa` / `Salut Voxa` / `Hey Voxa`), strict output language locking, and real Windows Virtual Key (`e.keyCode`) capture so AZERTY keys like `AltGr + :/` bind properly.
- **System tray VRAM controls** — right-click the tray icon for **Libérer VRAM (Décharger Whisper)** and **Mode Jeu (Pause GPU → CPU)**.
- **Silent background startup (`--hidden`)** — starts directly in the system tray without popping open the window.
- **Instant Windows shutdown** — handles `session-end` / `SessionEnding` in Electron and the WinForms overlay, force-killing all child process trees (`taskkill /T /F`) so Voxa never hangs shutdown.

## Also includes upstream features

Backtrack ("2, actually 3") · Smart lists · Voice commands · Command Mode ("Hey Voxa, make this formal") · Styles · Dictionary · Snippets · Any language · Mic picker · Usage bar · Groq cloud Whisper option (`whisper-large-v3-turbo`).

## Setup

### 1. App dependencies

```powershell
npm install
npm start          # normal launch
npm start -- --hidden   # silent launch in system tray
```

### 2. Local GPU Whisper (optional but default)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12
```

For local AI cleanup, install [LM Studio](https://lmstudio.ai/) with `google/gemma-4-e4b` (or set `VOXA_LMS_MODEL`).

### 3. Alternative: Cloud Whisper via Groq

If you prefer 0 MB local VRAM usage, switch **Engine** in Settings to **Cloud Whisper via Groq** and paste a free API key from [console.groq.com/keys](https://console.groq.com/keys).

### 4. Start on Windows login (silent)

Create a shortcut in `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup` pointing to `node_modules\electron\dist\electron.exe` with arguments `"<path-to-voxa>" --hidden`.

## Environment variables (`local_whisper_server.py`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VOXA_WHISPER_PORT` | `8787` | Local HTTP server port |
| `VOXA_CUDA_MODEL` | `large-v3-turbo` | Faster-Whisper CUDA model |
| `VOXA_CPU_MODEL` | `small` | CPU fallback model when GPU is busy |
| `VOXA_LMS_MODEL` | `google/gemma-4-e4b` | LM Studio model key for cleanup |
| `VOXA_IDLE_UNLOAD` | `300` | Seconds before idle VRAM unload |
| `VOXA_VRAM_LIMIT_MB` | `4500` | External VRAM threshold (MB) |
| `VOXA_APP_VRAM_MB` | `1500` | Single external app VRAM threshold (MB) |

## Privacy

In **Local GPU** mode, audio and text never leave your PC. In **Groq** mode, audio is sent directly to Groq using your own API key — no Voxa server in the middle.

## Build installer

```powershell
npm run dist       # build Windows NSIS installer
```
