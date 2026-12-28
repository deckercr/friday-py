# Friday

Friday is a self-hosted, voice-capable coding assistant harness that runs
entirely on local hardware — no cloud inference, no third-party API calls.
It's designed to be reachable two ways: a terminal over SSH, and a browser
UI, from any device on the local network, while the actual model inference
runs on a single dedicated GPU host.

## Goal

The end target is a voice-driven coding assistant loop:

1. **Speech-to-text** turns spoken input into a transcript.
2. **A routing model** decides which tool or function the request maps to.
3. **A large code-focused model** handles the actual reasoning and code
   generation, with the tools it needs to read/write files, run commands,
   and interact with a coding project.
4. **Text-to-speech** turns the response back into audio.
5. A **retrieval-augmented memory layer** lets the assistant recall
   relevant past conversation and code context beyond what fits in the
   model's context window.
6. **Voice-based speaker identification** lets the assistant recognize who
   it's talking to.

### Model stack and hardware split

Everything below is planned to run on a single RTX 3090 (24GB VRAM) host:

- A ~30B-parameter mixture-of-experts code model (quantized) for reasoning
  and code generation.
- A small dedicated tool-routing model that takes a message plus tool
  schemas and outputs which function to call — kept separate from the code
  model so tool dispatch stays fast and cheap.

CPU-side (no GPU required):

- A small embedding model for the RAG memory pipeline.
- Speech-to-text (faster-whisper).
- Text-to-speech (Piper).
- Speaker-embedding model for voice-based identification.

PostgreSQL + pgvector handles the vector store for RAG memory, disk/CPU
only.

## Current status

The project is at the "walking skeleton" stage: a complete, working voice
round trip — microphone in, transcription, a response, synthesized speech
out — proven across all three components before any real model
intelligence is wired in. The large code model and tool-routing model
described above are not yet integrated; the assistant currently echoes
back what it heard instead of reasoning about it, so the plumbing between
components can be verified independently of model quality.

### What's built

**Backend** (`backend/`) — a FastAPI service exposing a single WebSocket
session endpoint. It buffers incoming audio, runs real speech-to-text
(faster-whisper) and real text-to-speech (Piper) inference, and streams
the transcript, a response, and the synthesized audio back to the client
over the same connection. Model inference is offloaded to a thread pool so
one session's transcription doesn't stall others. Buffered audio is capped
per utterance to bound memory use.

**Native client** (`client/`) — a system-tray application for desktop use.
Listens continuously for a wake word ("Hey Friday" or "Friday") — no key to
hold — then records until it detects silence and sends the utterance; the
response prints to the terminal and plays through the system's audio
output. Handles dropped connections and slow/unresponsive servers without
hanging the input listener.

**Browser client** (`frontend/`) — a framework-free web page served
directly by the backend. Supports mouse, touch, and keyboard (Space or
Enter) for push-to-talk, with sequential audio playback scheduling so
streamed response audio doesn't overlap or garble.

Every component has its own test suite (43 automated tests across backend
and client) plus manual verification checkpoints for the parts that need
real audio hardware and a live model to confirm — automated tests mock the
model layer, so end-to-end audio correctness is checked by hand at each
integration point.

## Project layout

```
backend/    FastAPI server, speech-to-text, text-to-speech, WebSocket session handling
client/     Native system-tray wake-word listening client
frontend/   Browser-based push-to-talk client
```

## Running it

Each of `backend/` and `client/` is an independent Python project managed
with [uv](https://github.com/astral-sh/uv).

```bash
# Backend
cd backend
uv sync
uv run python -m app.main
```

By default the backend listens on `127.0.0.1:8000`. To accept connections
from other machines on the network, set `FRIDAY_HOST=0.0.0.0` before
starting it and pair the other machine (see below); without a paired device it
answers this machine only.

```bash
# Native client (separate terminal)
# Linux first needs GTK 3, AppIndicator and Cairo development files to
# build PyGObject (the tray icon's right-click menu):
#   Arch/CachyOS:  sudo pacman -S --needed gtk3 libayatana-appindicator cairo gobject-introspection pkgconf
#   Debian/Ubuntu: sudo apt install libgtk-3-dev libayatana-appindicator3-dev libcairo2-dev libgirepository-2.0-dev pkg-config
cd client
uv sync
uv run python app.py
```

By default the native client connects to `mindForge.local` (the GPU host on the
LAN), encrypted and with this laptop's own key, so pair it first: in `client/`,
`uv run python pair.py` (it asks the GPU host over SSH; add `--address` with the
Tailscale address when away from home). Settings > Connection, or the tray menu,
chooses between the local and the Tailscale address. The client listens continuously for the wake word ("Hey Friday" or "Friday") — no
key to hold. To point it elsewhere (e.g. a backend running on the same
machine), set `FRIDAY_SERVER_URL` before starting it, e.g.
`FRIDAY_SERVER_URL=ws://localhost:8000/ws/session` (for development; the window
does not load this way from a paired backend). It expects trained
wake-word models at `client/models/hey_friday.onnx` and
`client/models/friday.onnx` — each is an ONNX external-data model, so its
matching `client/models/hey_friday.onnx.data` / `friday.onnx.data` file
must sit alongside it in the same directory; the `.onnx` file alone won't
load. The browser client needs no such setting — it
derives the WebSocket URL from whatever address loaded the page, since the
backend serves that page itself.

For the browser client, once the backend is running, open
`http://localhost:8000/` in a browser. This works only while no device is
paired with that backend; after that it answers paired devices only.

### Tests

```bash
cd backend && uv run pytest
cd client && uv run pytest
```
