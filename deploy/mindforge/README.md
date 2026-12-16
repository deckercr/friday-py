# Running Friday on Mindforge

Three systemd **user** services:

| Unit | What | Listens on |
|---|---|---|
| `friday-strata` | Strata serving Qwen4-35B-A3B (16 GB VRAM cap) | `127.0.0.1:8080` only |
| `friday-voice` | GPT-SoVITS voice server, streamed speech (~1.7 GB VRAM) | `127.0.0.1:8090` only |
| `friday-backend` | FastAPI backend: STT, Strata client, TTS, web page | `0.0.0.0:8000` (home LAN) |

The laptop tray app connects to `ws://mindForge.local:8000/ws/session` by default.
Port 8000 has no authentication: keep it on the home network.

## One-time setup

```bash
# Let user services run at boot without logging in (run it yourself; needs sudo):
sudo loginctl enable-linger deckercr

mkdir -p ~/.config/systemd/user
ln -sf ~/Projects/friday/deploy/mindforge/friday-strata.service ~/.config/systemd/user/
ln -sf ~/Projects/friday/deploy/mindforge/friday-voice.service ~/.config/systemd/user/
ln -sf ~/Projects/friday/deploy/mindforge/friday-backend.service ~/.config/systemd/user/
(cd ~/Projects/friday/voice && UV_HTTP_TIMEOUT=600 ~/.local/bin/uv sync --extra engine)
systemctl --user daemon-reload
systemctl --user enable --now friday-strata friday-voice friday-backend
```

`friday-strata` reads its settings from `~/.config/friday/strata-profile.json` (see below).

## Everyday commands

```bash
systemctl --user status friday-strata friday-voice friday-backend
journalctl --user -u friday-backend -f      # backend log
journalctl --user -u friday-voice -f        # voice server log
journalctl --user -u friday-strata -f       # Strata log
systemctl --user restart friday-backend     # after pulling new code
curl -s http://127.0.0.1:8080/v1/models     # is the model up?
```

## The Strata profile

`strata serve` runs in the foreground (so systemd can restart it) from a run config that
`strata launch` writes. To regenerate it, e.g. after a Strata upgrade:

```bash
systemctl --user stop friday-strata
strata launch --model-path ~/models/qwen4-strata/Qwen4-35B-A3B-Balanced.strata \
  --context 33792 --kv fp16 --mtp off --drafting off --effort off --vision off --ple q4 \
  --tune skip --set vram-reserve-mib=8192 --access local --port 8080 --no-tui --yes
strata launch --stop
mkdir -p ~/.config/friday
cp ~/.local/state/strata/launch/balanced-33k.json ~/.config/friday/strata-profile.json
strata serve --profile ~/.config/friday/strata-profile.json --host 127.0.0.1 --port 8080 --plan
systemctl --user start friday-strata
```

These are the benchmarked settings (`docs/superpowers/specs/2026-12-15-model-benchmark-results.md`), except
that Strata's output-identical prompt-lookup drafting is left on. The model files need the repo's
`tokenizer/*` files linked beside the `.strata` file (`~/models/SOURCES.txt`).

## The voice reference clip

`friday-voice` copies its voice from a short sample: `~/.config/friday/voice/reference.wav`
(about 7 s, mono) and its exact transcript in `reference.txt`. The sample is cut from someone
else's recording, so it is **not** in the repo; keep it only on Mindforge. The current one is
`test_audio.mp3` from 192.05 s to 199.45 s:

```bash
mkdir -p ~/.config/friday/voice
ffmpeg -ss 192.05 -to 199.45 -i test_audio.mp3 -ac 1 -ar 44100 ~/.config/friday/voice/reference.wav
echo "Cheap to buy, easy to whip up, filling, and it's the most convenient thing there is when you're working on a column or fixing some equipment." > ~/.config/friday/voice/reference.txt
systemctl --user restart friday-voice
```

Settings come from environment variables (add them to the unit to change them):
`FRIDAY_VOICE_SPEED` (0.9), `FRIDAY_VOICE_GAIN_DB` (8.5), `FRIDAY_VOICE_PORT` (8090),
`FRIDAY_VOICE_REF_WAV`, `FRIDAY_VOICE_REF_TEXT`. The server opens its port only after loading
and warming up (about 15 s); until then the backend speaks with Piper.
