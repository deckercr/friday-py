# Running Friday on Mindforge

Two systemd **user** services:

| Unit | What | Listens on |
|---|---|---|
| `friday-strata` | Strata serving Qwen4-35B-A3B (16 GB VRAM cap) | `127.0.0.1:8080` only |
| `friday-backend` | FastAPI backend: STT, Strata client, TTS, web page | `0.0.0.0:8000` (home LAN) |

The laptop tray app connects to `ws://mindForge.local:8000/ws/session` by default.
Port 8000 has no authentication: keep it on the home network.

## One-time setup

```bash
# Let user services run at boot without logging in (run it yourself; needs sudo):
sudo loginctl enable-linger deckercr

mkdir -p ~/.config/systemd/user
ln -sf ~/Projects/friday/deploy/mindforge/friday-strata.service ~/.config/systemd/user/
ln -sf ~/Projects/friday/deploy/mindforge/friday-backend.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now friday-strata friday-backend
```

`friday-strata` reads its settings from `~/.config/friday/strata-profile.json` (see below).

## Everyday commands

```bash
systemctl --user status friday-strata friday-backend
journalctl --user -u friday-backend -f      # backend log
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
