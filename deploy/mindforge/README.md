# Running Friday on Mindforge

Four systemd **user** services (plus the memory timer, see [Memory](#memory)):

| Unit | What | Listens on |
|---|---|---|
| `friday-strata` | Strata serving Qwen4-35B-A3B (16 GB VRAM cap) | `127.0.0.1:8080` only |
| `friday-voice` | GPT-SoVITS voice server, streamed speech (~1.7 GB VRAM) | `127.0.0.1:8090` only |
| `friday-embed` | Qwen3-Embedding-0.6B on the CPU, for memory | `127.0.0.1:8081` only |
| `friday-backend` | FastAPI backend: STT, Strata client, TTS, web page | `0.0.0.0:8000` (home LAN) |

Until a device is paired, the backend answers Mindforge itself only, not the network.

### Pairing devices

On the laptop, in `client/`: `uv run python pair.py` (away from home:
`uv run python pair.py --address <Tailscale IP>`). Then restart `friday-backend` once: from
then on port 8000 is encrypted and answers paired devices only. If a laptop loses its key,
pair it again the same way: it goes over SSH, not through Friday.

On Mindforge, in `backend/`:

```bash
uv run python -m app.pairing list
uv run python -m app.pairing remove NAME    # a lost laptop; restart friday-backend to cut an open connection
```

The certificate, its key and the paired devices are in `~/.config/friday/pairing/`. If that
folder is lost, pair every device again and restart `friday-backend`.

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

## Friday's box

Two more services give Friday a machine of her own to write, run and test code in:

| Unit | What |
|---|---|
| `friday-gate` | The box's only ways out, as two sockets: chat requests to the model (one at a time), and public websites. Nothing at home can be reached through it. |
| `friday-workshop` | The box: Qwen Code and her own copy of the code, in a rootless Podman container without a network |

Strata answers two requests at once and the gate gives the box one of them, so the other is always free for talking.

```bash
sudo pacman -S podman jq                    # once
cd ~/Projects/friday
(cd workshop && ~/.local/bin/uv sync --no-dev)
ln -sf $PWD/deploy/mindforge/friday-gate.service $PWD/deploy/mindforge/friday-workshop.service ~/.config/systemd/user/
ln -sf $PWD/deploy/mindforge/workshop/workshop ~/.local/bin/
workshop build                              # again after changing the Containerfile
systemctl --user daemon-reload
systemctl --user restart friday-strata      # so it answers two at once (about 20 s without her)
systemctl --user enable --now friday-gate friday-workshop
deploy/mindforge/workshop/test-workshop.sh  # tries to get out; add a laptop's address to try that too
```

`workshop qwen` opens Qwen Code: the same session as the pane in Friday's window, kept in tmux inside the box, so
closing either leaves its work running. The gate offers that screen to the backend on a socket the box can't see
(`$XDG_RUNTIME_DIR/friday-screen/`), and holds the box's next request to the model back while you talk to Friday.

`workshop shell` opens a prompt, `workshop status` shows its use and the work that
exists only there, `workshop reset` starts clean (it asks first). The system part is read-only: she can add node and
Python packages herself, but system packages go in the `Containerfile`. Over 50 GB, or with
less than 50 GB left on the disk, the gate stops the box; `status` and `reset` work then too.
`journalctl --user -u friday-gate` lists the sites it visited and what was refused.

### Friday's pull requests

`workshop token` asks for the token of Friday's own GitHub account, checks it and saves it in `~/.config/friday/github/`
(never in the box). It must be a classic token with only `public_repo` ticked, from an account that can't write to this
repository. She then offers the work in her box as a pull request, and opens it from her fork after a yes. The gate checks
the change first (`workshop/gate/pulls.py`): no secrets, nothing under `.github/` or `docs/`, text files only.
Merging stays with you. `FRIDAY_PR_BASE` in `friday-gate.service` names the branch they go to.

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
  --context 262144 --kv fp16 --mtp off --drafting off --effort off --vision off --ple q4 \
  --tune skip --set vram-reserve-mib=8192 --access local --port 8080 --no-tui --yes
strata launch --stop
mkdir -p ~/.config/friday
cp "$(ls -t ~/.local/state/strata/launch/balanced-*k.json | head -1)" ~/.config/friday/strata-profile.json
strata serve --profile ~/.config/friday/strata-profile.json --host 127.0.0.1 --port 8080 --parallel 2 --plan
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

## Voice ID service

`friday-voiceid` turns speech into a speaker voiceprint (WeSpeaker ResNet34 ONNX, CPU only) on `127.0.0.1:8082`.
The model is not in the repo (cc-by-4.0, from Hugging Face `Wespeaker/wespeaker-voxceleb-resnet34-LM`):

```bash
mkdir -p ~/models/voiceid
# download voxceleb_resnet34_LM.onnx from huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM
mv voxceleb_resnet34_LM.onnx ~/models/voiceid/
ln -sf ~/Projects/friday/deploy/mindforge/friday-voiceid.service ~/.config/systemd/user/
(cd ~/Projects/friday/voiceid && ~/.local/bin/uv sync)
systemctl --user daemon-reload
systemctl --user enable --now friday-voiceid
curl -s http://127.0.0.1:8082/health
```

`FRIDAY_VOICEID_MODEL` overrides the model path.

## Memory

The backend archives every answered turn in PostgreSQL (with pgvector) and embeds each message
with `friday-embed`. A nightly timer dumps the database. If the database or the embedding server
is down, Friday still answers; the backend skips memory and logs why, and embeds the backlog
once the embedding server is back. The database connection is made once, when the backend
starts (it waits up to 60 s for PostgreSQL first). If PostgreSQL was down then, run
`systemctl --user restart friday-backend` once it is up; nothing retries the connection.

### PostgreSQL and pgvector (one time, run by you; needs sudo)

```bash
sudo pacman -S --needed postgresql pgvector
sudo -iu postgres initdb --encoding=UTF8 --locale=C.UTF-8 -D /var/lib/postgres/data
sudo systemctl enable --now postgresql
sudo -iu postgres createuser deckercr
sudo -iu postgres createdb -O deckercr friday
sudo -iu postgres psql -d friday -c 'CREATE EXTENSION vector;'
```

Check the extension (as `deckercr`); it should print `1.0.0`:

```bash
psql friday -c 'select extversion from pg_extension where extname = $$vector$$'
```

`postgresql:///friday` uses local peer authentication, which Arch's default `pg_hba.conf`
allows. Confirm Postgres listens on localhost only: `listen_addresses` in
`/var/lib/postgres/data/postgresql.conf` should be unset or `'localhost'`, and
`ss -ltn | grep 5432` should show only `127.0.0.1` / `::1`.

### The embedding model

```bash
mkdir -p ~/models/qwen3-embedding
cd ~/models/qwen3-embedding
curl -L -O https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
{
  echo "qwen3-embedding/Qwen3-Embedding-0.6B-Q8_0.gguf"
  echo "  source: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF"
  echo "  sha256: $(sha256sum Qwen3-Embedding-0.6B-Q8_0.gguf | cut -d' ' -f1)"
} >> ~/models/SOURCES.txt
```

It runs on the CPU only (`CUDA_VISIBLE_DEVICES=` and `-ngl 0`), so it takes no VRAM. It uses
`llama-server` from `~/src/llama.cpp/build/bin/`.

### Install the services

```bash
ln -sf ~/Projects/friday/deploy/mindforge/friday-embed.service ~/.config/systemd/user/
ln -sf ~/Projects/friday/deploy/mindforge/friday-backup.service ~/.config/systemd/user/
ln -sf ~/Projects/friday/deploy/mindforge/friday-backup.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now friday-embed friday-backup.timer
systemctl --user restart friday-backend     # picks up FRIDAY_DATABASE_URL / FRIDAY_EMBED_URL
```

Check the embedding server returns a 1024-number vector (it prints the length), and that it is not on the GPU:

```bash
curl -s localhost:8081/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["hello"]}' \
  | python3 -c 'import json,sys;print(len(json.load(sys.stdin)["data"][0]["embedding"]))'   # 1024
nvidia-smi | grep llama-server              # should print nothing
```

### Is memory working?

After a few turns, every message should be embedded within a few seconds:

```bash
psql friday -c "select c.id, c.client, count(m.*) as messages, count(m.embedding) as embedded
                from conversations c join messages m on m.conversation_id = c.id group by c.id"
```

`journalctl --user -u friday-backend` shows the migrations and the worker starting.
`systemctl --user list-timers` shows `friday-backup.timer`.

### Recall

Before every reply, the backend embeds what you just said and looks up up to 8 relevant facts and
up to 4 relevant earlier exchanges from other conversations (never forgotten ones). Friday's
always-on core facts (her own identity) are added every time. The results go into the system prompt
as a dated "What you remember" block, capped at about 800 tokens.

Recall has a hard 0.3 s limit, and each of its database queries is cancelled after 1 s so a hung
database cannot tie up the backend. If `friday-embed` is down or a search fails, recall still
returns the core facts, so Friday keeps her identity and only loses the relevant facts and
exchanges for that turn. If recall misses the 0.3 s limit or fails outright, the turn uses the core
facts from the last successful recall (cached in the backend); only before the first successful
recall after a restart does a turn go without memories. Either way Friday answers normally. To see
how long recall takes and how often it is skipped:

```bash
journalctl --user -u friday-backend --since today | grep -E "recall (took|skipped)|query embedding failed"
```

Each turn logs `recall took <ms> ms (<n> core, <n> facts, <n> snippets)`, or
`recall skipped after <ms> ms: <reason>` as a warning (with `using cached core facts` when the
cached identity was used). `recall without embeddings, query embedding failed: <reason>` means
`friday-embed` did not answer and that turn had core facts only.

### Extraction

When a conversation ends (10 idle minutes, `IDLE_SECONDS`, or a disconnect), a background worker
reads it in windows of 6 exchanges (`WINDOW_EXCHANGES`), but only after a quiet moment: no live turn
for 5 s (`QUIET_SECONDS`). The model proposes facts, each filed as private (`person`), household, or
Friday's own. A live turn always wins: when one starts, the extraction request is cancelled (logged
as `extraction yielded to a live turn (conversation <id>)`) and the conversation is tried again later.

An unreachable embedder or model defers the conversation by 60 s without counting an attempt; a
database outage only pauses the worker, also without counting. If the embedding server rejects the window, extraction goes on without
related facts. An answer that was cut off (it is capped at 1500 tokens, `EXTRACT_MAX_TOKENS`)
keeps the operations that completed (logged as `Extraction reply was cut off or malformed`). An
answer with no usable operations, or any other unexpected error, counts as an attempt, and the
retry waits 300 s times the attempt number. After 5 attempts (`MAX_EXTRACT_ATTEMPTS`) it gives up
(`gave up on conversation <id> after 5 attempts`), and the queue moves on. To retry a given-up
conversation:

```bash
psql friday -c "UPDATE conversations SET extract_failed_at = NULL, extract_attempts = 0, extract_retry_at = NULL WHERE id = …"
```

To see what she has learned:

```bash
psql friday -c "select m.id, m.owner_layer, p.name as subject, m.core, m.text from memories m left join people p on p.id = m.subject_person_id where m.replaced_by is null order by m.id"
```

To watch it, look for `extracted conversation <id> (messages <first>-<last>): <n> added, <n> updated`
and for the warnings `Extraction of conversation <id> ...` (deferred or failed):

```bash
journalctl --user -u friday-backend --since today | grep -iE "extract|gave up"
```

### Corrections

The user can change her memory by talking: "forget that", "forget about the new job", "that's wrong,
it's Tuesday", "remember that Jenna lives in Ohio", "keep that between us", "everyone can know that".
Only a request that matches a phrase list (`wants_correction`) costs a model call, so ordinary turns
pay nothing. The model sees only facts the speaker may see, and its answer is checked before anything
changes: moves go only between private and household, and nothing about Friday herself moves.

"Forget" deletes the matching facts with their whole history of earlier versions, and every past
exchange that mentions the thing (the user's message and Friday's reply; the rows stay as empty
stubs). Only ids go into `forget_log`, which is re-applied after a restore, so a backup never brings a
forgotten thing back. A forget turn is not kept in the session history and is archived as a stub. If a
correction fails or takes longer than 20 s, Friday answers and says she couldn't change her memory,
and that turn is archived as a stub too.

```bash
journalctl --user -u friday-backend --since today | grep -i correction
```

Each line reads `correction: forgot <n> facts, <n> messages; fixed <n>; moved <n>; saved <n> in <ms> ms`
(counts only, never text), or `correction failed after <ms> ms (<ExceptionType>)`.

### Backups and restore

`friday-backup.timer` runs `backup.sh` nightly. To run one now:

```bash
systemctl --user start friday-backup.service
```

The Friday window's Settings tab can also run a backup, turn the nightly backup on or off, set its
time and how many dumps to keep, and restore a dump (after a safety backup named
`friday-<time>-before-restore.dump`, which is never pruned: it is kept until you delete it by hand). It writes:

- `~/.config/systemd/user/friday-backup.timer.d/schedule.conf` (the timer's `OnCalendar` drop-in);
- `~/.config/friday/backup.env` (`KEEP=<n>`, read by `friday-backup.service` through `EnvironmentFile`);
- `~/.local/state/friday/restore-status.json` (written by `restore.sh` when `FRIDAY_RESTORE_STATUS` is set).

After deploying the change to `friday-backup.service`, run `systemctl --user daemon-reload`.

The laptop pulls a copy of the dumps; see [`deploy/laptop/README.md`](../laptop/README.md).

To restore a dump (the `friday` database must already exist with the `vector` extension, which
the install above created):

```bash
~/Projects/friday/deploy/mindforge/restore.sh <dump-file>
```

Text you asked Friday to forget must stay forgotten, but the forget log lives in the database
the restore replaces. So `restore.sh`:

1. checks the dump is readable, and stops without touching anything if it is not;
2. stops `friday-backend`, so no forget can land after the next step;
3. saves the live forget log (row ids and timestamps, never text) to a snapshot file in
   `~/.local/state/friday/`;
4. restores the dump in a single transaction, so a failed restore leaves the database as it was;
5. puts the saved entries back (moving the message id counter past every forgotten id, so a
   new message never reuses one) and replays the log;
6. starts `friday-backend` again and deletes the snapshot.

If any step fails, `friday-backend` is left **stopped** and the snapshot is kept. The script
prints the snapshot path and what to run next: re-run `restore.sh` if the database was not
changed, or the commands that finish re-applying the forget log by hand if the dump was already
restored (do not re-run `restore.sh` then: the live log would be the dump's).

If the live database cannot be read (lost or broken), it refuses to continue; pass
`--no-live-log` to restore anyway:

```bash
~/Projects/friday/deploy/mindforge/restore.sh --no-live-log <dump-file>
```

With `--no-live-log` only forgets made before the dump was taken are replayed, so anything
forgotten after the dump comes back.
