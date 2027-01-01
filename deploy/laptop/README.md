# Laptop: copy of Friday's memory backups

Mindforge dumps the memory database nightly at 03:30. The laptop pulls those
dumps hourly (and catches up after being asleep or off the home network), keeping
the newest 14. Nothing is ever deleted unless the copy succeeded.

## Install

From the repo root on the laptop:

```bash
mkdir -p ~/.local/bin ~/.config/systemd/user
ln -sf "$PWD/deploy/laptop/pull-backups.sh" ~/.local/bin/friday-pull-backups
ln -sf "$PWD/deploy/laptop/friday-backup-pull.service" ~/.config/systemd/user/
ln -sf "$PWD/deploy/laptop/friday-backup-pull.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now friday-backup-pull.timer
```

Needs `rsync` and the SSH alias `mindforge` (key login). Dumps land in
`~/backups/friday-mindforge/`.

Away from home it goes over Tailscale. Tailscale SSH asks for approval in the browser now and then; Friday's tray app
shows a notification with an **Approve** button when that is due (also in the tray menu, under Connection).
On a new laptop, log in that way once by hand, to check and accept Mindforge's host key at that address:
`ssh -o HostName=$(tailscale ip -4 mindforge) mindforge true`. Nothing unattended accepts a new key.

Check it: `systemctl --user list-timers friday-backup-pull.timer` and
`systemctl --user start friday-backup-pull.service`.

## Restore

On Mindforge, copy a dump over and run `deploy/mindforge/restore.sh <dump>`; it
saves the live forget log first, then re-applies it after the restore so text forgotten since the dump stays forgotten. If the live database is lost, only forgets made before the dump can be replayed; the script refuses unless given `--no-live-log`.

## Tests

`bash deploy/laptop/test-pull-backups.sh`

## Echo cancellation

Friday listens while she talks, so the mic must not hear her through the
speakers. PipeWire's WebRTC echo canceller sits between all laptop audio and
the speakers, and between the mic and every app:

```bash
deploy/laptop/echo-cancel.sh on      # route everything through the canceller
deploy/laptop/echo-cancel.sh off     # back to the plain mic and speakers
deploy/laptop/echo-cancel.sh status
```

`on` uses whatever mic and speakers are the defaults at that moment, saves them
in `~/.config/friday/echo-cancel.devices`, writes
`~/.config/pipewire/pipewire.conf.d/friday-echo-cancel.conf` from
`deploy/laptop/pipewire/echo-cancel.conf.in`, restarts PipeWire (a second or two
of silence in every app) and makes "Echo-cancelled speakers" and
"Echo-cancelled mic" the defaults. `off` removes the file and restores the saved
devices. To change mic or speakers, switch it off, pick the new defaults, and
switch it on again. Only echo cancellation and a high-pass filter are enabled
(no noise suppression or automatic gain), so the mic sounds like the raw mic.
Test: `bash deploy/laptop/test-echo-cancel.sh`.

Measured 2026-12-18 (Blue Yeti, external speakers on the Arctis Nova Pro base
station, normal volume; RMS of 80 ms chunks of 16 kHz audio, as the tray app
measures it):

| | Raw Yeti | Echo-cancelled |
|---|---|---|
| Friday playing, nobody talking: median | 137 | 20 |
| Friday playing, nobody talking: 99th percentile | 608 | 78-85 |
| Room, nothing playing | 31 | 26 |
| The user speaking: median | 1327 | 1238 |
| The user speaking: quietest 10% of chunks | 291 | 270 |

Leftover echo never stayed above 120 for more than one chunk, except in the
first ~3.5 s of a reply while the canceller re-locks (up to 3 chunks above 150,
2 chunks up to ~700). The tray app's in-playback barge-in threshold is
`BARGE_IN_RMS_THRESHOLD = 300` with 0.24 s (3 chunks) required: a quick
"Stop." lasts about that long, and no burst stayed above 300 for more than 2
chunks. A cough or clap can still pause her; the backend then checks the
1-second sample and counts only text Whisper rates under 0.15 "no speech"
(words scored 0.00-0.02, coughs and claps 0.27-0.79), so she resumes.

## Window icon

Friday's window draws its own title bar (`client/title_bar.py`). Its icon is a square PNG at
`~/.config/friday/icon.png`, kept only on the laptop; without it the bar simply has none. For the taskbar
and the app menu, the desktop entry must be named `friday.desktop` (in `~/.local/share/applications/`) and
point at the same file by its full path: `Icon=/home/<you>/.config/friday/icon.png`. Without a matching
entry KDE shows a "W".

The bar's colors are chosen in Settings, under Colors. The laptop keeps the last ones in
`~/.config/friday/look.json`, for before Mindforge answers; without that file the bar starts out purple.

## Look at my screen

Asked to look at the screen, the tray takes one picture with KDE's Spectacle
(`spectacle`, which must be installed) of the screen the mouse is on. It is a
file only for a moment, in `$XDG_RUNTIME_DIR`, which is in memory. None is taken
while the laptop is locked. `~/.local/state/friday/tray.log` says what happened:
"Picture of the screen sent" or "No picture of the screen" with the reason.
