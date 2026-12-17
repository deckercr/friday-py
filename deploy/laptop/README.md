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

Check it: `systemctl --user list-timers friday-backup-pull.timer` and
`systemctl --user start friday-backup-pull.service`.

## Restore

On Mindforge, copy a dump over and run `deploy/mindforge/restore.sh <dump>`; it
saves the live forget log first, then re-applies it after the restore so text forgotten since the dump stays forgotten. If the live database is lost, only forgets made before the dump can be replayed; the script refuses unless given `--no-live-log`.

## Tests

`bash deploy/laptop/test-pull-backups.sh`
