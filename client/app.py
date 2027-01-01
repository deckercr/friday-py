import base64
import collections
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # before onnxruntime (the wake word) loads: it reports its use to Microsoft

import pystray
from PIL import Image, ImageDraw
from websockets.exceptions import WebSocketException

import pairing
import screenshot
from audio import MicStalled, Player, listen_chunks
from connection import SETTINGS_PATH, ConnectionManager, renew_key
from feed import FEED_PORT, LocalFeed, origin_of
from find_mindforge import find_local, find_remote
from heat import CHECK_SECONDS, COOL_C, GAP_SECONDS, HeatWatch, all_clear_text, warning_text
from mic_status import ECHO_CANCEL_SCRIPT, MicStatus
from mic_tune import ChunkTap, MicTuner
from page_proxy import NOT_PAIRED, PageProxy
from ssh_approval import SshApproval
from turn_outbox import TurnOutbox
from wake_listener import CHUNK_SAMPLES, SAMPLE_RATE, WakeWordListener
from wake_word_model import OpenWakeWordModel
from ws_client import SERVER_URL, connect_to_server

# To try the heat warning without heating the card: a file holding a temperature.
PRETEND_TEMP_PATH = Path.home() / ".local" / "state" / "friday" / "pretend-temp"
MAX_TYPED_CHARS = 4000  # the backend ignores longer typed messages
MAX_PICTURES = 4  # with one message
_PICTURE_ID = re.compile(r"[A-Za-z0-9_-]{22}")
_TICKET = re.compile(r"[A-Za-z0-9_-]{16,64}")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
# A barge-in probe the backend never answers (e.g. the connection dropped)
# counts as "no words", so she is never left paused.
PROBE_ANSWER_TIMEOUT_SECONDS = 3.0
# How often the app checks the player while waiting for probe answers after
# the reply's stream has ended.
CONTROL_POLL_SECONDS = 0.1
LEVEL_INTERVAL = 1 / 30  # how often her voice level goes to the window
AUDIO_RESTART_COMMAND = ["systemctl", "--user", "restart", "pipewire", "pipewire-pulse", "wireplumber"]
AUDIO_RESTART_TIMEOUT_SECONDS = 30
# How often the mic's status is checked. The devices (pactl, the canceller's
# state file) are only listed while a window shows Settings; otherwise the
# check is the sound alone and costs nothing.
MIC_CHECK_INTERVAL = 1.0
MIC_LEVEL_INTERVAL = 0.1   # how often the mic's level goes to an open Settings pane
# Feed command -> (echo-cancel.sh command, the mic_status list its name must be in)
DEVICE_COMMANDS = {"set_mic": ("set-mic", "mics"), "set_speakers": ("set-speakers", "speakers")}

_ICON_COLORS = {
    "listening": "gray",
    "conversation": "green",  # wake word not needed for a follow-up
    "recording": "red",
    "sending": "orange",
}


def _picture_ids(files) -> list[str]:
    """The ids Mindforge gave the pictures of a typed message; anything else is dropped."""
    if not isinstance(files, list):
        return []
    return list(dict.fromkeys(f for f in files if isinstance(f, str) and _PICTURE_ID.fullmatch(f)))[:MAX_PICTURES]


def _create_icon_image(color: str) -> Image.Image:
    image = Image.new("RGB", (64, 64), color)
    draw = ImageDraw.Draw(image)
    draw.ellipse((16, 16, 48, 48), fill="white")
    return image


class WindowLauncher:
    """Starts the Friday window as a separate process, one at a time."""

    KILL_AFTER_SECONDS = 2.0

    def __init__(self, command: list[str], popen=subprocess.Popen):
        self._command = command
        self._popen = popen
        self._process = None
        self.url = None  # where the window finds its page, when the tray serves it

    def _running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def open(self) -> None:
        if self._running():
            return  # focusing it comes with the feed
        self._process = self._popen(self._command + ([self.url] if self.url else []))

    def close(self) -> None:
        if not self._running():
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=self.KILL_AFTER_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()


class FridayApp:
    def __init__(self, server_url: str, wake_models, window_launcher=None, feed=None, audio_runner=subprocess.run,
                 on_mic_event=None, mic_status=None, mic_tuner=None, connection_path=None, page_proxy=None):
        self.on_mic_event = on_mic_event or (lambda kind: None)
        self._last_mic_event = None
        self._mic_status = mic_status or MicStatus()
        self._mic_report = None   # the last check() result published (None until the first check)
        self._device_lists = None  # {"mics": [...], "speakers": [...]} from the last device check
        self._mic_state = None    # its status word, read by _set_light
        self._server_url = server_url
        self._audio_runner = audio_runner
        # The tune step after a mic switch reads the chunks the mic thread
        # already has. Tests that fake the audio runner get no tuner (the real
        # one would call pactl) unless they pass one.
        self._mic_tap = ChunkTap()
        if mic_tuner is None and audio_runner is subprocess.run:
            mic_tuner = MicTuner(self._mic_tap)
        self._mic_tuner = mic_tuner
        self._muted = False
        self._voice_muted = False
        self._mutes_asked: set[str] = set()  # "voice" and "mic", to mute once she has said so
        self._heat = HeatWatch()
        self._heat_temp: "int | None" = None  # the last reading that came through
        self._heat_read_at = 0.0
        self._heat_to_say: "str | None" = None  # "hot" or "cool"
        self._heat_player: "Player | None" = None  # while she says it
        # An audio job (restart, or switching the canceller's mic or speakers)
        # asked for while she was busy or another job ran; only the latest is kept.
        self._restart_lock = threading.Lock()
        self._restart_wanted = None   # the command to run, or None
        self._restart_running = False
        # Typed messages from the window wait here (id, text) until she is idle.
        self._typed_lock = threading.Lock()
        self._typed_queue = collections.deque()
        self._typed_next_id = 0
        self._listener_state = "listening"
        self._speaking = False
        self._page = page_proxy  # goes with connection_path
        self._renewing = threading.Lock()
        self._feed = feed if feed is not None else self._make_feed(page_proxy.origin if page_proxy else server_url)
        self._window = window_launcher or WindowLauncher(
            [sys.executable, str(Path(__file__).with_name("window.py"))]
        )
        # Which address the backend is at (local or remote). None when the
        # address was given outright (FRIDAY_SERVER_URL): there is nothing to choose.
        self._connection = None
        if connection_path is not None:
            self._connection = ConnectionManager(
                connection_path, apply=self._move_server, publish=self._publish, can_move=self._can_move,
                notify=self._notify,
                finders={"local": find_local, "remote": find_remote})
            self._server_url = self._connection.url
            self._window.url = self._page.origin
            self._page.target = lambda: urlsplit(self._server_url).hostname or ""
        # SSH over Tailscale needs approving in the browser now and then.
        self._ssh = None
        if self._connection is not None:
            self._ssh = SshApproval(lambda: self._connection.address("local"), self._tailscale_address, self._notify)
        self._client = None
        # One reply at a time, held until its playback (or barge-in drain) is
        # over, so the next turn's turn_start follows the "played" report; a
        # turn recorded meanwhile waits in its outbox.
        self._reply_lock = threading.Lock()
        # Streamed turns by turn_id, from the listener's turn start until the
        # turn's thread is done with it.
        self._outboxes = {}
        self._outboxes_lock = threading.Lock()
        # Barge-in state, shared by the mic thread (onset, probe), the reply
        # thread (answers) and the probe timer. Never call the listener while
        # holding it: the listener calls in here while holding its own lock.
        self._barge_lock = threading.Lock()
        self._player = None        # the playing reply's Player
        self._barge = None         # None | "pending" | "resolving" | "confirmed"
        # Barge-in N is the listener's Nth on_barge_in call; a probe timer or
        # a cancel only acts on the barge-in it was made for.
        self._barge_seq = 0
        self._probe_timer = None
        # Probes the timeout gave up on whose answers are still to come. The
        # backend answers every probe in order, so the next answers are theirs.
        self._late_answers = 0
        self._played_unsent = None  # sentences heard, for a stop the backend never confirmed
        self._probe_timeout = PROBE_ANSWER_TIMEOUT_SECONDS
        self._icon = pystray.Icon(
            "friday",
            icon=_create_icon_image(_ICON_COLORS["listening"]),
            title="Friday",
            menu=pystray.Menu(
                pystray.MenuItem("Open Friday", self._open_window, default=True),
                pystray.MenuItem("Mute mic", self._toggle_mute, checked=lambda item: self._muted),
                pystray.MenuItem("Mute voice", self._toggle_voice, checked=lambda item: self._voice_muted),
                pystray.MenuItem("End conversation", self._end_conversation),
                *self._connection_menu(),
                pystray.MenuItem("Quit Friday", self._quit),
            ),
        )
        self._listener = WakeWordListener(
            wake_models=wake_models,
            on_turn_start=self._on_turn_start,
            on_turn_audio=self._on_turn_audio,
            on_turn_end_local=self._on_turn_end_local,
            on_state_change=self._on_state_change,
            on_event=lambda message: print(f"[{time.strftime('%H:%M:%S')}] {message}"),
            on_barge_in=self._on_barge_in,
            on_probe_ready=self._on_probe_ready,
            on_called=self._on_called,
        )

    # -- where the backend is

    def _connection_menu(self) -> list:
        """The same choice as in Settings, which can't load when the address is wrong."""
        if self._connection is None:
            return []

        def item(mode, label):
            return pystray.MenuItem(label, lambda icon, item: self._connection.set_mode(mode),
                                    checked=lambda item: self._connection.mode == mode, radio=True)

        return [pystray.MenuItem("Connection", pystray.Menu(
            item("auto", "Automatic"), item("local", "Local"), item("remote", "Remote (Tailscale)"),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Approve SSH", lambda icon, item: self._ssh.request())))]

    def _tailscale_address(self) -> str:
        """What Tailscale says, as the backup copy uses; the saved address if it can't tell."""
        try:
            return find_remote()[0]
        except (ValueError, OSError):
            return self._connection.address("remote")

    def _notify(self, text: str) -> None:
        try:
            self._icon.update_menu()
            self._icon.notify(text, "Friday")
        except Exception as exc:  # noqa: BLE001 - only a message
            print(f"Could not show a notification ({exc!r}): {text}")

    def _renew_key(self) -> None:
        """The window asked for a new key. The key itself stays in the tray."""
        if not self._renewing.acquire(blocking=False):
            return
        try:
            self._publish({"type": "device_key", "state": "working", "detail": ""})
            renew_key(urlsplit(self._server_url).hostname or "")
            self._publish({"type": "device_key", "state": "done", "detail": ""})
        except Exception as exc:  # noqa: BLE001 - shown beside the button
            self._publish({"type": "device_key", "state": "error", "detail": str(exc) or type(exc).__name__})
        finally:
            self._renewing.release()

    def _can_move(self, quiet: bool) -> bool:
        return not self._speaking and self._listener_state in (("listening",) if quiet else ("listening", "conversation"))

    def _move_server(self, url: str, quiet: bool) -> bool:
        """Use the backend at `url` from now on. False while she is busy (or,
        when `quiet`, in a conversation). It starts a new conversation."""
        if not self._can_move(quiet) or not self._listener.begin_typed_turn():
            return False
        try:
            with self._reply_lock:
                self._discard_client(recheck=False)
                self._server_url = url
        finally:
            self._listener.mark_sending_finished(answered=False)
            self._listener.end_conversation()
        return True

    def _make_feed(self, server_url: str):
        try:
            origin = origin_of(server_url)
        except Exception:  # noqa: BLE001 - a bad URL must never stop the tray
            origin = "null-no-such-origin"  # matches nothing: only Origin-less clients get in
        try:
            port = int(os.environ.get("FRIDAY_FEED_PORT") or FEED_PORT)
        except ValueError:
            port = FEED_PORT
        return LocalFeed(port, origin, self._on_feed_command)

    # -- the window's feed. Never lets a feed problem touch a turn.

    def _publish(self, event: dict) -> None:
        try:
            self._feed.publish(event)
        except Exception as exc:  # noqa: BLE001 - the feed must never break a turn
            print(f"Chat feed publish failed ({exc})")

    def _set_light(self) -> None:
        if self._speaking:
            light = "speaking"
        elif self._muted and self._listener_state != "sending":
            light = "muted"
        elif self._mic_state not in (None, "working") and self._listener_state != "sending":
            light = "nomic"
        else:
            light = {
                "listening": "idle",
                "conversation": "listening",
                "recording": "listening",
                "sending": "thinking",
            }.get(self._listener_state, "idle")
        try:
            self._feed.set_state(light)
        except Exception as exc:  # noqa: BLE001
            print(f"Chat feed state failed ({exc})")

    def _level_loop(self, player, stop: threading.Event) -> None:
        """Publish the loudness of what the speakers get until `stop` is set."""
        while not stop.wait(LEVEL_INTERVAL):
            try:
                if self._feed.has_clients:
                    self._publish({"type": "level", "value": round(player.level, 3)})
            except Exception as exc:  # noqa: BLE001 - never touches playback
                print(f"Level feed failed ({exc})")
        try:
            if self._feed.has_clients:
                self._publish({"type": "level", "value": 0})
        except Exception:  # noqa: BLE001
            pass

    def _set_playing(self, playing: bool) -> None:
        self._listener.set_playing(playing)
        if self._speaking != playing:
            self._speaking = playing
            self._set_light()

    def _on_feed_command(self, command: dict) -> None:
        """From the feed's thread: queue, never run a turn here."""
        kind = command.get("type")
        if kind == "end_conversation":
            self._end_conversation()
        elif kind == "mute":
            self._set_muted(command.get("on") is True)
        elif kind == "mute_voice":
            self._set_voice_muted(command.get("on") is True)
        elif kind == "restart_audio":
            self._request_audio_restart()
        elif kind in DEVICE_COMMANDS:
            self._request_device_change(kind, command.get("name"))
        elif kind == "set_mic_volume":
            self._set_mic_volume(command.get("value"))
        elif kind == "set_speakers_volume":
            self._set_speakers_volume(command.get("value"))
        elif kind == "server_mode" and self._connection is not None:
            self._connection.set_mode(command.get("mode"))
        elif kind == "server_save" and self._connection is not None:
            self._connection.save_addresses(command.get("local"), command.get("remote"), command.get("request"))
        elif kind == "server_find" and self._connection is not None:
            self._connection.find(command.get("which"))
        elif kind == "new_key" and self._connection is not None:
            threading.Thread(target=self._renew_key, daemon=True, name="friday-new-key").start()
        elif kind == "say":
            text = command.get("text")
            text = text.strip() if isinstance(text, str) else ""
            if not text:
                return
            files = _picture_ids(command.get("files"))
            with self._typed_lock:
                self._typed_next_id += 1
                message_id = self._typed_next_id
                too_long = len(text) > MAX_TYPED_CHARS
                if not too_long:
                    self._typed_queue.append((message_id, text, files))
            self._publish({"type": "pending", "id": message_id, "text": text, **({"files": files} if files else {})})
            if too_long:
                self._publish({"type": "failed", "id": message_id})
                return
            self._send_next_typed()

    def _toggle_voice(self, icon=None, item=None) -> None:
        self._set_voice_muted(not self._voice_muted)

    def _set_voice_muted(self, muted: bool) -> None:
        """Her replies are only written, also the one she is in the middle of."""
        if muted == self._voice_muted:
            return
        with self._barge_lock:
            self._voice_muted = muted
            for player in (self._player, self._heat_player):
                if player is not None:
                    player.silent = muted
        self._publish({"type": "voice", "muted": muted})
        try:
            self._icon.update_menu()
        except Exception as exc:  # noqa: BLE001 - the menu refreshes on its next open anyway
            print(f"Tray menu refresh failed ({exc})")

    def _ask_mute(self, what, muted) -> None:
        """She was asked to mute or unmute. Unmuting counts at once, so she is
        heard saying so; muting waits until she has said it."""
        whats = {"voice": {"voice"}, "mic": {"mic"}, "both": {"voice", "mic"}}.get(what) if isinstance(what, str) else None
        if whats is None or not isinstance(muted, bool):
            return
        if muted:
            self._mutes_asked |= whats
            return
        self._mutes_asked -= whats
        if "voice" in whats:
            self._set_voice_muted(False)
        if "mic" in whats:
            self._set_muted(False)

    def _send_screen(self, ticket) -> None:
        """The user asked her to look at the screen; the ticket lets one picture in."""
        if not isinstance(ticket, str) or not _TICKET.fullmatch(ticket) or self._page is None:
            return
        method, shot = "POST", None
        try:
            shot = screenshot.take()
        except screenshot.NoScreenshot as exc:
            print(f"No picture of the screen: {exc}")
            method = "DELETE"  # so that she needn't wait for it
        try:
            status = self._page.send(method, f"/api/screen/{ticket}", shot)
            if shot is not None:
                print(f"Picture of the screen sent ({len(shot) // 1000} kB, answer {status})")
        except Exception as exc:  # noqa: BLE001 - she says herself that none came
            print(f"The picture of the screen didn't reach Mindforge ({exc})")

    def _apply_mutes(self, stopped: bool) -> None:
        """Her reply is over. When the user stopped her, the mic stays on until
        their words are answered: muting it now would throw them away."""
        if "voice" in self._mutes_asked:
            self._mutes_asked.discard("voice")
            self._set_voice_muted(True)
        if "mic" in self._mutes_asked and not stopped:
            self._mutes_asked.discard("mic")
            self._set_muted(True)

    def _toggle_mute(self, icon=None, item=None) -> None:
        self._set_muted(not self._muted)

    def _set_muted(self, muted: bool) -> None:
        if muted == self._muted:
            return
        self._muted = muted
        if muted and self._barge_state() == "pending":
            # The user was talking over her: let her carry on, then drop that recording.
            self._settle_barge_in("resume", from_backend=False)
        self._listener.set_muted(muted)
        try:
            self._feed.set_mic(muted)
        except Exception as exc:  # noqa: BLE001
            print(f"Chat feed mic state failed ({exc})")
        self._set_light()
        try:
            self._icon.update_menu()
        except Exception as exc:  # noqa: BLE001 - the menu refreshes on its next open anyway
            print(f"Tray menu refresh failed ({exc})")

    # -- restarting the laptop's audio (PipeWire). Waits for the same idle
    # moment typed messages wait for, then holds her in SENDING meanwhile.

    def _audio_status(self, state: str, detail: str = "") -> None:
        self._publish({"type": "audio", "state": state, "detail": detail})

    def _request_device_change(self, kind: str, name) -> None:
        """Switch the canceller's mic or speakers, only to a device the latest
        check listed."""
        script_command, list_key = DEVICE_COMMANDS[kind]
        lists = self._device_lists or {}  # never listed (Settings never opened): nothing is known
        known = {device["name"] for device in lists.get(list_key, [])}
        if not isinstance(name, str) or name not in known:
            self._audio_status("error", "That device isn't connected")
            return
        self._request_audio_restart(["bash", str(ECHO_CANCEL_SCRIPT), script_command, name])

    def _set_mic_volume(self, value) -> None:
        """The window's mic slider: set the canceller's mic to this percent right away."""
        self._set_volume(value, "mic", "microphone", "mics", self._mic_status.current_mic(),
                         "set-source-volume")

    def _set_speakers_volume(self, value) -> None:
        """The window's speaker slider: set the real speakers (not the canceller's node)."""
        self._set_volume(value, "speakers", "speakers", "speakers", self._mic_status.current_speakers(),
                         "set-sink-volume")

    def _set_volume(self, value, noun: str, nice: str, list_key: str, name: str, pactl_command: str) -> None:
        """Set a device's volume to `value` percent right away. It can't cut her
        off, so it doesn't wait for idle."""
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            self._audio_status("error", "That isn't a volume")
            return
        with self._restart_lock:
            busy = self._restart_running
        if busy:
            verb = "is" if noun == "mic" else "are"
            self._audio_status("error", f"The {noun} {verb} being changed; try again in a moment")
            return
        percent = max(0, min(100, int(round(value))))
        if not name:
            verb = "is" if noun == "mic" else "are"
            self._audio_status("error", f"No {nice} {verb} selected")
            return
        known = {device["name"] for device in (self._device_lists or {}).get(list_key, [])}
        if name not in known:
            verb = "isn't" if noun == "mic" else "aren't"
            self._audio_status("error", f"The {nice} {verb} connected")
            return
        threading.Thread(target=self._run_set_volume, args=(pactl_command, name, percent, noun), daemon=True,
                         name=f"friday-{noun}-volume").start()

    def _run_set_volume(self, pactl_command: str, name: str, percent: int, noun: str) -> None:
        try:
            result = self._audio_runner(["pactl", pactl_command, name, f"{percent}%"], timeout=5,
                                        capture_output=True, text=True, check=False)
            if result.returncode != 0:
                self._audio_status("error", (result.stderr or "").strip() or f"Couldn't set the {noun} volume")
        except Exception as exc:  # noqa: BLE001 - reported to the window
            self._audio_status("error", str(exc) or type(exc).__name__)

    def _request_audio_restart(self, command=None) -> None:
        command = list(command or AUDIO_RESTART_COMMAND)
        with self._restart_lock:
            if self._restart_running and command == AUDIO_RESTART_COMMAND:
                self._audio_status("restarting")  # the running job restarts the audio anyway
                return
            self._restart_wanted = command
            running = self._restart_running
        if running or not self._try_audio_restart():
            self._audio_status("waiting")

    def _try_audio_restart(self) -> bool:
        """Start the restart if one is wanted and she is idle. Returns False
        only when one is wanted but she is busy."""
        with self._restart_lock:
            if not self._restart_wanted or self._restart_running:
                return True
            if not self._listener.begin_typed_turn():
                return False
            command, self._restart_wanted = self._restart_wanted, None
            self._restart_running = True
        self._audio_status("restarting")
        threading.Thread(target=self._run_audio_restart, args=(command,), daemon=True,
                         name="friday-audio-restart").start()
        return True

    def _run_audio_restart(self, command) -> None:
        state, detail = "done", ""
        try:
            result = self._audio_runner(
                command,
                timeout=AUDIO_RESTART_TIMEOUT_SECONDS,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                state = "error"
                detail = (result.stderr or "").strip() or f"exit code {result.returncode}"
            elif command[-2:-1] == ["set-mic"] and self._mic_tuner is not None:
                detail = self._tune_mic(command[-1])
        except Exception as exc:  # noqa: BLE001 - reported to the window
            state, detail = "error", str(exc) or type(exc).__name__
        finally:
            with self._restart_lock:
                self._restart_running = False
        self._audio_status(state, detail)  # before she's released, so a queued job's status follows it
        self._listener.mark_sending_finished(answered=False)
        if self._restart_wanted:
            if not self._try_audio_restart():
                self._audio_status("waiting")  # she got busy meanwhile; it goes when she's idle

    def _tune_mic(self, name: str) -> str:
        """After a mic switch: level the mic to its room. Runs inside the audio
        job, so she is held idle meanwhile. A failure here never fails the switch."""
        self._audio_status("tuning")
        try:
            return self._mic_tuner.tune(name)
        except Exception as exc:  # noqa: BLE001
            print(f"Mic tuning failed ({exc!r})")
            return ""

    def _send_next_typed(self) -> None:
        """Send the oldest typed message if she is idle. Not holding the
        queue lock across begin_typed_turn: the listener calls in here
        holding its own lock."""
        with self._typed_lock:
            if not self._typed_queue:
                return
        if not self._listener.begin_typed_turn():
            return
        with self._typed_lock:
            if not self._typed_queue:
                # Another thread took it meanwhile: don't leave her in SENDING.
                message_id = None
            else:
                message_id, text, files = self._typed_queue.popleft()
        if message_id is None:
            self._listener.mark_sending_finished(answered=False)
            return
        self._publish({"type": "sent", "id": message_id})
        threading.Thread(target=self._run_text_turn, args=(message_id, text, files), daemon=True).start()

    def _connected_client(self):
        """The open connection, or a new one. One that closed while nobody
        talked (the backend restarted) would lose the words sent on it."""
        if getattr(self._client, "closed", False):
            self._discard_client(recheck=False)
        if self._client is None:
            self._client = connect_to_server(self._server_url, screens=self._page is not None)
            with self._barge_lock:
                self._late_answers = 0
        return self._client

    def _run_text_turn(self, message_id: int, text: str, files: list[str]) -> None:
        answered = failed = stopped = False
        with self._reply_lock:
            try:
                try:
                    client = self._connected_client()
                    events = client.text_turn(text, files)
                except (OSError, WebSocketException, ValueError, KeyError) as exc:
                    print(f"Disconnected ({exc}); will reconnect on next utterance")
                    self._discard_client()
                    failed = True
                    return
                answered, failed, stopped, _ = self._play_reply(client, events, typed=True)
            except Exception as exc:  # noqa: BLE001 - the listener must always be released
                print(f"Typed turn failed ({exc})")
                self._discard_client()
                failed = True
            finally:
                self._apply_mutes(stopped)
                if failed and not answered and not stopped:
                    self._publish({"type": "failed", "id": message_id})
                if not stopped:
                    if answered:
                        self._listener.mark_sending_finished()
                    elif failed:
                        self._listener.mark_sending_failed()
                    else:
                        self._listener.mark_sending_finished(answered=False)

    def _show_qwen(self, what) -> None:
        """She was asked to open or close the Qwen Code pane."""
        if what not in ("open", "close", "refresh"):
            return
        if what == "open":
            self._open_window()  # nothing if it is there; a new one hears of it once it is
        self._publish({"type": "qwen", "show": what})

    def _open_window(self, icon=None, item=None) -> None:
        try:
            self._window.open()
        except OSError as exc:
            print(f"Could not open the Friday window ({exc})")

    def _end_conversation(self, icon=None, item=None) -> None:
        self._listener.end_conversation()

    def _quit(self, icon=None, item=None) -> None:
        # Stopping the icon returns from run(); the mic and send threads are
        # daemons, so the process exits with it. The window goes with the tray.
        if self._mic_tuner is not None:
            self._mic_tuner.stop.set()  # a running tune stops at its next look
        if self._ssh is not None:
            self._ssh.stop()
        self._window.close()
        self._icon.stop()

    def _on_state_change(self, state: str) -> None:
        self._icon.icon = _create_icon_image(_ICON_COLORS[state])
        previous, self._listener_state = self._listener_state, state
        self._set_light()
        if previous == "conversation" and state == "listening":
            self._publish({"type": "conversation_end"})
        if state in ("listening", "conversation"):
            with self._typed_lock:
                waiting = bool(self._typed_queue)
            if waiting:
                # Not from inside the listener's state change: the listener is
                # still mid-method, and moving its state here would corrupt it.
                threading.Thread(target=self._send_next_typed, daemon=True).start()
        if state in ("listening", "conversation") and self._restart_wanted:
            threading.Thread(target=self._try_audio_restart, daemon=True).start()

    # -- streamed turns. The listener calls these on the mic thread while
    # holding its lock, so they never block: queue puts and a thread start.

    def _on_turn_start(self, turn_id: int, follow_up: bool, pre_roll: bytes, pre_roll_voiced_seconds: float) -> None:
        outbox = TurnOutbox(turn_id, follow_up, len(pre_roll), pre_roll_voiced_seconds,
                            self._listener.turn_limit, self._listener.room.level)
        if pre_roll:
            outbox.put_audio(pre_roll)  # the first pre_roll_bytes of the stream
        with self._outboxes_lock:
            self._outboxes[turn_id] = outbox
        # Off the mic thread: the turn waits for the previous reply, then for
        # the network round trip (transcribe + reply) and playback.
        threading.Thread(target=self._stream_and_report, args=(outbox,), daemon=True).start()

    def _on_turn_audio(self, turn_id: int, chunk: bytes) -> None:
        outbox = self._outbox(turn_id)
        if outbox is not None:
            outbox.put_audio(chunk)

    def _on_called(self, turn_id: int) -> None:
        """Her name was said during a follow-up: maybe by somebody new."""
        outbox = self._outbox(turn_id)
        if outbox is not None:
            outbox.put_called()  # in its place among the audio: a barge-in's turn goes out later
        with self._barge_lock:
            if self._barge == "pending" and self._player is not None:
                self._player.pause()  # "Wait, Friday": her name stops her at once

    def _on_turn_end_local(self, turn_id: int, send: bool) -> None:
        outbox = self._outbox(turn_id)
        if outbox is not None:
            outbox.end(send)

    def _outbox(self, turn_id: int):
        with self._outboxes_lock:
            return self._outboxes.get(turn_id)

    def _stream_and_report(self, outbox: TurnOutbox) -> None:
        try:
            with self._reply_lock:
                # Dropped while it waited for the previous reply: the listener
                # has already moved on, and the backend never heard of it.
                if outbox.cancelled_before_start():
                    return
                self._run_turn(outbox)
        finally:
            outbox.close()
            with self._outboxes_lock:
                if self._outboxes.get(outbox.turn_id) is outbox:
                    del self._outboxes[outbox.turn_id]

    def _on_voice_id(self, message: dict) -> None:
        """Log who the backend heard and hand the result to the window."""
        name, score, reason = message.get("name"), message.get("score"), message.get("reason")
        shown = f"{name} {score:.2f}" if name and score is not None else (
            f"unknown {score:.2f}" if score is not None else str(reason))
        print(f"Voice ID: {shown} (mic {message.get('mic') or 'unknown'})")
        self._publish({"type": "speaker", "name": name, "score": score, "reason": reason})

    def _await_turn_end(self, events, turn_id: int):
        """Read the stream until the backend ends the turn: True if it kept
        the turn, False if it dropped it, None if the stream ended first."""
        for kind, payload in events:
            if kind == "partial":
                print(f"Hearing: {payload}")
                self._publish({"type": "partial", "text": payload})
            elif kind == "turn_end":
                self._listener.turn_ended(turn_id, payload)
                return not payload
            elif kind == "voice_id":
                self._on_voice_id(payload)
            elif kind in ("interrupt_confirmed", "resume"):
                self._settle_barge_in(kind)  # owed to the last reply's timed-out probe
            elif kind == "error":
                print(f"Error: {payload}")
        return None

    def _mark_sending_failed(self, outbox: TurnOutbox) -> None:
        """mark_sending_failed abandons any recording without a listener
        callback, so end the outboxes of turns that will now never be sent;
        their threads would otherwise wait on them forever. Only called for
        a turn the listener did not cancel, so it is still recording that
        turn or SENDING: no new turn can start before the call below."""
        with self._outboxes_lock:
            others = [other for other in self._outboxes.values() if other is not outbox]
        self._listener.mark_sending_failed()
        outbox.close()
        for other in others:
            other.end(send=False)  # a turn the listener had already ended keeps its ending

    def _run_turn(self, outbox: TurnOutbox) -> None:
        answered = failed = stopped = speaker_failed = dropped = False
        try:
            try:
                client = self._connected_client()
                events = client.stream_turn(outbox, mic=self._mic_status.current_mic() or "unknown")
                kept = self._await_turn_end(events, outbox.turn_id)
            except (OSError, WebSocketException, ValueError, KeyError) as exc:
                print(f"Disconnected ({exc}); will reconnect on next utterance")
                self._discard_client()
                failed = True
                return
            if kept is None:
                # An error (or a stream cut short) before the turn ended. The
                # backend's errors come only from a turn it has already ended,
                # so its stream for this one is still open: start afresh.
                print("The reply ended before the turn did; will reconnect on next utterance")
                self._discard_client()
                self._publish({"type": "dropped"})
                failed = True
                return
            if not kept:
                # Nothing but response_complete follows. The listener has moved
                # on and may be recording the next turn: leave it alone, unless
                # it ended this turn itself and waits in SENDING for a callback
                # that nothing else will make.
                dropped = True
                self._publish({"type": "dropped"})
                if outbox.sent:
                    self._listener.mark_sending_finished(answered=False)
                try:
                    for _ in events:
                        pass
                except (OSError, WebSocketException, ValueError, KeyError) as exc:
                    print(f"Disconnected ({exc}); will reconnect on next utterance")
                    self._discard_client()
                return

            answered, failed, stopped, speaker_failed = self._play_reply(client, events)
        finally:
            self._apply_mutes(stopped)
            # After a confirmed barge-in the listener has already moved on to
            # the user's new words; resetting it would throw them away.
            # A turn the listener cancelled is over for it already (it may be
            # recording the next one), however this one ends here.
            if failed and outbox.cancelled:
                dropped = True
            if not stopped and not dropped:
                # Only an answer opens a conversation window; a failure before
                # one goes back to needing the wake word, and a turn that ended
                # with nothing to say (a blank follow-up) keeps the window it had.
                if answered:
                    self._listener.mark_sending_finished()
                elif failed:
                    self._mark_sending_failed(outbox)
                else:
                    self._listener.mark_sending_finished(answered=False)

    def _play_reply(self, client, events, typed: bool = False):
        """Play the reply in `events`, handling barge-in, and report how much
        was heard. Returns (answered, failed, stopped, speaker_failed)."""
        answered = failed = stopped = speaker_failed = False
        player = Player()
        with self._barge_lock:
            player.silent = self._voice_muted
            self._player, self._barge, self._played_unsent = player, None, None
            # An answer still owed to the last reply's timed-out probe
            # arrives before anything of this one (the backend reads one
            # message at a time), so it can't be meant for this reply.
            self._late_answers = 0
        sentence = 0
        playing = False
        level_stop = threading.Event()
        level_thread = None
        written = ""
        tools: list[str] = []
        try:
            for kind, payload in events:
                if kind in ("interrupt_confirmed", "resume"):
                    self._settle_barge_in(kind)
                    continue
                if kind == "voice_id":
                    self._on_voice_id(payload)
                    continue
                if kind == "written":
                    written = payload  # kept even after a barge-in: the page still shows the code
                    continue
                if kind == "tools":
                    tools = list(payload)
                    continue
                if kind in ("mind", "reading"):
                    self._publish(payload)
                    continue
                if kind == "files":
                    self._publish({"type": "files", "ids": payload})
                    continue
                if kind == "window":
                    self._show_qwen(payload)
                    continue
                if kind == "mute":
                    self._ask_mute(*payload)
                    continue
                if kind == "screen":
                    # On its own, so that a "stop" is still heard meanwhile.
                    threading.Thread(target=self._send_screen, args=(payload,), daemon=True).start()
                    continue
                if self._barge_state() == "confirmed":
                    continue  # she stopped: drain the rest of the reply unplayed
                if kind == "transcript":
                    print(f"Transcript: {payload}")
                    if payload.strip():
                        self._publish({"type": "user", "text": payload, "typed": typed})
                    else:
                        self._publish({"type": "dropped"})
                elif kind == "response_text":
                    answered = True
                    print(f"Response: {payload}")
                    self._publish({"type": "reply", "text": payload})
                elif kind == "sample_rate":
                    player.start_sentence(sentence, payload)
                    sentence += 1
                elif kind == "audio":
                    answered = True
                    player.write(payload)
                    if not playing:
                        playing = True
                        self._set_playing(True)
                        level_thread = threading.Thread(
                            target=self._level_loop, args=(player, level_stop), daemon=True)
                        level_thread.start()
                elif kind == "error":
                    failed = True
                    print(f"Error: {payload}")
            # The stream ends long before playback does; the user can
            # still talk over her until it has finished.
            speaker_failed = not self._finish_playback(client, player)
        except (OSError, WebSocketException, ValueError, KeyError) as exc:
            print(f"Disconnected mid-response ({exc}); will reconnect on next utterance")
            failed = True
            self._discard_client()
        except Exception as exc:  # noqa: BLE001 - e.g. sounddevice.PortAudioError during playback
            # The rest of this response is still unread on the socket;
            # reusing it would replay old audio on the next utterance.
            print(f"Response interrupted ({exc}); will reconnect on next utterance")
            failed = True
            self._discard_client()
        finally:
            # A probe still waiting can't be answered now: carry on as if
            # it had no words, so the leftover audio isn't stuck paused.
            self._settle_barge_in("resume", from_backend=False)
            self._listener.set_draining(True)
            self._set_playing(False)
            with self._barge_lock:
                stopped = self._barge == "confirmed"
                played_unsent = self._played_unsent
                self._player, self._barge, self._played_unsent = None, None, None
            heard = 0
            try:
                try:
                    if not stopped:
                        # Nothing can pause it now (no _player), but a
                        # settle that was mid-way when we got here may
                        # have left it paused; wait_done would never end.
                        player.resume()
                        player.wait_done(None)  # lets the last piece finish playing
                finally:
                    heard = player.sentences_started()
                    # Her mouth follows the sound until it really ends.
                    level_stop.set()
                    if level_thread is not None:
                        level_thread.join(timeout=1)
                    player.close()
            except Exception as exc:  # noqa: BLE001 - a broken device mustn't block listening
                print(f"Speaker error ({exc})")
                speaker_failed = True
            self._listener.set_draining(False)
        if answered or written:
            self._publish({"type": "reply_end", "cut_off": stopped, "written": written, "tools": tools})
        if self._client is client:
            self._report_played(client, stopped, played_unsent, heard, complete=not speaker_failed)
        return answered, failed, stopped, speaker_failed

    def _report_played(self, client, stopped: bool, played_unsent, sentences: int, complete: bool) -> None:
        """Tell the backend how much of the reply was heard, before the next turn."""
        if stopped:
            if played_unsent is None:
                return  # already sent when the backend confirmed the barge-in
            message = {"type": "played", "sentences": played_unsent, "complete": False}
        else:
            # Even with nothing spoken (a code-only reply), so the backend
            # files the turn now rather than at the next utterance.
            message = {"type": "played", "sentences": sentences, "complete": complete}
        try:
            client.send_message(message)
        except (OSError, WebSocketException) as exc:
            print(f"Could not report playback ({exc}); will reconnect on next utterance")
            self._discard_client()

    def _finish_playback(self, client, player) -> bool:
        """Wait for playback to end, answering barge-ins meanwhile. False if
        the speaker failed on the way."""
        speaker_ok = True
        while True:
            state = self._barge_state()
            if state == "confirmed":
                return speaker_ok
            try:
                done = state is None and player.wait_done(0)
            except RuntimeError as exc:
                # The reply was read in full, so the connection is still good.
                print(f"Speaker error ({exc})")
                speaker_ok = False
                done = True
            if done:
                # Stop barge-in detection, then make sure none started meanwhile.
                self._set_playing(False)
                if self._barge_state() is None:
                    return speaker_ok
                continue
            answer = client.receive_control(CONTROL_POLL_SECONDS)
            if answer is not None:
                self._settle_barge_in(answer)

    def _barge_state(self):
        with self._barge_lock:
            return self._barge

    # -- barge-in (mic thread, reply thread, probe timer) --

    def _on_barge_in(self) -> None:
        """The user started talking over her: pause until the backend says
        whether it was words. It is often a TV or her own echo, so unless
        her name was said she talks on until the backend knows the voice."""
        with self._barge_lock:
            self._barge_seq += 1  # counts every call, to stay in step with the listener
            if self._player is None or self._barge == "confirmed":
                return
            self._barge = "pending"
            if not self._listener.barge_in_waits:
                self._player.pause()

    def _on_probe_ready(self, audio_bytes: bytes) -> None:
        with self._barge_lock:
            if self._barge != "pending":
                return
            barge_id = self._barge_seq
            client = self._client
        try:
            client.send_message(
                {"type": "maybe_interrupt", "audio": base64.b64encode(audio_bytes).decode("ascii"),
                 "limit": round(self._listener.turn_limit), "called": self._listener.barge_in_called,
                 **({"level": round(self._listener.room.level)} if self._listener.room.level else {})}
            )
        except Exception as exc:  # noqa: BLE001 - no answer will come; carry on talking
            print(f"Could not send barge-in probe ({exc}); carrying on")
            self._settle_barge_in("resume", from_backend=False)
            return
        timer = threading.Timer(self._probe_timeout, self._settle_barge_in, args=("resume", barge_id))
        timer.daemon = True
        with self._barge_lock:
            if self._barge != "pending" or self._barge_seq != barge_id:
                return  # already answered while the probe was going out
            self._probe_timer = timer
        timer.start()

    def _settle_barge_in(self, answer: str, barge_id=None, from_backend: bool = True) -> None:
        """Apply an answer ("interrupt_confirmed" or "resume") to the pending
        barge-in. from_backend=False means no answer will come (the probe
        couldn't be sent, or the reply ended). barge_id is set by the probe
        timeout, which only applies to the barge-in it was started for."""
        timed_out = barge_id is not None
        with self._barge_lock:
            if from_backend and not timed_out and self._late_answers:
                # The answer to a probe the timeout already gave up on.
                self._late_answers -= 1
                if answer != "interrupt_confirmed" or self._barge is not None or self._player is None:
                    return
                # The backend has stopped generating, so she must stop too.
                self._barge = "resolving"
                late_confirm = True
            else:
                if self._barge != "pending" or (timed_out and barge_id != self._barge_seq):
                    return
                if timed_out:
                    self._late_answers += 1
                self._barge = "resolving"
                late_confirm = False
            seq = self._barge_seq
            player = self._player
            client = self._client
            timer, self._probe_timer = self._probe_timer, None
        if timer is not None:
            timer.cancel()
        if timed_out:
            print("Barge-in probe got no answer; carrying on")
        confirmed_by_backend = from_backend and answer == "interrupt_confirmed"
        # The id keeps a barge-in that began after we let go of the lock from
        # being cancelled along with this one.
        if not confirmed_by_backend and self._listener.cancel_barge_in(seq):
            with self._barge_lock:
                if self._barge == "resolving":
                    self._barge = None
                    player.resume()
                # else a new barge-in began meanwhile, or the reply ended
            return
        # Stop her. (Without a confirm this happens only when the user's words
        # have already gone out as the next turn.)
        with self._barge_lock:
            if self._barge == "pending" and confirmed_by_backend:
                # A new barge-in began meanwhile, but the backend has stopped
                # generating: stop anyway; confirm_barge_in below turns that
                # recording into a follow-up, and its probe timer is dropped.
                timer, self._probe_timer = self._probe_timer, None
                if timer is not None:
                    timer.cancel()
            elif self._barge != "resolving":
                return  # the reply ended meanwhile
            self._barge = "confirmed"
            heard = player.drop()
            if not confirmed_by_backend:
                self._played_unsent = heard
        self._set_playing(False)
        self._listener.confirm_barge_in()
        with self._outboxes_lock:
            for outbox in self._outboxes.values():  # the words over her haven't gone out yet
                outbox.limit = self._listener.turn_limit  # no echo of her to rise above any more
        print(f"Interrupted after {heard} sentence(s)" + (" (late confirm)" if late_confirm else ""))
        if confirmed_by_backend:
            try:
                client.send_message({"type": "played", "sentences": heard, "complete": False})
            except (OSError, WebSocketException) as exc:
                print(f"Could not report playback ({exc})")

    def _discard_client(self, recheck: bool = True) -> None:
        if recheck and self._connection is not None:
            self._connection.recheck()  # perhaps the laptop left home
        with self._barge_lock:
            self._late_answers = 0  # they died with the connection
        client, self._client = self._client, None
        if client is None:
            return  # never connected (the connect itself failed)
        try:
            client.close()
        except Exception:  # noqa: BLE001 - already broken; closing is best effort
            pass

    def _mic_event(self, kind: str) -> None:
        """Tell on_mic_event about "stalled" / "chunk", once per change."""
        if kind == self._last_mic_event:
            return
        self._last_mic_event = kind
        try:
            self._mic_status.on_event(kind)
            self.on_mic_event(kind)
        except Exception as exc:  # noqa: BLE001 - status must never break listening
            print(f"Warning: mic status callback failed ({exc})")

    # -- the mic's status and level for the window, on their own threads
    # (never the mic, feed or tray threads: check() runs a subprocess).

    def _check_mic_once(self) -> None:
        devices = bool(self._feed.settings_open)
        report = self._mic_status.check(devices=devices)
        if devices:
            self._device_lists = {"mics": report.get("mics", []), "speakers": report.get("speakers", [])}
        if report == self._mic_report:
            return
        self._mic_report = report
        try:
            self._feed.set_mic_status(report)
        except Exception as exc:  # noqa: BLE001
            print(f"Chat feed mic status failed ({exc})")
        if report["status"] != self._mic_state:
            self._mic_state = report["status"]
            print(f"[{time.strftime('%H:%M:%S')}] Mic status: {report['status']} ({report['device']})")
            self._set_light()

    def _mic_check_loop(self) -> None:
        # Sleeps first: the helper's first block takes a moment, so an
        # immediate check would flash "Reconnecting" at every start.
        while True:
            time.sleep(MIC_CHECK_INTERVAL)
            try:
                self._check_mic_once()
            except Exception as exc:  # noqa: BLE001 - keep checking
                print(f"Mic status check failed ({exc})")

    def _publish_mic_level(self) -> None:
        if self._feed.settings_open:  # the level bar is on the Settings pane
            self._publish({"type": "mic_level", "value": round(self._mic_status.level(), 3)})

    def _mic_level_loop(self) -> None:
        while True:
            try:
                self._publish_mic_level()
            except Exception as exc:  # noqa: BLE001
                print(f"Mic level feed failed ({exc})")
            time.sleep(MIC_LEVEL_INTERVAL)

    def _listen_forever(self) -> None:
        # Helper start failures wait 0.5 s, 1 s, then 2 s between tries; a
        # stall (MicStalled) reopens straight away if the helper had delivered audio,
        # else backs off the same way.
        backoff_seconds = 0.5
        while True:
            got_any_chunk = False
            try:
                for chunk in listen_chunks(chunk_samples=CHUNK_SAMPLES, sample_rate=SAMPLE_RATE):
                    got_any_chunk = True
                    self._mic_event("chunk")
                    try:
                        self._mic_tap.feed(chunk)
                        self._mic_status.feed_chunk(chunk)
                    except Exception as exc:  # noqa: BLE001 - status must never break listening
                        print(f"Warning: mic status failed ({exc})")
                    try:
                        self._listener.process_chunk(chunk)
                    except Exception as exc:  # noqa: BLE001 - keep the mic thread alive at all costs
                        print(f"Warning: error processing audio chunk ({exc}); still listening")
            except MicStalled as exc:
                print(f"Warning: mic stalled ({exc}); restarting the mic helper")
                self._mic_event("stalled")
                if got_any_chunk:
                    backoff_seconds = 0.5  # it was working: replace it at once
                else:
                    time.sleep(backoff_seconds)  # dead from the start: don't respawn in a loop
                    backoff_seconds = min(backoff_seconds * 2, 2.0)
            except Exception as exc:
                # The helper would not start or died - the mic thread would
                # otherwise die silently, leaving the app permanently deaf
                # while the tray icon still shows "listening".
                if got_any_chunk:
                    backoff_seconds = 0.5
                print(f"Warning: audio capture failed ({exc}); retrying in {backoff_seconds:g}s")
                self._mic_event("stalled")
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 2.0)

    # -- the heat warning. Its thread only looks and tells; the card and what
    # runs on it are the user's to decide about.

    def _check_heat(self, now: float) -> None:
        temp = self._read_heat()
        if temp is None:
            if now - self._heat_read_at > GAP_SECONDS:
                self._heat_to_say = None  # nobody knows whether it still holds
            return
        self._heat_temp, self._heat_read_at = temp, now
        if self._heat_to_say == ("hot" if temp < COOL_C else "cool"):
            self._heat_to_say = None  # it waited too long and no longer holds
        news = self._heat.reading(temp, now)
        if news is None:
            return
        hot = news == "hot"
        text = warning_text(temp) if hot else all_clear_text(temp)
        print(f"{'Heat warning' if hot else 'Cooled down'}: {temp} °C")
        self._heat_to_say = news
        self._publish({"type": "warning" if hot else "all_clear", "text": text})
        self._notify(text)

    def _read_heat(self) -> "int | None":
        try:
            return int(PRETEND_TEMP_PATH.read_text())
        except (OSError, ValueError):
            pass
        try:
            temp = json.loads(self._page.fetch("GET", "/api/status"))["gpu"]["temp_c"]
        except Exception:  # noqa: BLE001 - out of reach or an odd answer: nothing is known
            return None
        return temp if isinstance(temp, int) else None

    def _say_heat(self, now: float) -> None:
        """Say the warning or the all clear that waits, unless someone is talking (then later)."""
        if not self._heat_to_say:
            return
        if self._voice_muted or now - self._heat_read_at > GAP_SECONDS:
            self._heat_to_say = None
            return
        if not self._listener.begin_typed_turn():
            return
        about = {"temp_c": self._heat_temp}
        if self._heat_to_say == "cool":
            about["cooled"] = True
        self._heat_to_say = None
        try:
            sound = self._page.fetch("POST", "/api/heat-warning", about, timeout=30)
            with wave.open(io.BytesIO(sound)) as said:
                rate, pcm = said.getframerate(), said.readframes(said.getnframes())
            with self._reply_lock:
                self._play_alone(rate, pcm)
        except Exception as exc:  # noqa: BLE001 - it is in the chat and the notification already
            print(f"Could not say the heat warning ({exc!r})")
        finally:
            self._listener.mark_sending_finished(answered=False)

    def _play_alone(self, rate: int, pcm: bytes) -> None:
        """Play something that is no reply. The listener isn't told she is
        playing: there is no turn a voice over it could stop."""
        player = Player()
        with self._barge_lock:
            self._heat_player, player.silent = player, self._voice_muted
        self._listener.set_draining(True)
        self._speaking = True
        self._set_light()
        try:
            player.start_sentence(0, rate)
            player.write(pcm)
            player.wait_done(None)
        finally:
            with self._barge_lock:
                self._heat_player = None
            self._speaking = False
            self._set_light()
            player.close()
            self._listener.set_draining(False)

    def _heat_loop(self) -> None:
        checked = -CHECK_SECONDS
        while True:
            try:
                now = time.monotonic()
                if now - checked >= CHECK_SECONDS:
                    checked = now
                    self._check_heat(now)
                self._say_heat(time.monotonic())  # the look itself can take seconds
            except Exception as exc:  # noqa: BLE001 - keep watching
                print(f"Heat check failed ({exc!r})")
            time.sleep(1.0)

    def run(self) -> None:
        try:
            self._feed.start()
        except Exception as exc:  # noqa: BLE001 - the tray works without the feed
            print(f"Chat feed did not start ({exc})")
        threading.Thread(target=self._listen_forever, daemon=True).start()
        threading.Thread(target=self._mic_check_loop, daemon=True, name="friday-mic-status").start()
        threading.Thread(target=self._mic_level_loop, daemon=True, name="friday-mic-level").start()
        if self._connection is not None:
            if pairing.load() is None:
                print(NOT_PAIRED)
            self._page.start()
            threading.Thread(target=self._heat_loop, daemon=True, name="friday-heat").start()
            self._connection.start()
            self._ssh.start()
        self._send_next_typed()
        self._icon.run()


if __name__ == "__main__":
    wake_models = [
        OpenWakeWordModel(os.path.join(MODELS_DIR, "hey_friday.onnx"), "hey_friday"),
        OpenWakeWordModel(os.path.join(MODELS_DIR, "friday.onnx"), "friday"),
    ]
    # The backend's address comes from the saved connection settings;
    # FRIDAY_SERVER_URL overrides them (e.g. ws://localhost:8000/ws/session
    # for local development).
    override = os.environ.get("FRIDAY_SERVER_URL")
    FridayApp(
        server_url=override or SERVER_URL,
        wake_models=wake_models,
        connection_path=None if override else SETTINGS_PATH,
        page_proxy=None if override else PageProxy(),
    ).run()
