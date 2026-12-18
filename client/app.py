import os
import threading
import time

import pystray
from PIL import Image, ImageDraw
from websockets.exceptions import WebSocketException

from audio import Player, listen_chunks
from wake_listener import CHUNK_SAMPLES, SAMPLE_RATE, WakeWordListener
from wake_word_model import OpenWakeWordModel
from ws_client import SERVER_URL, connect_to_server

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

_ICON_COLORS = {
    "listening": "gray",
    "conversation": "green",  # wake word not needed for a follow-up
    "recording": "red",
    "sending": "orange",
}


def _create_icon_image(color: str) -> Image.Image:
    image = Image.new("RGB", (64, 64), color)
    draw = ImageDraw.Draw(image)
    draw.ellipse((16, 16, 48, 48), fill="white")
    return image


class FridayApp:
    def __init__(self, server_url: str, wake_models):
        self._server_url = server_url
        self._client = None
        self._icon = pystray.Icon(
            "friday",
            icon=_create_icon_image(_ICON_COLORS["listening"]),
            title="Friday",
            menu=pystray.Menu(
                pystray.MenuItem("End conversation", self._end_conversation),
                pystray.MenuItem("Quit Friday", self._quit),
            ),
        )
        self._listener = WakeWordListener(
            wake_models=wake_models,
            on_utterance_ready=self._on_utterance_ready,
            on_state_change=self._on_state_change,
            on_event=lambda message: print(f"[{time.strftime('%H:%M:%S')}] {message}"),
        )

    def _end_conversation(self, icon=None, item=None) -> None:
        self._listener.end_conversation()

    def _quit(self, icon=None, item=None) -> None:
        # Stopping the icon returns from run(); the mic and send threads are
        # daemons, so the process exits with it.
        self._icon.stop()

    def _on_state_change(self, state: str) -> None:
        self._icon.icon = _create_icon_image(_ICON_COLORS[state])

    def _on_utterance_ready(self, audio_bytes: bytes, follow_up: bool) -> None:
        # Off the mic-listening thread: send_utterance() blocks on the full
        # network round trip (transcribe + synthesize) plus playback.
        threading.Thread(
            target=self._send_and_report, args=(audio_bytes, follow_up), daemon=True
        ).start()

    def _send_and_report(self, audio_bytes: bytes, follow_up: bool = False) -> None:
        answered = failed = False
        try:
            try:
                if self._client is None:
                    self._client = connect_to_server(self._server_url)
                events = self._client.send_utterance(audio_bytes, follow_up=follow_up)
            except (OSError, WebSocketException, ValueError, KeyError) as exc:
                print(f"Disconnected ({exc}); will reconnect on next utterance")
                self._client = None
                failed = True
                return

            player = Player()
            sentence = 0
            try:
                for kind, payload in events:
                    if kind == "transcript":
                        print(f"Transcript: {payload}")
                    elif kind == "response_text":
                        answered = True
                        print(f"Response: {payload}")
                    elif kind == "sample_rate":
                        player.start_sentence(sentence, payload)
                        sentence += 1
                    elif kind == "audio":
                        answered = True
                        player.write(payload)
                    elif kind == "error":
                        failed = True
                        print(f"Error: {payload}")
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
                try:
                    try:
                        player.wait_done(None)  # lets the last piece finish playing
                    finally:
                        player.close()
                except Exception as exc:  # noqa: BLE001 - a broken device mustn't block listening
                    print(f"Speaker error ({exc})")
        finally:
            # Only an answer opens a conversation window; a failure before one
            # goes back to needing the wake word, and a turn that ended with
            # nothing to say (a blank follow-up) keeps the window it had.
            if answered:
                self._listener.mark_sending_finished()
            elif failed:
                self._listener.mark_sending_failed()
            else:
                self._listener.mark_sending_finished(answered=False)

    def _discard_client(self) -> None:
        client, self._client = self._client, None
        try:
            client.close()
        except Exception:  # noqa: BLE001 - already broken; closing is best effort
            pass

    def _listen_forever(self) -> None:
        backoff_seconds = 1.0
        while True:
            got_any_chunk = False
            try:
                for chunk in listen_chunks(chunk_samples=CHUNK_SAMPLES, sample_rate=SAMPLE_RATE):
                    got_any_chunk = True
                    try:
                        self._listener.process_chunk(chunk)
                    except Exception as exc:  # noqa: BLE001 - keep the mic thread alive at all costs
                        print(f"Warning: error processing audio chunk ({exc}); still listening")
            except Exception as exc:
                # listen_chunks itself failed (e.g. device disconnected,
                # stream creation error) - the mic thread would otherwise
                # die silently here, leaving the app permanently deaf while
                # the tray icon still shows "listening". Retry with bounded
                # backoff instead; reset the backoff once the stream had
                # been delivering chunks (a real, if transient, failure)
                # rather than failing immediately (e.g. no device at all).
                if got_any_chunk:
                    backoff_seconds = 1.0
                print(f"Warning: audio capture failed ({exc}); retrying in {backoff_seconds:.0f}s")
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 30.0)

    def run(self) -> None:
        threading.Thread(target=self._listen_forever, daemon=True).start()
        self._icon.run()


if __name__ == "__main__":
    wake_models = [
        OpenWakeWordModel(os.path.join(MODELS_DIR, "hey_friday.onnx"), "hey_friday"),
        OpenWakeWordModel(os.path.join(MODELS_DIR, "friday.onnx"), "friday"),
    ]
    # Defaults to the backend on Mindforge; FRIDAY_SERVER_URL overrides it
    # (e.g. ws://localhost:8000/ws/session for local development).
    FridayApp(
        server_url=os.environ.get("FRIDAY_SERVER_URL", SERVER_URL),
        wake_models=wake_models,
    ).run()
