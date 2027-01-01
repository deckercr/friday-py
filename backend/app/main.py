import os
import ssl
from dataclasses import replace
from pathlib import Path

import uvicorn
from fastapi.staticfiles import StaticFiles

from app.activity import TurnActivity
from app.avatar import AVATAR_PATH, Avatars, avatar_router
from app.backups import Backups, backups_router, default_backup_dir
from app.files import Shelf, files_router
from app.screen import ScreenAsks, screen_router
from app.heat import heat_router
from app.llm import DEFAULT_MODEL, DEFAULT_URL, StrataChat
from app.logging_setup import configure_logging
from app.memory import build_memory
from app.memory.embedder import DEFAULT_EMBED_URL
from app.pages import FreshPages
from app.pairing import Pairing, RequireKey, devices_router
from app.conscience import Conscience, conscience_router
from app.qwen import HoldBox, qwen_router
from app.server import create_app
from app.services import ServiceChecks, services_router
from app.settings import SETTINGS_PATH, Settings, settings_router
from app.status import SystemStatus, status_router
from app.stt import SpeechToText
from app.identity import PeopleCache
from app.tools import ToolBox
from app.tools.clock import current_time_tool
from app.tools.mute import mute_tool
from app.tools.people import look_up_person_tool, people_tools
from app.tools.reading import reading_tools
from app.tools.qwen import QwenWork, qwen_tools
from app.tools.voice import voice_tools
from app.tools.weather import OpenMeteo, weather_tool
from app.tts import TextToSpeech
from app.voice import FallbackVoice
from app.voiceid import VoiceId, VoiceIdClient
from app.voice_client import DEFAULT_URL as DEFAULT_VOICE_URL
from app.voice_client import VoiceServerTTS

BASE_DIR = Path(__file__).resolve().parent.parent
# In-progress transcripts while a streamed turn is spoken; the final one stays on small.en.
PARTIAL_STT_MODEL = "tiny.en"
DEFAULT_VOICEID_URL = "http://127.0.0.1:8082"


def build_app(pairing: Pairing | None = None):
    stt = SpeechToText()
    partial_stt = SpeechToText(PARTIAL_STT_MODEL)
    piper = TextToSpeech(model_path=str(BASE_DIR / "models" / "en_GB-southern_english_female-low.onnx"))
    settings = Settings(SETTINGS_PATH)
    open_meteo = OpenMeteo()
    voice_server = VoiceServerTTS(os.environ.get("FRIDAY_VOICE_URL", DEFAULT_VOICE_URL))
    tts = FallbackVoice(voice_server, piper, settings)
    llm = StrataChat(
        base_url=os.environ.get("FRIDAY_LLM_URL", DEFAULT_URL),
        model=os.environ.get("FRIDAY_LLM_MODEL", DEFAULT_MODEL),
    )
    activity = TurnActivity(box=HoldBox())
    work = QwenWork()
    memory = build_memory(
        os.environ.get("FRIDAY_DATABASE_URL"),
        os.environ.get("FRIDAY_EMBED_URL", DEFAULT_EMBED_URL),
        llm=llm,
        activity=activity,
    )
    if memory is not None:
        memory.worker.start()
        if memory.extractor is not None:
            memory.extractor.start()
    voiceid_url = os.environ.get("FRIDAY_VOICEID_URL", DEFAULT_VOICEID_URL)
    voiceid = None
    if memory is not None and memory.voiceprints is not None:
        voiceid = VoiceId(
            VoiceIdClient(voiceid_url), memory.voiceprints,
            levels=memory.voicelevels.for_person if memory.voicelevels is not None else None,
        )
    people = PeopleCache(memory.store) if memory is not None else None
    conscience = Conscience(llm)
    shelf, screen_asks = Shelf(), ScreenAsks()
    app = create_app(
        stt, tts, llm,
        archive=memory.archive if memory is not None else None,
        recall=memory.recall if memory is not None else None,
        activity=activity,
        corrector=memory.corrector if memory is not None else None,
        partial_stt=partial_stt,
        voiceid=voiceid,
        voiceprints=memory.voiceprints if memory is not None else None,
        store=memory.store if memory is not None else None,
        # Every tool is reasoned about before it is called: she fakes fewer of them that way.
        tools=ToolBox([replace(tool, thinks=True) for tool in (
            *qwen_tools(work, people),
            mute_tool(), *reading_tools(), current_time_tool(), weather_tool(settings, open_meteo),
            *(voice_tools(memory.voiceprints, memory.voicelevels, memory.voiceprints.person_name)
              if memory is not None and memory.voiceprints is not None
              and memory.voicelevels is not None else []),
            *([look_up_person_tool(memory.recall)] if memory is not None else []),
            *(people_tools(memory.store, people)
              if memory is not None and people is not None else []),
        )], work=work),
        people=people,
        conscience=conscience,
        shelf=shelf, screen_asks=screen_asks,
    )
    app.include_router(conscience_router(conscience))
    app.include_router(files_router(shelf))
    app.include_router(screen_router(screen_asks))
    app.include_router(status_router(SystemStatus()))
    app.include_router(heat_router(tts))
    app.include_router(settings_router(settings, places=open_meteo.search))
    app.include_router(services_router(ServiceChecks(
        os.environ.get("FRIDAY_LLM_URL", DEFAULT_URL),
        os.environ.get("FRIDAY_VOICE_URL", DEFAULT_VOICE_URL),
        os.environ.get("FRIDAY_EMBED_URL", DEFAULT_EMBED_URL),
        os.environ.get("FRIDAY_DATABASE_URL"),
        voiceid_url,
    )))
    home = Path.home()
    app.include_router(backups_router(Backups(
        default_backup_dir(),
        os.environ.get("FRIDAY_DATABASE_URL"),
        BASE_DIR.parent,
        home / ".config" / "systemd" / "user",
        home / ".config" / "friday" / "backup.env",
        home / ".local" / "state" / "friday" / "restore-status.json",
    )))
    app.include_router(avatar_router(Avatars(AVATAR_PATH.parent, AVATAR_PATH.name, settings)))
    app.include_router(devices_router(pairing or Pairing()))
    app.include_router(qwen_router(work=work))
    app.mount("/app", FreshPages(directory=str(BASE_DIR.parent / "frontend" / "app"), html=True), name="app")
    app.mount("/", StaticFiles(directory=str(BASE_DIR.parent / "frontend"), html=True), name="frontend")
    return app


def serve(app, pairing: Pairing | None = None, run=uvicorn.run) -> None:
    """On the network only encrypted and for paired devices (see
    app/pairing.py). With nothing paired, or the pairing lost, only this
    machine itself is answered, without a key."""
    pairing = pairing or Pairing()
    if pairing.closed:
        try:
            ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(pairing.cert, pairing.key)
        except OSError as problem:
            # Still locked: losing a file never opens the door.
            raise SystemExit(
                f"Friday stays closed: her certificate can't be used ({problem}). Delete cert.pem and key.pem in "
                f"{pairing.folder} if they are there, then run client/pair.py on the laptop to make new ones.") from None
        run(RequireKey(app, pairing), host=os.environ.get("FRIDAY_HOST", "127.0.0.1"), port=8000,
            ssl_certfile=str(pairing.cert), ssl_keyfile=str(pairing.key))
        return
    print("No device is paired: answering on 127.0.0.1 only. Pair one with client/pair.py, then restart.", flush=True)
    run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    configure_logging()
    paired = Pairing()
    serve(build_app(paired), paired)
