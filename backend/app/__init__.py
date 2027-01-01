import os

# onnxruntime (loaded by Piper and faster-whisper) reports its use to Microsoft unless told not to.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
