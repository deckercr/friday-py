import os

import uvicorn

from voiceid_server.app import create_app
from voiceid_server.embedder import OnnxEmbedder

DEFAULT_MODEL = "~/models/voiceid/voxceleb_resnet34_LM.onnx"


def main() -> None:
    path = os.path.expanduser(os.environ.get("FRIDAY_VOICEID_MODEL", DEFAULT_MODEL))
    embedder = OnnxEmbedder(path, threads=2)
    uvicorn.run(create_app(embedder), host="127.0.0.1", port=8082)


if __name__ == "__main__":
    main()
