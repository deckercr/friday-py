import numpy as np
import onnxruntime as ort

from voiceid_server.features import fbank

MODEL_NAME = "wespeaker-resnet34-LM"


class OnnxEmbedder:
    model_name = MODEL_NAME

    def __init__(self, model_path: str, threads: int = 2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            model_path, options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._output = self._session.get_outputs()[0].name

    def embed(self, pcm: bytes) -> np.ndarray:
        feats = fbank(pcm)[None].astype(np.float32)  # [1, T, 80]
        out = self._session.run([self._output], {self._input: feats})[0]
        vec = np.asarray(out[0], dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)
