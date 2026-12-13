"""Fetch verified ONNX weights and original MNIST test examples on first use."""
import gzip
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort


def fetch(url, digest):
    path = Path(".cache") / url.split("/")[-1]
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    if not path.exists():
        path.write_bytes(content)
    return content


def load():
    raw = "https://raw.githubusercontent.com/"
    model = fetch(raw + "microsoft/onnxruntime/main/onnxruntime/test/testdata/mnist.onnx",
                  "2f06e72de813a8635c9bc0397ac447a601bdbfa7df4bebc278723b958831c9bf")
    base = raw + "fgnt/mnist/master/t10k-"
    images = fetch(base + "images-idx3-ubyte.gz",
                   "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6")
    labels = fetch(base + "labels-idx1-ubyte.gz",
                   "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6")
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return (session, np.frombuffer(gzip.decompress(images), np.uint8, offset=16).reshape(-1, 28, 28),
            np.frombuffer(gzip.decompress(labels), np.uint8, offset=8))


def predict(session, image):
    x = image.astype(np.float32).reshape(1, 1, 28, 28) / 255
    scores = session.run(None, {session.get_inputs()[0].name: x})[0].reshape(10)
    return int(scores.argmax())


def address(session, image):
    """Read a 28×56 label with one MNIST cell per digit, tens first."""
    if image.shape != (28, 56):
        raise ValueError("Expected two side-by-side 28×28 digit cells")
    left, right = np.hsplit(image, 2)
    return 10 * predict(session, left) + predict(session, right)
