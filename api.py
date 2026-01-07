import io
import os
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import librosa
import soundfile as sf
from tensorflow.keras.models import load_model
from skimage.transform import resize

MODEL_PATH = os.path.join(os.path.dirname(__file__), "openmicTR_resnet50.h5")
SAMPLE_RATE = 22050  # use 22050 as in your script
DURATION = 3.0      # seconds to pad/trim to (3s)
N_MELS = 128
IMG_SIZE = 224
PROB_THRESHOLD = 0.1

# List of 20 instrument names (order matters; matches model output indices)
instrument_names = [
    'accordion', 'banjo', 'bass', 'cello', 'clarinet', 'cymbals', 'drums',
    'flute', 'guitar', 'mallet_percussion', 'mandolin', 'organ', 'piano',
    'saxophone', 'synthesizer', 'trombone', 'trumpet', 'ukulele', 'violin', 'voice'
]

app = Flask(__name__)
CORS(app)

print("Starting API, loading model...")
try:
    model = load_model(MODEL_PATH)
    print("Model loaded from", MODEL_PATH)
except Exception as e:
    model = None
    print("Failed to load model:", e)


def preprocess_audio_file(file_bytes, sr=SAMPLE_RATE, duration=DURATION):
    # read audio bytes (supports many formats via soundfile)
    data, file_sr = sf.read(io.BytesIO(file_bytes))
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    # resample if needed
    if file_sr != sr:
        data = librosa.resample(data.astype(float), orig_sr=file_sr, target_sr=sr)
    # pad or truncate
    target_len = int(sr * duration)
    if len(data) < target_len:
        data = np.pad(data, (0, target_len - len(data)))
    else:
        data = data[:target_len]
    # mel spectrogram (N_MELS)
    mel = librosa.feature.melspectrogram(y=data, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # resize to IMG_SIZE x IMG_SIZE
    mel_resized = resize(mel_db, (IMG_SIZE, IMG_SIZE), anti_aliasing=True)
    # normalize to [0,1]
    mel_norm = (mel_resized - mel_resized.min()) / (mel_resized.max() - mel_resized.min() + 1e-8)
    # 3 channels
    mel_3ch = np.stack([mel_norm] * 3, axis=-1)
    mel_3ch = mel_3ch.astype(np.float32)
    mel_batch = np.expand_dims(mel_3ch, axis=0)
    return mel_batch


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded on server"}), 500
    if "file" not in request.files:
        return jsonify({"error": "No file part (use form name 'file')"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    try:
        data = file.read()
        x = preprocess_audio_file(data)
        preds = model.predict(x)[0]
        preds = preds.flatten()
        # full label-prob list
        full = [{"index": int(i), "label": instrument_names[i], "score": float(s)} for i, s in enumerate(preds)]
        # top-5 (no threshold) for quick view
        topk = sorted(full, key=lambda x: x["score"], reverse=True)[:5]
        # detected above threshold
        detected = [p for p in full if p["score"] > PROB_THRESHOLD]
        return jsonify({"predictions": full, "topk": topk, "detected": detected})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
