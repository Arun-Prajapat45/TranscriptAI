import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
import uuid
import threading
import time
from flask import Flask, request, jsonify, render_template
from pydub import AudioSegment
import numpy as np

# ===== Models & libraries =====
import whisper
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.cluster import AgglomerativeClustering
from transformers import pipeline          # NEW

app = Flask(__name__)

# Shared task store
tasks = {}
tasks_lock = threading.Lock()

# ----- One‑time model loads -----
whisper_model = whisper.load_model("base")
encoder        = VoiceEncoder()
summarizer     = pipeline("summarization", model="facebook/bart-large-cnn")   # NEW


def transcribe_function(task_id, wav_path):
    """Background worker that does diarization → transcription → summary."""
    with tasks_lock:
        tasks[task_id]["status"] = "Running diarization..."
    try:
        # 1)  Diarization ----------------------------------------------------
        wav = preprocess_wav(wav_path)

        with tasks_lock:
            if tasks[task_id]["cancelled"]:
                tasks[task_id]["status"] = "Cancelled"
                return

        embeddings, timestamps, *_ = encoder.embed_utterance(
            wav, return_partials=True, rate=8
        )
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        THRESHOLD = 0.15
        if embeddings.shape[0] == 1:
            labels = np.array([0])
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None, distance_threshold=THRESHOLD
            )
            clustering.fit(embeddings)
            labels = clustering.labels_

        diarization_segments = []
        current_label = labels[0]
        seg_start = timestamps[0][0]

        for i in range(1, len(labels)):
            with tasks_lock:
                if tasks[task_id]["cancelled"]:
                    tasks[task_id]["status"] = "Cancelled"
                    return
            if labels[i] != current_label:
                seg_end = timestamps[i - 1][1]
                diarization_segments.append((seg_start, seg_end, "Participant"))
                current_label = labels[i]
                seg_start = timestamps[i][0]
        seg_end = timestamps[-1][1]
        diarization_segments.append((seg_start, seg_end, "Participant"))

        # 2)  Whisper transcription -----------------------------------------
        with tasks_lock:
            tasks[task_id]["status"] = "Running transcription..."

        whisper_result = whisper_model.transcribe(
            wav_path,
            # word_timestamps=True   # <-- uncomment if you ever want karaoke‑style
        )
        transcript_segments = []
        for seg in whisper_result["segments"]:
            with tasks_lock:
                if tasks[task_id]["cancelled"]:
                    tasks[task_id]["status"] = "Cancelled"
                    return

            midpoint = 0.5 * (seg["start"] + seg["end"])
            assigned_speaker = None
            min_diff = float("inf")
            for d_start, d_end, speaker_label in diarization_segments:
                diff = abs(midpoint - 0.5 * (d_start + d_end))
                if diff < min_diff:
                    min_diff = diff
                    assigned_speaker = speaker_label
            if assigned_speaker is None:
                assigned_speaker = "Participant"

            # NOTE the added "end" key -------------------v
            transcript_segments.append(
                {
                    "speaker": assigned_speaker,
                    "text": seg["text"].strip(),
                    "start": seg["start"],
                    "end": seg["end"],               # NEW (needed for live highlight)
                }
            )

        # 3)  Summarization --------------------------------------------------
        with tasks_lock:
            tasks[task_id]["status"] = "Running summarization..."

        full_text = " ".join(s["text"] for s in transcript_segments)
        summary_text = summarizer(
            full_text, max_length=150, min_length=30, do_sample=False
        )[0]["summary_text"]

        # 4)  Done -----------------------------------------------------------
        with tasks_lock:
            tasks[task_id]["result"] = {
                "segments": transcript_segments,
                "summary": summary_text,
            }
            tasks[task_id]["status"] = "SUCCESS"

    except Exception as e:
        with tasks_lock:
            tasks[task_id]["status"] = f"Error: {str(e)}"


# ------------------ Flask routes ------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "audio_file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    audio_file = request.files["audio_file"]
    if audio_file.filename == "":
        return jsonify({"error": "File has no name."}), 400

    temp_dir = "temp_audio"
    os.makedirs(temp_dir, exist_ok=True)
    uploaded_path = os.path.join(temp_dir, audio_file.filename)
    audio_file.save(uploaded_path)

    # Convert to 16 kHz mono WAV
    base_name = os.path.splitext(audio_file.filename)[0]
    wav_path = os.path.join(temp_dir, base_name + ".wav")
    try:
        audio_seg = AudioSegment.from_file(uploaded_path)
        audio_seg.set_frame_rate(16000).set_channels(1).export(wav_path, format="wav")
    except Exception as e:
        return jsonify({"error": f"Error converting file to WAV: {e}"}), 500

    # Spin up background task
    task_id = str(uuid.uuid4())
    with tasks_lock:
        tasks[task_id] = {
            "thread":     None,
            "result":     None,
            "status":     "Pending",
            "cancelled":  False,
        }
    thread = threading.Thread(target=transcribe_function, args=(task_id, wav_path))
    with tasks_lock:
        tasks[task_id]["thread"] = thread
    thread.start()

    return jsonify({"task_id": task_id}), 202


@app.route("/task_status/<task_id>")
def task_status(task_id):
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            return jsonify({"state": "UNKNOWN", "status": "Task not found"}), 404
        return jsonify(
            {
                "task_id": task_id,
                "state": task["status"],
                "result": task["result"],
            }
        )


@app.route("/cancel/<task_id>", methods=["POST"])
def cancel_task(task_id):
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            return jsonify({"error": "Task not found"}), 404
        task["cancelled"] = True
        task["status"] = "Cancelled"
    return jsonify({"status": "cancelled", "task_id": task_id})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
