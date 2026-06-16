import os
# Environment tweaks for performance & suppress warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
import hashlib

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from functools import wraps
import librosa
import numpy as np
from faster_whisper import WhisperModel
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.cluster import AgglomerativeClustering
from transformers import pipeline
import json
import urllib.request
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=groq_api_key) if groq_api_key else None
api_key = os.getenv("API_KEY")

app = Flask(__name__)

# Cache directory (persistent file-based cache)
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# In-memory task store
tasks = {}
tasks_lock = threading.Lock()

def update_task(task_id, status=None, progress=None, state=None):
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            return
        if status is not None:
            task["status"] = status
        if progress is not None:
            task["progress"] = progress
        if state is not None:
            task["state"] = state

# ----- API Authentication decorator -----
def require_api_key(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        token = request.headers.get("X-API-Key")
        if not token:
            print("API request rejected: Missing X-API-Key header")
            return jsonify({"error": "Missing X-API-Key header"}), 401
        if token != api_key:
            print(f"API request rejected: Invalid API key provided")
            return jsonify({"error": "Invalid API Key"}), 401
        return f(*args, **kwargs)
    return decorated_function

# ----- URL Extraction helper -----
def extract_audio_url_from_query(provided_url):
    """
    Extract the actual audio file URL from query parameters.
    Supports: ?fileurl=, ?file=, ?audio=, ?id=
    """
    parsed = urlparse(provided_url)
    query_params = parse_qs(parsed.query)
    
    # Check for various parameter names
    for param_name in ["fileurl", "file", "audio", "id"]:
        if param_name in query_params:
            file_path = query_params[param_name][0]
            # If it's not a full URL, assume it's a relative path and reconstruct
            if not file_path.startswith("http"):
                # Reconstruct URL with the file path
                base_url = f"{parsed.scheme}://{parsed.netloc}"
                # Remove any leading slashes and reconstruct
                file_path = file_path.lstrip("/")
                return f"{base_url}/{file_path}"
            return file_path
    
    # If no query parameter found, return original URL
    return provided_url

# ----- Helper: overlapping chunks -----
def make_overlapping_chunks(audio, chunk_ms=30000, overlap_ms=5000):
    chunks = []
    start = 0
    length = len(audio)
    while start < length:
        end = min(start + chunk_ms, length)
        chunks.append((audio[start:end], start / 1000.0))
        start += chunk_ms - overlap_ms
    return chunks

# ----- Load models once -----
device = "cuda" if False else "cpu"  # change to True if GPU available
model_name = "small"
compute_type = "int8"
whisper_model = WhisperModel(
    model_name,
    device=device,
    compute_type=compute_type,
    cpu_threads=4
)
encoder     = VoiceEncoder()
summarizer  = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    framework="pt",
    device=0 if device=="cuda" else -1
)

def load_audio_numpy(audio_path, target_sr=16000):
    try:
        audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if audio.size == 0:
            raise Exception("Loaded audio contains no samples")
        return audio, sr
    except Exception as e:
        raise Exception(f"Could not load audio file with librosa: {e}")


def make_overlapping_np_chunks(audio, sample_rate, chunk_sec=30, overlap_sec=5):
    chunk_length = int(chunk_sec * sample_rate)
    overlap_length = int(overlap_sec * sample_rate)
    chunks = []
    start = 0
    length = len(audio)
    while start < length:
        end = min(start + chunk_length, length)
        chunks.append((audio[start:end], start / sample_rate))
        if end == length:
            break
        start += chunk_length - overlap_length
    return chunks


def run_chunk(args):
    chunk, offset = args
    segments, _info = whisper_model.transcribe(
        chunk,
        language="en",
        beam_size=3,
        no_speech_threshold=0.1,
        word_timestamps=False
    )
    return [
        {"start": seg.start + offset, "end": seg.end + offset, "text": seg.text.strip()}
        for seg in segments
    ]


def transcribe_function(task_id, wav_path, cleanup_paths, audio_hash=None):
    
    update_task(task_id, status="Running diarization...", progress=10, state="RUNNING")
    try:
        # 1) Diarization
        audio_np, sr = load_audio_numpy(wav_path)
        wav = preprocess_wav(audio_np, source_sr=sr)
        with tasks_lock:
            if tasks[task_id]["cancelled"]:
                update_task(task_id, status="Cancelled", progress=0, state="CANCELLED")
                return

        embeddings, timestamps, *_ = encoder.embed_utterance(wav, return_partials=True, rate=8)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[0] < 2:
            labels = np.zeros(embeddings.shape[0], dtype=int)
        else:
            clustering = AgglomerativeClustering(n_clusters=2)
            clustering.fit(embeddings)
            labels = clustering.labels_

        roles = ["Speaker 1", "Speaker 2"]
        label_map = {}
        speaker_counter = 0
        diarization_segments = []
        current_label = labels[0]
        seg_start = timestamps[0][0]
        for i in range(1, len(labels)):
            with tasks_lock:
                if tasks[task_id]["cancelled"]:
                    update_task(task_id, status="Cancelled", progress=0, state="CANCELLED")
                    return
            if labels[i] != current_label:
                if current_label not in label_map:
                    speaker_counter += 1
                    role_name = roles[speaker_counter - 1] if speaker_counter <= 2 else f"Speaker {speaker_counter}"
                    label_map[current_label] = role_name
                speaker_name = label_map[current_label]
                seg_end = timestamps[i-1][1]
                diarization_segments.append((seg_start, seg_end, speaker_name))
                current_label = labels[i]
                seg_start = timestamps[i][0]
        if current_label not in label_map:
            speaker_counter += 1
            role_name = roles[speaker_counter - 1] if speaker_counter <= 2 else f"Speaker {speaker_counter}"
            label_map[current_label] = role_name
        diarization_segments.append((seg_start, timestamps[-1][1], label_map[current_label]))

        # 2) Chunk & parallel transcription
        update_task(task_id, status="Running transcription...", progress=20)

        olap_chunks = make_overlapping_np_chunks(audio_np, sr, 30, 5)
        jobs = [(chunk, offset) for chunk, offset in olap_chunks]

        all_segments = []
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as executor:
            for count, segs in enumerate(executor.map(run_chunk, jobs), start=1):
                all_segments.extend(segs)
                progress = 20 + int(55 * count / len(jobs))
                update_task(task_id, status=f"Transcribing chunk {count}/{len(jobs)}...", progress=progress)

        all_segments.sort(key=lambda x: (x["start"], x["end"]))
        filtered = []
        for seg in all_segments:
            if not seg["text"]:
                continue
            if filtered and seg["start"] < filtered[-1]["end"] - 0.1:
                if seg["end"] > filtered[-1]["end"]:
                    filtered[-1]["end"] = seg["end"]
                continue
            filtered.append(seg)

        transcript_segments = []
        for seg in filtered:
            mid = 0.5 * (seg["start"] + seg["end"])
            assigned = "Speaker 1"
            if diarization_segments:
                assigned = min(
                    diarization_segments,
                    key=lambda d: abs(mid - 0.5 * (d[0] + d[1]))
                )[2]
            transcript_segments.append({
                "speaker": assigned,
                "text": seg["text"],
                "start": seg["start"],
                "end": seg["end"]
            })

        update_task(task_id, status="Running LLM Analysis (Classification, Summary, Sentiment)...", progress=80)
        
        prompt_text = "Here is a transcript of a call. Please read the conversation flow and perform three tasks:\n1. Identify who is speaking each line: the 'Agent (A)' or the 'Client (C)'.\n2. Provide a concise summary of the call.\n3. Determine the overall sentiment of the call (e.g. Positive, Neutral, Negative).\n\nReturn ONLY a JSON object exactly in this format:\n{\n  \"labels\": [\"Agent (A)\", \"Client (C)\", ...],\n  \"summary\": \"Brief summary...\",\n  \"sentiment\": \"Positive\"\n}\n\nTranscript:\n"
        for i, seg in enumerate(transcript_segments):
            prompt_text += f"Line {i}: {seg['text']}\n"
            
        summary_text = "Summarization skipped due to LLM error."
        sentiment = "Neutral"

        try:
            if groq_client:
                chat_completion = groq_client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": prompt_text,
                        }
                    ],
                    model="llama-3.3-70b-versatile",
                    temperature=0
                )
                response_text = chat_completion.choices[0].message.content.strip()
                
                # Robust JSON extraction
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}')
                if start_idx != -1 and end_idx != -1:
                    json_str = response_text[start_idx:end_idx+1]
                    llm_data = json.loads(json_str)
                    
                    llm_labels = llm_data.get("labels", [])
                    if isinstance(llm_labels, list) and len(llm_labels) > 0:
                        for idx, seg in enumerate(transcript_segments):
                            role = llm_labels[idx] if idx < len(llm_labels) else llm_labels[-1]
                            if "Agent" in role or "A" in role:
                                transcript_segments[idx]["speaker"] = "Agent (A)"
                            else:
                                transcript_segments[idx]["speaker"] = "Client (C)"
                    else:
                        print("LLM JSON missing labels")
                        raise Exception("JSON missing labels")
                        
                    summary_text = llm_data.get("summary", summary_text)
                    sentiment = llm_data.get("sentiment", sentiment)
                else:
                    print("LLM did not return a valid JSON object:", response_text)
                    raise Exception("No valid JSON object found")
            else:
                print("GROQ_API_KEY is not configured properly.")
                raise Exception("No API key")
        except Exception as e:
            print("LLM Analysis failed, using fallback:", e)
            for seg in transcript_segments:
                if seg["speaker"] == "Speaker 1":
                    seg["speaker"] = "Agent (A)"
                elif seg["speaker"] == "Speaker 2":
                    seg["speaker"] = "Client (C)"
                else:
                    seg["speaker"] = "Agent (A)"

        with tasks_lock:
            tasks[task_id]["result"] = {"segments": transcript_segments, "summary": summary_text, "sentiment": sentiment}
        update_task(task_id, status="Complete", progress=100, state="SUCCESS")

        # Save successful result to cache if an audio_hash was provided
        try:
            if audio_hash:
                cache_path = os.path.join(CACHE_DIR, f"{audio_hash}.json")
                payload = {
                    "cached": True,
                    "summary": summary_text,
                    "sentiment": sentiment,
                    "segments": transcript_segments
                }
                with open(cache_path, "w", encoding="utf-8") as cf:
                    json.dump(payload, cf, ensure_ascii=False)
                app.logger.info(f"Saved transcription result to cache: {cache_path}")
        except Exception as e:
            app.logger.exception(f"Failed to write cache file for {audio_hash}: {e}")

    except Exception as e:
        update_task(task_id, status=f"Error: {e}", progress=100, state="FAILED")
    finally:
        update_task(task_id, status="Cleaning up temporary files...", progress=95)
        for path in list(dict.fromkeys(cleanup_paths)):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/v1/transcribe-url", methods=["POST"])
@require_api_key
def api_transcribe_url():
    """
    Production API endpoint for transcription via audio URL.
    
    Request headers:
        X-API-Key: Your API key
    
    Request body:
        {
            "audio_url": "https://cloud.voxkonnect.com/?fileurl=RECORDINGS/MP3/file.mp3"
        }
    
    Response:
        {
            "task_id": "abc123",
            "status": "queued"
        }
    """
    try:
        data = request.get_json()
        if not data or "audio_url" not in data:
            return jsonify({"error": "Missing 'audio_url' in request body"}), 400
        
        audio_url = data.get("audio_url", "").strip()
        if not audio_url:
            return jsonify({"error": "'audio_url' cannot be empty"}), 400
        
        print(f"Incoming API transcription request: {audio_url}")
        
        # Extract actual audio URL from query parameters if needed
        actual_url = extract_audio_url_from_query(audio_url)
        
        # Validate URL scheme
        parsed_url = urlparse(actual_url)
        if parsed_url.scheme not in ("http", "https"):
            return jsonify({"error": "Only HTTP/HTTPS URLs are supported"}), 400
        
        # Create temp directory
        temp_dir = "temp_audio"
        os.makedirs(temp_dir, exist_ok=True)
        
        # Generate filename
        filename = os.path.basename(parsed_url.path)
        if not filename:
            filename = f"audio_{uuid.uuid4().hex}.mp3"
        filename = secure_filename(filename)
        upload_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}_{filename}")
        
        # Download the audio file
        try:
            download_remote_file(actual_url, upload_path, timeout=60)
            print(f"got remote audio successfully")
        except Exception as e:
            return jsonify({"error": f"Failed to download audio from URL: {e}"}), 500
        
        # Compute SHA-256 hash
        def compute_sha256(path, chunk_size=8192):
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()
        
        try:
            audio_hash = compute_sha256(upload_path)
            print(f"Audio hash: {audio_hash}")
        except Exception as e:
            app.logger.exception(f"Failed to compute SHA-256 for {upload_path}: {e}")
            audio_hash = None
        
        # Check cache
        if audio_hash:
            cache_file = os.path.join(CACHE_DIR, f"{audio_hash}.json")
            if os.path.exists(cache_file):
                try:
                    with open(cache_file, "r", encoding="utf-8") as cf:
                        cached_data = json.load(cf)
                    cached_data["cached"] = True
                    
                    task_id = str(uuid.uuid4())
                    with tasks_lock:
                        tasks[task_id] = {
                            "thread": None,
                            "result": cached_data,
                            "state": "SUCCESS",
                            "status": "Complete (cached)",
                            "progress": 100,
                            "cancelled": False,
                            "cleanup_paths": [upload_path]
                        }
                    
                    # Cleanup the upload file since we won't process it
                    try:
                        if os.path.exists(upload_path):
                            os.remove(upload_path)
                    except Exception:
                        pass
                    
                    app.logger.info(f"Cache hit for {audio_hash}, returning cached task {task_id}")
                    print(f"Task created: {task_id}")
                    return jsonify({"task_id": task_id, "status": "Complete (cached)", "progress": 100}), 200
                except Exception as e:
                    app.logger.exception(f"Failed to load cache file {cache_file}: {e}")
        
        # Create new task
        task_id = str(uuid.uuid4())
        cleanup_paths = [upload_path]
        with tasks_lock:
            tasks[task_id] = {
                "thread": None,
                "result": None,
                "state": "PENDING",
                "status": "Queued",
                "progress": 0,
                "cancelled": False,
                "cleanup_paths": cleanup_paths
            }
        
        # Start transcription thread
        thread = threading.Thread(target=transcribe_function, args=(task_id, upload_path, cleanup_paths, audio_hash))
        with tasks_lock:
            tasks[task_id]["thread"] = thread
        thread.start()
        
        print(f"Task created: {task_id}")
        return jsonify({"task_id": task_id, "status": "queued"}), 202
    
    except Exception as e:
        app.logger.exception(f"Unexpected error in /api/v1/transcribe-url: {e}")
        return jsonify({"error": f"Internal server error: {e}"}), 500

def download_remote_file(url, dest_path, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise Exception(f"Failed to download file, status {resp.status}")
        with open(dest_path, "wb") as out_file:
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                out_file.write(chunk)

@app.route("/transcribe", methods=["POST"])
def transcribe():
    audio_url = request.form.get("audio_url", "").strip()
    audio_file = request.files.get("audio_file")

    if not audio_url and (not audio_file or audio_file.filename == ""):
        return jsonify({"error": "No audio file or URL provided"}), 400

    temp_dir = "temp_audio"
    os.makedirs(temp_dir, exist_ok=True)

    upload_path = None
    filename = None

    if audio_url:
        parsed_url = urlparse(audio_url)
        if parsed_url.scheme not in ("http", "https"):
            return jsonify({"error": "Only HTTP/HTTPS URLs are supported"}), 400
        filename = os.path.basename(parsed_url.path)
        if not filename:
            filename = f"audio_{uuid.uuid4().hex}.mp3"
        filename = secure_filename(filename)
        upload_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}_{filename}")
        try:
            download_remote_file(audio_url, upload_path)
        except Exception as e:
            return jsonify({"error": f"Failed to download remote audio: {e}"}), 500
    else:
        f = audio_file
        if f.filename == "":
            return jsonify({"error": "Filename empty"}), 400
        filename = secure_filename(f.filename)
        upload_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}_{filename}")
        f.save(upload_path)

    # Compute SHA-256 of the uploaded/downloaded audio before any processing
    def compute_sha256(path, chunk_size=8192):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    try:
        audio_hash = compute_sha256(upload_path)
    except Exception as e:
        app.logger.exception(f"Failed to compute SHA-256 for {upload_path}: {e}")
        audio_hash = None

    # Check cache
    if audio_hash:
        cache_file = os.path.join(CACHE_DIR, f"{audio_hash}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as cf:
                    cached_data = json.load(cf)
                # Ensure cached flag present
                cached_data["cached"] = True

                task_id = str(uuid.uuid4())
                with tasks_lock:
                    tasks[task_id] = {
                        "thread": None,
                        "result": cached_data,
                        "state": "SUCCESS",
                        "status": "Complete (cached)",
                        "progress": 100,
                        "cancelled": False,
                        "cleanup_paths": [upload_path]
                    }

                # Cleanup the upload file since we won't process it
                try:
                    if os.path.exists(upload_path):
                        os.remove(upload_path)
                except Exception:
                    pass

                app.logger.info(f"Cache hit for {audio_hash}, returning cached task {task_id}")
                return jsonify({"task_id": task_id, "status": "Complete (cached)", "progress": 100}), 200
            except Exception as e:
                app.logger.exception(f"Failed to load cache file {cache_file}: {e}")

    task_id = str(uuid.uuid4())
    cleanup_paths = [upload_path]
    with tasks_lock:
        tasks[task_id] = {
            "thread": None,
            "result": None,
            "state": "PENDING",
            "status": "Queued",
            "progress": 0,
            "cancelled": False,
            "cleanup_paths": cleanup_paths
        }
    thread = threading.Thread(target=transcribe_function, args=(task_id, upload_path, cleanup_paths, audio_hash))
    with tasks_lock:
        tasks[task_id]["thread"] = thread
    thread.start()

    return jsonify({"task_id": task_id, "status": "Queued", "progress": 0}), 202

@app.route("/task_status/<task_id>")
def task_status(task_id):
    with tasks_lock:
        t = tasks.get(task_id)
        if not t:
            return jsonify({"state":"UNKNOWN","status":"Task not found"}), 404
        return jsonify({
            "task_id": task_id,
            "state": t["state"],
            "status": t["status"],
            "progress": t.get("progress", 0),
            "result": t["result"]
        })

@app.route("/cancel/<task_id>", methods=["POST"])
def cancel(task_id):
    with tasks_lock:
        t = tasks.get(task_id)
        if not t:
            return jsonify({"error":"Task not found"}),404
        t["cancelled"] = True
        t["state"] = "CANCELLED"
        t["status"] = "Cancelled"
        t["progress"] = 0
    return jsonify({"status":"cancelled","task_id":task_id})
    

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
