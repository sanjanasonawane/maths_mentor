import io
import os
from dataclasses import dataclass
import tempfile

import numpy as np
from dotenv import load_dotenv
import pytesseract
import whisper
from PIL import Image
from pydub import AudioSegment

load_dotenv()

OCR_THRESHOLD = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.6"))
ASR_THRESHOLD = float(os.getenv("ASR_CONFIDENCE_THRESHOLD", "0.6"))


@dataclass
class TextResult:
    text: str
    confidence: float
    needs_hitl: bool
    notes: str = ""


def handle_text_input(raw_text: str) -> TextResult:
    cleaned = raw_text.strip()
    conf = 1.0 if cleaned else 0.0
    return TextResult(text=cleaned, confidence=conf, needs_hitl=conf < 0.1)


def run_ocr(image_bytes: bytes) -> TextResult:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    words = data.get("text", [])
    confs = data.get("conf", [])
    text = " ".join([w for w in words if w.strip()])
    numeric_confs = [float(c) for c in confs if isinstance(c, (int, float, str)) and str(c).replace(".", "", 1).isdigit()]
    confidence = float(np.mean(numeric_confs) / 100) if numeric_confs else 0.0
    needs_hitl = confidence < OCR_THRESHOLD or not text.strip()
    return TextResult(text=text.strip(), confidence=confidence, needs_hitl=needs_hitl, notes="OCR extracted text.")


def _load_whisper_model():
    # Lazy load to avoid startup cost
    return whisper.load_model("base")


def run_asr(audio_bytes: bytes) -> TextResult:
    # Convert to wav for whisper
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio.export(tmp.name, format="wav")
        tmp_path = tmp.name

    model = _load_whisper_model()
    result = model.transcribe(tmp_path)
    os.remove(tmp_path)
    transcript = result.get("text", "").strip()
    segments = result.get("segments", [])
    if segments:
        clarity_scores = [1 - seg.get("no_speech_prob", 0) for seg in segments]
        confidence = float(np.mean(clarity_scores))
    else:
        confidence = 0.0
    needs_hitl = confidence < ASR_THRESHOLD or not transcript
    return TextResult(text=transcript, confidence=confidence, needs_hitl=needs_hitl, notes="ASR transcript.")
