import io
import wave
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.config import UPLOAD_DIR
from app.main import app
from app.services.audio_analyzer import audio_analyzer
from app.services.database import get_all_fact_checks, init_db
from app.services.fact_checker import matcher
from app.services.image_forensics import forensics
from app.services.ocr_service import ocr
from app.services.text_classifier import classifier
from app.services.video_analyzer import video_analyzer
from app.training.train_models import train_and_seed


def setup_module():
    init_db()
    train_and_seed()
    classifier.load_or_train()
    matcher.reload_cache()


def _create_test_image(path: Path, text: str) -> None:
    img = Image.new("RGB", (760, 220), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([20, 20, 740, 120], fill=(240, 240, 240))
    draw.text((40, 48), text, fill=(0, 0, 0), font=font)
    img.save(path, "JPEG", quality=95)


def _create_test_wav(path: Path, duration_sec: float = 1.5, freq: float = 440.0) -> None:
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.35 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _create_test_mp4(path: Path, headline: str) -> None:
    width, height = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    for i in range(15):
        frame = np.full((height, width, 3), 245, dtype=np.uint8)
        cv2.rectangle(frame, (20, 240), (620, 320), (20, 20, 180), -1)
        cv2.putText(frame, headline, (35, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.circle(frame, (80 + i * 20, 120), 25, (40, 120, 40), -1)
        writer.write(frame)
    writer.release()


def test_fact_checker_and_db():
    checks = get_all_fact_checks()
    assert len(checks) >= 10
    hit = matcher.match("Federal Reserve ordering commercial banks to freeze private withdrawals")
    assert hit is not None
    assert hit["verdict"] == "False"


def test_text_ensemble_classifier():
    fake = classifier.analyze("SHOCKING BOMBSHELL: 5G towers radiating citizens with bioweapons! Share before deleted!")
    real = classifier.analyze("Federal Reserve holds benchmark interest rate steady at 5.25 percent following policy meeting, according to Reuters.")

    assert fake["risk_level"] == "HIGH"
    assert fake["credibility_score"] < 45.0
    assert real["credibility_score"] >= 70.0
    assert "logistic_regression" in real["details"]["per_model_scores"]
    assert "complement_nb" in real["details"]["per_model_scores"]
    assert "linear_svc" in real["details"]["per_model_scores"]


def test_image_forensics_and_ocr():
    img_path = UPLOAD_DIR / "pytest_sample.jpg"
    ela_name = "pytest_ela.jpg"
    try:
        _create_test_image(img_path, "GLOBAL ECONOMIC REPORT")
        f_res = forensics.analyze_image(img_path, ela_name)
        assert f_res["tamper_score"] > 0
        assert f_res["ela_b64"].startswith("data:image/jpeg;base64,")

        o_res = ocr.extract_text(img_path)
        assert o_res["success"] is True
        assert "GLOBAL" in o_res["text"].upper()
    finally:
        for p in (img_path, UPLOAD_DIR / ela_name):
            if p.exists():
                p.unlink()


def test_audio_analyzer_pipeline():
    wav_path = UPLOAD_DIR / "pytest_tone.wav"
    try:
        _create_test_wav(wav_path)
        res = audio_analyzer.analyze_audio_file(wav_path)
        assert res["has_audio"] is True
        assert res["duration_seconds"] >= 1.4
        assert "spectral_flatness" in res["acoustic_metrics"]
    finally:
        if wav_path.exists():
            wav_path.unlink()


def test_video_analyzer_pipeline():
    vid_path = UPLOAD_DIR / "pytest_clip.mp4"
    try:
        _create_test_mp4(vid_path, "CENTRAL BANK HOLDS RATES")
        res = video_analyzer.analyze_video_file(vid_path, "pytestvid")
        assert res["success"] is True
        assert res["metadata"]["sampled_frames"] >= 1
        assert res["ela_b64"].startswith("data:image/jpeg;base64,")
    finally:
        if vid_path.exists():
            vid_path.unlink()
        for leftover in UPLOAD_DIR.glob("*pytestvid*"):
            leftover.unlink()


def test_fastapi_endpoints_all_modalities():
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 200

        # 1. Text endpoint
        r_text = client.post(
            "/api/analyze/text",
            json={
                "text": "Federal Reserve holds benchmark interest rate steady following policy meeting, according to Reuters.",
                "use_agents": False,
            },
        )
        assert r_text.status_code == 200
        assert r_text.json()["input_type"] == "text"

        # 2. Image endpoint
        img_path = UPLOAD_DIR / "pytest_api_img.jpg"
        _create_test_image(img_path, "SHOCKING MIRACLE CURE EXPOSED")
        with open(img_path, "rb") as f:
            r_img = client.post(
                "/api/analyze/image",
                files={"file": ("sample.jpg", f, "image/jpeg")},
                data={"use_agents": "false"},
            )
        img_path.unlink(missing_ok=True)
        assert r_img.status_code == 200
        assert r_img.json()["input_type"] == "image"

        # 3. Audio endpoint
        wav_path = UPLOAD_DIR / "pytest_api_aud.wav"
        _create_test_wav(wav_path)
        with open(wav_path, "rb") as f:
            r_aud = client.post(
                "/api/analyze/audio",
                files={"file": ("sample.wav", f, "audio/wav")},
                data={"context_text": "SHOCKING FAKE NEWS ALERT", "use_agents": "false"},
            )
        wav_path.unlink(missing_ok=True)
        assert r_aud.status_code == 200
        assert r_aud.json()["input_type"] == "audio"

        # 4. Video endpoint
        vid_path = UPLOAD_DIR / "pytest_api_vid.mp4"
        _create_test_mp4(vid_path, "BREAKING POLICY UPDATE")
        with open(vid_path, "rb") as f:
            r_vid = client.post(
                "/api/analyze/video",
                files={"file": ("sample.mp4", f, "video/mp4")},
                data={"use_agents": "false"},
            )
        vid_path.unlink(missing_ok=True)
        assert r_vid.status_code == 200
        assert r_vid.json()["input_type"] == "video"

        # 5. Stats & History
        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["total_scanned"] >= 4
