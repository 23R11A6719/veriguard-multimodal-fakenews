import csv
import io
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agents.orchestrator import orchestrator
from app.config import STATIC_DIR, SUSPICIOUS_THRESHOLD, UPLOAD_DIR, VERIFIED_THRESHOLD
from app.services.audio_analyzer import audio_analyzer
from app.services.database import (
    get_all_fact_checks,
    get_analysis_by_id,
    get_recent_analyses,
    get_stats,
    init_db,
    save_analysis,
)
from app.services.fact_checker import matcher
from app.services.image_forensics import forensics
from app.services.ocr_service import ocr
from app.services.text_classifier import classifier
from app.services.video_analyzer import video_analyzer


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    classifier.load_or_train()
    matcher.reload_cache()
    yield


app = FastAPI(
    title="VeriGuard AI — Multimodal Fake News & Deepfake Detector",
    description="Detects fake news and media manipulation across Text, Image, Audio, and Video using AI models.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


class TextAnalysisRequest(BaseModel):
    text: str
    title: Optional[str] = ""
    use_agents: Optional[bool] = True
    gemini_api_key: Optional[str] = None


class AgentQueryRequest(BaseModel):
    query: str
    gemini_api_key: Optional[str] = None


def _score_to_verdict(score: float) -> Tuple[str, str]:
    if score >= VERIFIED_THRESHOLD:
        return "REAL / HIGH CREDIBILITY", "LOW"
    if score >= SUSPICIOUS_THRESHOLD:
        return "QUESTIONABLE / UNVERIFIED", "MEDIUM"
    return "FAKE / HIGH RISK", "HIGH"


def _compute_composite_score(
    text_score: float,
    tamper_score: float = 0.0,
    agent_report: Optional[Dict[str, Any]] = None,
    has_text: bool = True,
) -> float:
    if not has_text:
        base = max(10.0, 82.0 - tamper_score * 0.75)
        return round(base, 1)

    if agent_report and agent_report.get("credibility_score") is not None:
        blended_text = (text_score * 0.40) + (float(agent_report["credibility_score"]) * 0.60)
    else:
        blended_text = text_score

    tamper_penalty = (tamper_score / 100.0) * 32.0
    final_score = max(5.0, min(98.0, blended_text - tamper_penalty + (3.0 if tamper_score < 20.0 else 0.0)))
    return round(final_score, 1)


def _save_upload(file: UploadFile, prefix: str, default_ext: str) -> Tuple[str, Path]:
    ext = Path(file.filename or "").suffix.lower() or default_ext
    unique_id = uuid.uuid4().hex[:10]
    filename = f"{prefix}_{unique_id}{ext}"
    dest = UPLOAD_DIR / filename
    with open(dest, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return unique_id, dest


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>VeriGuard AI Multimodal Detector Running</h1>")


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "modalities": ["text", "image", "audio", "video"],
        "ml_model_loaded": classifier.pipeline is not None,
    }


@app.post("/api/analyze/text")
async def analyze_text(request: TextAnalysisRequest):
    content = request.text.strip()
    if not content:
        raise HTTPException(status_code=400, detail="Text content cannot be empty.")

    title = request.title.strip() if request.title else (content[:80] + "..." if len(content) > 80 else content)
    analysis = classifier.analyze(content)

    agent_report = None
    if request.use_agents:
        agent_report = orchestrator.run_investigation(
            claim_text=content,
            modality="text",
            forensics_data=None,
            ml_score=analysis["ml_score"],
            api_key=request.gemini_api_key,
        )

    final_score = _compute_composite_score(
        text_score=analysis["credibility_score"],
        tamper_score=0.0,
        agent_report=agent_report,
        has_text=True,
    )
    verdict, risk_level = _score_to_verdict(final_score)
    summary = (agent_report or {}).get("debunk_summary") or analysis["summary"]

    all_flags = list(analysis["flags"])
    if agent_report and agent_report.get("action_recommendation"):
        all_flags.insert(0, f"AGENT CONSENSUS: {agent_report['action_recommendation']}")

    analysis_id = save_analysis(
        input_type="text",
        title=title,
        content=content,
        credibility_score=final_score,
        verdict=verdict,
        risk_level=risk_level,
        ml_score=analysis["ml_score"],
        sensationalism_score=analysis["sensationalism_score"],
        fact_match_score=analysis["fact_match_score"],
        media_tamper_score=0.0,
        flags=all_flags,
        details={"local_analysis": analysis["details"], "agent_report": agent_report},
    )

    return {
        "id": analysis_id,
        "input_type": "text",
        "title": title,
        "credibility_score": final_score,
        "verdict": verdict,
        "risk_level": risk_level,
        "summary": summary,
        "ml_score": analysis["ml_score"],
        "sensationalism_score": analysis["sensationalism_score"],
        "fact_match_score": analysis["fact_match_score"],
        "fact_match": analysis.get("fact_match"),
        "flags": all_flags,
        "agent_report": agent_report,
        "details": analysis["details"],
    }


@app.post("/api/analyze/image")
async def analyze_image(
    file: UploadFile = File(...),
    custom_headline: Optional[str] = Form(None),
    use_agents: bool = Form(True),
    gemini_api_key: Optional[str] = Form(None),
):
    allowed_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    ext = Path(file.filename or "").suffix.lower()
    if not ((file.content_type or "").startswith("image/") or ext in allowed_exts):
        raise HTTPException(status_code=400, detail="Unsupported image format. Use PNG, JPG, WEBP, or BMP.")

    unique_id, saved_img_path = _save_upload(file, "img", ".jpg")
    saved_ela_name = f"ela_{unique_id}.jpg"

    forensic_results = forensics.analyze_image(saved_img_path, saved_ela_name)
    ocr_results = ocr.extract_text(saved_img_path)

    extracted_parts = [p.strip() for p in [ocr_results.get("text", ""), custom_headline or ""] if p and p.strip()]
    extracted_text = " ".join(extracted_parts).strip()

    if extracted_text:
        text_analysis = classifier.analyze(extracted_text)
    else:
        text_analysis = {
            "credibility_score": 50.0,
            "ml_score": 50.0,
            "sensationalism_score": 0.0,
            "fact_match_score": 0.0,
            "fact_match": None,
            "summary": "No text extracted via OCR; verdict reflects visual ELA and EXIF forensics.",
            "flags": ["No embedded text detected via OCR"],
            "details": {},
        }

    agent_report = None
    if use_agents and extracted_text:
        agent_report = orchestrator.run_investigation(
            claim_text=extracted_text,
            modality="image",
            forensics_data=forensic_results,
            ml_score=text_analysis["ml_score"],
            api_key=gemini_api_key,
            image_path=saved_img_path,
        )

    tamper_score = float(forensic_results["tamper_score"])
    final_score = _compute_composite_score(
        text_score=text_analysis["credibility_score"],
        tamper_score=tamper_score,
        agent_report=agent_report,
        has_text=bool(extracted_text),
    )
    verdict, risk_level = _score_to_verdict(final_score)
    summary = (agent_report or {}).get("debunk_summary") or text_analysis["summary"]

    all_flags = list(forensic_results["forensic_flags"]) + list(text_analysis.get("flags", []))
    if agent_report and agent_report.get("action_recommendation"):
        all_flags.insert(0, f"AGENT CONSENSUS: {agent_report['action_recommendation']}")

    display_title = ocr_results.get("headline") or (custom_headline or "").strip() or (file.filename or "Uploaded Image")

    analysis_id = save_analysis(
        input_type="image",
        title=display_title,
        content=extracted_text,
        media_path=saved_img_path.name,
        ela_path=saved_ela_name,
        extracted_text=extracted_text,
        credibility_score=final_score,
        verdict=verdict,
        risk_level=risk_level,
        ml_score=text_analysis["ml_score"],
        sensationalism_score=text_analysis["sensationalism_score"],
        fact_match_score=text_analysis["fact_match_score"],
        media_tamper_score=tamper_score,
        flags=all_flags,
        details={
            "forensics": forensic_results,
            "ocr": ocr_results,
            "text_analysis": text_analysis,
            "agent_report": agent_report,
        },
    )

    return {
        "id": analysis_id,
        "input_type": "image",
        "title": display_title,
        "credibility_score": final_score,
        "verdict": verdict,
        "risk_level": risk_level,
        "summary": summary,
        "image_url": f"/uploads/{saved_img_path.name}",
        "ela_image_url": f"/uploads/{saved_ela_name}",
        "ela_b64": forensic_results["ela_b64"],
        "tamper_score": tamper_score,
        "tamper_risk": forensic_results["tamper_risk"],
        "extracted_text": extracted_text,
        "ocr_headline": ocr_results.get("headline", ""),
        "metadata": forensic_results["metadata"],
        "editing_tools": forensic_results["editing_tools"],
        "ml_score": text_analysis["ml_score"],
        "sensationalism_score": text_analysis["sensationalism_score"],
        "fact_match": text_analysis.get("fact_match"),
        "flags": all_flags,
        "agent_report": agent_report,
        "details": {"forensics": forensic_results, "ocr": ocr_results, "text_analysis": text_analysis},
    }


@app.post("/api/analyze/audio")
async def analyze_audio(
    file: UploadFile = File(...),
    context_text: Optional[str] = Form(None),
    use_agents: bool = Form(True),
    gemini_api_key: Optional[str] = Form(None),
):
    allowed_exts = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"}
    ext = Path(file.filename or "").suffix.lower()
    if not ((file.content_type or "").startswith("audio/") or ext in allowed_exts):
        raise HTTPException(status_code=400, detail="Unsupported audio format. Use WAV, MP3, M4A, OGG, or FLAC.")

    _, saved_audio_path = _save_upload(file, "aud", ".wav")
    audio_res = audio_analyzer.analyze_audio_file(saved_audio_path)

    text_parts = [p.strip() for p in [audio_res.get("transcript", ""), context_text or ""] if p and p.strip()]
    combined_text = " ".join(text_parts).strip()

    if combined_text:
        text_analysis = classifier.analyze(combined_text)
    else:
        text_analysis = {
            "credibility_score": 50.0,
            "ml_score": 50.0,
            "sensationalism_score": 0.0,
            "fact_match_score": 0.0,
            "fact_match": None,
            "summary": "No speech transcript detected; verdict reflects acoustic deepfake/synthetic-voice forensics.",
            "flags": ["No spoken words transcribed from audio"],
            "details": {},
        }

    forensics_payload = {
        "tamper_score": audio_res.get("audio_tamper_score", 0.0),
        "forensic_flags": audio_res.get("acoustic_flags", []),
    }

    agent_report = None
    if use_agents and combined_text:
        agent_report = orchestrator.run_investigation(
            claim_text=combined_text,
            modality="audio",
            forensics_data=forensics_payload,
            ml_score=text_analysis["ml_score"],
            api_key=gemini_api_key,
        )

    tamper_score = float(audio_res.get("audio_tamper_score", 0.0))
    final_score = _compute_composite_score(
        text_score=text_analysis["credibility_score"],
        tamper_score=tamper_score,
        agent_report=agent_report,
        has_text=bool(combined_text),
    )
    verdict, risk_level = _score_to_verdict(final_score)
    summary = (agent_report or {}).get("debunk_summary") or text_analysis["summary"]

    all_flags = list(audio_res.get("acoustic_flags", [])) + list(text_analysis.get("flags", []))
    if agent_report and agent_report.get("action_recommendation"):
        all_flags.insert(0, f"AGENT CONSENSUS: {agent_report['action_recommendation']}")

    display_title = (combined_text[:75] + "...") if len(combined_text) > 75 else (combined_text or file.filename or "Audio Clip")

    analysis_id = save_analysis(
        input_type="audio",
        title=display_title,
        content=combined_text,
        media_path=saved_audio_path.name,
        extracted_text=combined_text,
        credibility_score=final_score,
        verdict=verdict,
        risk_level=risk_level,
        ml_score=text_analysis["ml_score"],
        sensationalism_score=text_analysis["sensationalism_score"],
        fact_match_score=text_analysis["fact_match_score"],
        media_tamper_score=tamper_score,
        flags=all_flags,
        details={"audio_analysis": audio_res, "text_analysis": text_analysis, "agent_report": agent_report},
    )

    return {
        "id": analysis_id,
        "input_type": "audio",
        "title": display_title,
        "credibility_score": final_score,
        "verdict": verdict,
        "risk_level": risk_level,
        "summary": summary,
        "media_url": f"/uploads/{saved_audio_path.name}",
        "duration_seconds": audio_res.get("duration_seconds", 0.0),
        "transcript": audio_res.get("transcript", ""),
        "whisper_model": audio_res.get("whisper_model", ""),
        "transcription_success": audio_res.get("transcription_success", False),
        "tamper_score": tamper_score,
        "acoustic_risk": audio_res.get("acoustic_risk", "LOW"),
        "acoustic_metrics": audio_res.get("acoustic_metrics", {}),
        "ml_score": text_analysis["ml_score"],
        "sensationalism_score": text_analysis["sensationalism_score"],
        "fact_match": text_analysis.get("fact_match"),
        "flags": all_flags,
        "agent_report": agent_report,
    }


@app.post("/api/analyze/video")
async def analyze_video(
    file: UploadFile = File(...),
    context_text: Optional[str] = Form(None),
    use_agents: bool = Form(True),
    gemini_api_key: Optional[str] = Form(None),
):
    allowed_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    ext = Path(file.filename or "").suffix.lower()
    if not ((file.content_type or "").startswith("video/") or ext in allowed_exts):
        raise HTTPException(status_code=400, detail="Unsupported video format. Use MP4, MOV, AVI, MKV, or WEBM.")

    unique_id, saved_video_path = _save_upload(file, "vid", ".mp4")
    video_res = video_analyzer.analyze_video_file(saved_video_path, unique_id)
    if not video_res.get("success"):
        raise HTTPException(status_code=400, detail=video_res.get("error", "Video processing failed"))

    text_parts = [p.strip() for p in [video_res.get("combined_text", ""), context_text or ""] if p and p.strip()]
    combined_text = " ".join(text_parts).strip()

    if combined_text:
        text_analysis = classifier.analyze(combined_text)
    else:
        text_analysis = {
            "credibility_score": 50.0,
            "ml_score": 50.0,
            "sensationalism_score": 0.0,
            "fact_match_score": 0.0,
            "fact_match": None,
            "summary": "No on-screen text or spoken dialogue extracted; verdict reflects video frame & audio forensics.",
            "flags": ["No OCR text or speech transcript extracted from video"],
            "details": {},
        }

    forensics_payload = {
        "tamper_score": video_res.get("video_tamper_score", 0.0),
        "forensic_flags": video_res.get("forensic_flags", []),
    }

    keyframe_path = (UPLOAD_DIR / video_res["keyframe_preview"]) if video_res.get("keyframe_preview") else None

    agent_report = None
    if use_agents and combined_text:
        agent_report = orchestrator.run_investigation(
            claim_text=combined_text,
            modality="video",
            forensics_data=forensics_payload,
            ml_score=text_analysis["ml_score"],
            api_key=gemini_api_key,
            image_path=keyframe_path,
        )

    tamper_score = float(video_res.get("video_tamper_score", 0.0))
    final_score = _compute_composite_score(
        text_score=text_analysis["credibility_score"],
        tamper_score=tamper_score,
        agent_report=agent_report,
        has_text=bool(combined_text),
    )
    verdict, risk_level = _score_to_verdict(final_score)
    summary = (agent_report or {}).get("debunk_summary") or text_analysis["summary"]

    all_flags = list(video_res.get("forensic_flags", [])) + list(text_analysis.get("flags", []))
    if agent_report and agent_report.get("action_recommendation"):
        all_flags.insert(0, f"AGENT CONSENSUS: {agent_report['action_recommendation']}")

    display_title = (combined_text[:75] + "...") if len(combined_text) > 75 else (combined_text or file.filename or "Video Clip")

    analysis_id = save_analysis(
        input_type="video",
        title=display_title,
        content=combined_text,
        media_path=saved_video_path.name,
        ela_path=video_res.get("ela_path") or None,
        extracted_text=combined_text,
        credibility_score=final_score,
        verdict=verdict,
        risk_level=risk_level,
        ml_score=text_analysis["ml_score"],
        sensationalism_score=text_analysis["sensationalism_score"],
        fact_match_score=text_analysis["fact_match_score"],
        media_tamper_score=tamper_score,
        flags=all_flags,
        details={"video_analysis": video_res, "text_analysis": text_analysis, "agent_report": agent_report},
    )

    return {
        "id": analysis_id,
        "input_type": "video",
        "title": display_title,
        "credibility_score": final_score,
        "verdict": verdict,
        "risk_level": risk_level,
        "summary": summary,
        "media_url": f"/uploads/{saved_video_path.name}",
        "keyframe_url": f"/uploads/{video_res['keyframe_preview']}" if video_res.get("keyframe_preview") else "",
        "ela_b64": video_res.get("ela_b64", ""),
        "video_metadata": video_res.get("metadata", {}),
        "ocr_text": video_res.get("ocr_text", ""),
        "transcript": video_res.get("transcript", ""),
        "combined_text": combined_text,
        "tamper_score": tamper_score,
        "temporal_anomaly": video_res.get("temporal_anomaly", 0.0),
        "audio_analysis": video_res.get("audio_analysis", {}),
        "ml_score": text_analysis["ml_score"],
        "sensationalism_score": text_analysis["sensationalism_score"],
        "fact_match": text_analysis.get("fact_match"),
        "flags": all_flags,
        "agent_report": agent_report,
    }


@app.post("/api/agents/investigate")
async def run_standalone_agent(request: AgentQueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return orchestrator.run_investigation(
        claim_text=request.query.strip(),
        modality="text",
        api_key=request.gemini_api_key,
    )


@app.get("/api/fact-checks")
async def get_fact_checks(q: Optional[str] = Query(None)):
    all_checks = get_all_fact_checks()
    if not q or not q.strip():
        return all_checks
    query = q.lower().strip()
    return [
        c for c in all_checks
        if query in c["claim"].lower()
        or query in (c.get("explanation") or "").lower()
        or query in (c.get("category") or "").lower()
    ]


@app.get("/api/history")
async def get_history(limit: int = 50):
    return get_recent_analyses(limit=limit)


@app.get("/api/analysis/{analysis_id}")
async def get_analysis_detail(analysis_id: int):
    item = get_analysis_by_id(analysis_id)
    if not item:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return item


@app.get("/api/stats")
async def get_stats_data():
    return get_stats()


@app.get("/api/export")
async def export_data(format: str = "json"):
    analyses = get_recent_analyses(limit=500)
    if format.lower() == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Timestamp", "Modality", "Title", "Score", "Verdict", "Risk", "ML Score", "Tamper Score"])
        for a in analyses:
            writer.writerow(
                [
                    a["id"],
                    a["created_at"],
                    a["input_type"],
                    a.get("title", ""),
                    a["credibility_score"],
                    a["verdict"],
                    a["risk_level"],
                    a.get("ml_score", 0),
                    a.get("media_tamper_score", 0),
                ]
            )
        output.seek(0)
        return HTMLResponse(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=veriguard_analyses.csv"},
        )
    return analyses
