from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np

from app.config import UPLOAD_DIR, VIDEO_SAMPLE_FRAMES
from app.services.audio_analyzer import audio_analyzer
from app.services.image_forensics import forensics
from app.services.ocr_service import ocr


class VideoAnalyzer:
    """
    Analyzes video news clips across three streams:
    1. Keyframe sampling + Windows WinRT OCR for on-screen captions/chyrons
    2. Visual ELA + temporal frame consistency / splice detection
    3. Soundtrack extraction + Whisper speech transcription + acoustic forensics
    """

    def analyze_video_file(self, video_path: Path, unique_id: str) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "success": False,
                "error": "Unable to decode video stream",
                "ocr_text": "",
                "transcript": "",
                "combined_text": "",
                "video_tamper_score": 0.0,
                "forensic_flags": ["Video stream could not be decoded"],
            }

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = round(total_frames / fps, 2) if fps > 0 and total_frames > 0 else 0.0

        # Sample evenly spaced keyframes
        if total_frames > 0:
            sample_indices = sorted(
                set(
                    int(idx)
                    for idx in np.linspace(0, max(total_frames - 1, 0), min(VIDEO_SAMPLE_FRAMES, max(total_frames, 1)))
                )
            )
        else:
            sample_indices = [0]

        sampled_frames: List[np.ndarray] = []
        frame_paths: List[Path] = []
        ocr_lines_seen: List[str] = []

        for i, frame_idx in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            sampled_frames.append(frame)
            frame_filename = f"vframe_{unique_id}_{i}.jpg"
            frame_path = UPLOAD_DIR / frame_filename
            cv2.imwrite(str(frame_path), frame)
            frame_paths.append(frame_path)

            ocr_res = ocr.extract_text(frame_path)
            for line in ocr_res.get("lines", []):
                if line not in ocr_lines_seen:
                    ocr_lines_seen.append(line)

        cap.release()

        # Run ELA on the middle sampled keyframe
        ela_result: Dict[str, Any] = {}
        keyframe_preview_name = ""
        if frame_paths:
            mid_idx = len(frame_paths) // 2
            mid_frame_path = frame_paths[mid_idx]
            keyframe_preview_name = mid_frame_path.name
            ela_result = forensics.analyze_image(mid_frame_path, f"vela_{unique_id}.jpg")

        # Temporal frame-to-frame consistency check
        temporal_anomaly = 0.0
        forensic_flags: List[str] = list(ela_result.get("forensic_flags", []))
        if len(sampled_frames) >= 2:
            hist_diffs: List[float] = []
            sharpness_vals: List[float] = []
            for f in sampled_frames:
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                sharpness_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

            for a, b in zip(sampled_frames[:-1], sampled_frames[1:]):
                ha = cv2.calcHist([a], [0, 1], None, [16, 16], [0, 256, 0, 256])
                hb = cv2.calcHist([b], [0, 1], None, [16, 16], [0, 256, 0, 256])
                cv2.normalize(ha, ha)
                cv2.normalize(hb, hb)
                corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
                hist_diffs.append(max(0.0, 1.0 - corr))

            sharp_cv = float(np.std(sharpness_vals) / (np.mean(sharpness_vals) + 1e-5))
            mean_hist_jump = float(np.mean(hist_diffs)) if hist_diffs else 0.0
            temporal_anomaly = round(min(45.0, (sharp_cv * 25.0) + (mean_hist_jump * 20.0)), 1)

            if temporal_anomaly >= 28.0:
                forensic_flags.append("Abrupt visual sharpness or scene-histogram shifts across frames (possible splice/deepfake compositing)")
            else:
                forensic_flags.append("Frame sharpness and color distribution remain temporally consistent")

        # Extract & analyze audio track
        audio_res = audio_analyzer.analyze_audio_file(video_path)
        forensic_flags.extend(audio_res.get("acoustic_flags", []))

        ocr_text = " ".join(ocr_lines_seen).strip()
        transcript = audio_res.get("transcript", "").strip()

        combined_parts = []
        if ocr_text:
            combined_parts.append(ocr_text)
        if transcript:
            combined_parts.append(transcript)
        combined_text = " ".join(combined_parts).strip()

        visual_tamper = float(ela_result.get("tamper_score", 15.0))
        audio_tamper = float(audio_res.get("audio_tamper_score", 0.0))
        video_tamper_score = round(
            min(95.0, (visual_tamper * 0.55) + (temporal_anomaly * 0.6) + (audio_tamper * 0.35)),
            1,
        )

        return {
            "success": True,
            "metadata": {
                "resolution": f"{width}x{height}",
                "fps": round(fps, 2),
                "total_frames": total_frames,
                "duration_seconds": duration_sec,
                "sampled_frames": len(sampled_frames),
            },
            "keyframe_preview": keyframe_preview_name,
            "ela_path": ela_result.get("ela_path", ""),
            "ela_b64": ela_result.get("ela_b64", ""),
            "ocr_text": ocr_text,
            "transcript": transcript,
            "combined_text": combined_text,
            "audio_analysis": audio_res,
            "temporal_anomaly": temporal_anomaly,
            "visual_tamper_score": visual_tamper,
            "video_tamper_score": video_tamper_score,
            "forensic_flags": forensic_flags,
        }


video_analyzer = VideoAnalyzer()
