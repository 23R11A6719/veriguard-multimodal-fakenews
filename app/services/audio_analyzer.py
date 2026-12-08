import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import av
import numpy as np
from scipy.signal import stft

from app.config import MODEL_CACHE_DIR, WHISPER_MODEL_SIZE


class AudioAnalyzer:
    """
    Decodes audio/video soundtracks with PyAV, transcribes spoken claims using
    faster-whisper (Whisper AI), and computes acoustic deepfake/synthetic-speech forensics.
    """

    def __init__(self):
        self._whisper_model = None
        self._whisper_load_attempted = False
        self._whisper_error: Optional[str] = None

    def _get_whisper_model(self):
        if self._whisper_model is not None:
            return self._whisper_model
        if self._whisper_load_attempted:
            return None

        self._whisper_load_attempted = True
        try:
            from faster_whisper import WhisperModel

            try:
                self._whisper_model = WhisperModel(
                    WHISPER_MODEL_SIZE,
                    device="cpu",
                    compute_type="int8",
                    download_root=str(MODEL_CACHE_DIR),
                    local_files_only=True,
                )
            except Exception:
                self._whisper_model = WhisperModel(
                    WHISPER_MODEL_SIZE,
                    device="cpu",
                    compute_type="int8",
                    download_root=str(MODEL_CACHE_DIR),
                )
            return self._whisper_model
        except Exception as exc:
            self._whisper_error = str(exc)
            print(f"Whisper model initialization notice: {exc}")
            return None

    @staticmethod
    def decode_to_16k_mono(media_path: Path) -> Tuple[np.ndarray, float]:
        """Extracts and resamples the first audio stream from any audio/video file to 16kHz mono float32."""
        try:
            container = av.open(str(media_path))
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                container.close()
                return np.array([], dtype=np.float32), 0.0

            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks: List[np.ndarray] = []

            for frame in container.decode(audio=0):
                resampled_frames = resampler.resample(frame)
                for rf in resampled_frames:
                    arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                    chunks.append(arr)

            # Flush resampler
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1).astype(np.float32))

            container.close()
            if not chunks:
                return np.array([], dtype=np.float32), 0.0

            audio = np.concatenate(chunks)
            peak = float(np.max(np.abs(audio)))
            if peak > 1.0:
                audio = audio / peak
            duration_sec = round(len(audio) / 16000.0, 2)
            return audio, duration_sec
        except Exception as exc:
            # Fallback for basic PCM WAV
            if media_path.suffix.lower() == ".wav":
                try:
                    with wave.open(str(media_path), "rb") as wf:
                        sr = wf.getframerate()
                        n_ch = wf.getnchannels()
                        raw = wf.readframes(wf.getnframes())
                        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if n_ch > 1:
                            pcm = pcm.reshape(-1, n_ch).mean(axis=1)
                        if sr != 16000 and len(pcm) > 0:
                            idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * 16000 / sr))
                            pcm = np.interp(idx, np.arange(len(pcm)), pcm).astype(np.float32)
                        return pcm, round(len(pcm) / 16000.0, 2)
                except Exception:
                    pass
            print(f"Audio decode notice ({media_path.name}): {exc}")
            return np.array([], dtype=np.float32), 0.0

    @staticmethod
    def analyze_acoustics(audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
        """Computes acoustic indicators for synthetic TTS / voice-cloning anomalies."""
        if len(audio) < sample_rate * 0.25:
            return {
                "audio_tamper_score": 15.0,
                "acoustic_risk": "LOW",
                "spectral_flatness": 0.0,
                "zcr_variance": 0.0,
                "silence_ratio": 0.0,
                "dynamic_range_db": 0.0,
                "acoustic_flags": ["Audio clip too short for deep acoustic voice-clone profiling"],
            }

        # STFT spectral flatness
        _, _, zxx = stft(audio, fs=sample_rate, nperseg=512, noverlap=256)
        mag = np.abs(zxx) + 1e-9
        geo_mean = np.exp(np.mean(np.log(mag), axis=0))
        arith_mean = np.mean(mag, axis=0)
        flatness_frames = geo_mean / (arith_mean + 1e-9)
        spectral_flatness = float(np.mean(flatness_frames))

        # Frame-wise Zero-Crossing Rate variance
        frame_len = 512
        n_frames = max(1, len(audio) // frame_len)
        framed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        zcr = np.mean(np.abs(np.diff(np.signbit(framed), axis=1)), axis=1)
        zcr_var = float(np.var(zcr))

        # RMS energy & unnatural digital silence floor
        rms_frames = np.sqrt(np.mean(framed ** 2, axis=1))
        silence_ratio = float(np.mean(rms_frames < 1e-4))
        rms_max = float(np.max(rms_frames)) + 1e-9
        rms_p10 = float(np.percentile(rms_frames, 10)) + 1e-9
        dynamic_range_db = float(20.0 * np.log10(rms_max / rms_p10))

        flags: List[str] = []
        tamper_score = 12.0

        # Near-zero digital silence floor (> 25% of frames dead silent) suggests synthetic TTS / spliced clips
        if silence_ratio > 0.25 and rms_max > 0.02:
            tamper_score += 28.0
            flags.append(f"Unnaturally clean digital silence gaps detected ({round(silence_ratio * 100, 1)}% dead-zero frames)")

        # Very low ZCR variance can reflect vocoder smoothing
        if zcr_var < 0.002 and rms_max > 0.02:
            tamper_score += 22.0
            flags.append("Low zero-crossing rate variance (consistent with vocoder smoothing)")

        # High spectral flatness can reflect synthetic/robotic noise floor
        if spectral_flatness > 0.45:
            tamper_score += 20.0
            flags.append("Elevated spectral flatness in frequency bands")

        if not flags:
            flags.append("Acoustic energy and spectral dynamics appear consistent with natural audio")

        tamper_score = round(max(5.0, min(92.0, tamper_score)), 1)
        acoustic_risk = "HIGH" if tamper_score >= 60.0 else ("MEDIUM" if tamper_score >= 38.0 else "LOW")

        return {
            "audio_tamper_score": tamper_score,
            "acoustic_risk": acoustic_risk,
            "spectral_flatness": round(spectral_flatness, 4),
            "zcr_variance": round(zcr_var, 5),
            "silence_ratio": round(silence_ratio * 100, 1),
            "dynamic_range_db": round(min(120.0, dynamic_range_db), 1),
            "acoustic_flags": flags,
        }

    def transcribe(self, audio: np.ndarray) -> Dict[str, Any]:
        if len(audio) < 1600:
            return {"transcript": "", "language": "en", "model": WHISPER_MODEL_SIZE, "success": False, "error": "No audible speech signal"}

        model = self._get_whisper_model()
        if model is None:
            return {
                "transcript": "",
                "language": "en",
                "model": WHISPER_MODEL_SIZE,
                "success": False,
                "error": self._whisper_error or "Whisper model unavailable",
            }

        try:
            segments, info = model.transcribe(audio, beam_size=1, vad_filter=False)
            text_parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
            transcript = " ".join(text_parts).strip()
            return {
                "transcript": transcript,
                "language": getattr(info, "language", "en"),
                "model": f"faster-whisper ({WHISPER_MODEL_SIZE})",
                "success": bool(transcript),
            }
        except Exception as exc:
            return {
                "transcript": "",
                "language": "en",
                "model": f"faster-whisper ({WHISPER_MODEL_SIZE})",
                "success": False,
                "error": str(exc),
            }

    def analyze_audio_file(self, media_path: Path) -> Dict[str, Any]:
        audio, duration_sec = self.decode_to_16k_mono(media_path)
        if len(audio) == 0:
            return {
                "has_audio": False,
                "duration_seconds": 0.0,
                "transcript": "",
                "whisper_model": f"faster-whisper ({WHISPER_MODEL_SIZE})",
                "transcription_success": False,
                "audio_tamper_score": 0.0,
                "acoustic_risk": "LOW",
                "acoustic_metrics": {},
                "acoustic_flags": ["No audio track detected in file"],
            }

        acoustics = self.analyze_acoustics(audio)
        asr = self.transcribe(audio)

        return {
            "has_audio": True,
            "duration_seconds": duration_sec,
            "transcript": asr.get("transcript", ""),
            "language": asr.get("language", "en"),
            "whisper_model": asr.get("model", f"faster-whisper ({WHISPER_MODEL_SIZE})"),
            "transcription_success": asr.get("success", False),
            "transcription_error": asr.get("error"),
            "audio_tamper_score": acoustics["audio_tamper_score"],
            "acoustic_risk": acoustics["acoustic_risk"],
            "acoustic_metrics": {
                "spectral_flatness": acoustics["spectral_flatness"],
                "zcr_variance": acoustics["zcr_variance"],
                "silence_ratio_pct": acoustics["silence_ratio"],
                "dynamic_range_db": acoustics["dynamic_range_db"],
            },
            "acoustic_flags": acoustics["acoustic_flags"],
        }


audio_analyzer = AudioAnalyzer()
