# VeriGuard AI — Multimodal Fake News & Deepfake Detector

A self-contained, executable multimodal AI system for verifying **Text**, **Images**, **Audio**, and **Video** news content on Windows.

## Supported Input Modalities & AI Models

1. **Text / Headlines (`/api/analyze/text`)**
   - **3-Model NLP Ensemble**: `VotingClassifier` combining `CalibratedClassifierCV(LogisticRegression)`, `ComplementNB`, and `CalibratedClassifierCV(LinearSVC)` over word (`1–2` n-gram) and character (`3–5` char_wb n-gram) `TfidfVectorizer` features.
   - **Fact-Check Retrieval**: `TfidfVectorizer` + Cosine Similarity matcher against the seeded SQLite fact-check database.
   - **Stylometrics**: Clickbait, urgency, outrage, ALL-CAPS, and journalistic attribution heuristics.

2. **Images & Screenshots (`/api/analyze/image`)**
   - **Windows Native WinRT OCR** (`Windows.Media.Ocr`) for extracting embedded headlines and text.
   - **Error Level Analysis (ELA)**, EXIF editing-software detection, and Laplacian quadrant noise-variance checks.

3. **Audio Clips (`/api/analyze/audio`)**
   - **Speech-to-Text AI**: **`faster-whisper`** (`tiny.en`, CTranslate2) decoded directly via **PyAV (`av`)** without requiring a separate system `ffmpeg` binary.
   - **Acoustic Deepfake Forensics**: Spectral flatness, zero-crossing rate variance, dynamic range, and dead-silence ratio analysis via `scipy`/`numpy`.

4. **Video Clips (`/api/analyze/video`)**
   - **Keyframe Sampling & Temporal Forensics**: `opencv-python-headless` samples keyframes, measures Laplacian sharpness and color-histogram temporal consistency, runs ELA on sampled frames, and extracts on-screen chyrons/captions with WinRT OCR.
   - **Audio Track Extraction**: PyAV + `faster-whisper` transcribes spoken dialogue and combines it with on-screen OCR text for credibility scoring.

5. **Multi-Agent Verification & Optional Gemini Multimodal Reasoning**
   - **Web Investigator Agent** (DuckDuckGo live search + fact-check search)
   - **Cross-Examiner Agent** (Domain credibility tiers & stance check)
   - **Multimodal Synthesis Agent** (Uses **Google Gemini `gemini-2.5-flash`** via `google-genai` when an API key is provided, or falls back to the local multimodal consensus engine).

## Setup (Fresh Clone)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Running the Project

- **Double-click** `run.bat`, or run in PowerShell:
  ```powershell
  .\run.ps1
  ```
- Web UI: `http://127.0.0.1:8000`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_multimodal.py -v
```
