import subprocess
from pathlib import Path
from typing import Any, Dict, List
from PIL import Image, ImageEnhance, ImageFilter


class OCRService:
    """Extracts embedded text from images and video keyframes using Windows Native WinRT OCR."""

    def __init__(self):
        self.script_path = Path(__file__).parent / "win_ocr.ps1"

    def preprocess_image_for_ocr(self, image_path: Path) -> Path:
        try:
            with Image.open(image_path) as img:
                gray = img.convert("L")
                enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
                sharp = enhanced.filter(ImageFilter.SHARPEN)
                preprocessed_path = image_path.parent / f"prep_{image_path.stem}.png"
                sharp.save(preprocessed_path, "PNG")
                return preprocessed_path
        except Exception:
            return image_path

    def _run_ps_ocr(self, target_path: Path) -> str:
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(self.script_path),
            "-ImagePath",
            str(target_path.resolve()),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            encoding="utf-8",
            errors="ignore",
        )
        return proc.stdout.strip()

    def extract_text(self, image_path: Path) -> Dict[str, Any]:
        if not image_path.exists():
            return {"text": "", "headline": "", "lines": [], "word_count": 0, "success": False, "error": "File not found"}

        prep_path = self.preprocess_image_for_ocr(image_path)
        try:
            raw_text = self._run_ps_ocr(prep_path)
            if prep_path != image_path and prep_path.exists():
                try:
                    prep_path.unlink()
                except Exception:
                    pass

            if not raw_text:
                raw_text = self._run_ps_ocr(image_path)

            cleaned_lines: List[str] = [line.strip() for line in raw_text.splitlines() if line.strip()]
            full_text = " ".join(cleaned_lines)

            headline = ""
            for line in cleaned_lines:
                if len(line.split()) >= 3:
                    headline = line
                    break
            if not headline and cleaned_lines:
                headline = cleaned_lines[0]

            return {
                "text": full_text,
                "headline": headline,
                "lines": cleaned_lines,
                "word_count": len(full_text.split()),
                "success": bool(full_text),
            }
        except subprocess.TimeoutExpired:
            return {"text": "", "headline": "", "lines": [], "word_count": 0, "success": False, "error": "OCR timed out"}
        except Exception as exc:
            return {"text": "", "headline": "", "lines": [], "word_count": 0, "success": False, "error": str(exc)}


ocr = OCRService()
