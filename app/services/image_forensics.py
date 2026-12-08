import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import ExifTags, Image, ImageChops, ImageEnhance

from app.config import ELA_QUALITY, ELA_SCALE, UPLOAD_DIR

KNOWN_EDITING_SOFTWARE = [
    "photoshop", "gimp", "canva", "picsart", "lightroom",
    "photopea", "snapseed", "pixlr", "affinity", "paint.net",
    "corel", "facetune", "afterlight", "vsco", "midjourney", "dall-e",
]


class ImageForensicAnalyzer:
    """Performs Error Level Analysis (ELA), EXIF inspection, and noise-consistency checks."""

    @staticmethod
    def generate_ela(image_path: Path, output_filename: str) -> Tuple[Path, str, float]:
        original = Image.open(image_path).convert("RGB")

        temp_buffer = io.BytesIO()
        original.save(temp_buffer, "JPEG", quality=ELA_QUALITY)
        temp_buffer.seek(0)
        recompressed = Image.open(temp_buffer)

        ela_img = ImageChops.difference(original, recompressed)
        extrema = ela_img.getextrema()
        max_diff = max(ex[1] for ex in extrema) or 1
        scale = 255.0 / max_diff if max_diff < 20 else ELA_SCALE

        ela_enhanced = ImageEnhance.Brightness(ela_img).enhance(scale)

        ela_save_path = UPLOAD_DIR / output_filename
        ela_enhanced.save(ela_save_path, "JPEG")

        b64_buffer = io.BytesIO()
        ela_enhanced.save(b64_buffer, format="JPEG")
        b64_str = base64.b64encode(b64_buffer.getvalue()).decode("utf-8")
        b64_data_url = f"data:image/jpeg;base64,{b64_str}"

        np_ela = np.array(ela_enhanced, dtype=np.float32)
        mean_intensity = float(np.mean(np_ela))
        std_intensity = float(np.std(np_ela))

        anomaly_metric = (std_intensity / (mean_intensity + 1.0)) * 25.0
        anomaly_score = max(5.0, min(95.0, anomaly_metric))

        return ela_save_path, b64_data_url, round(anomaly_score, 1)

    @staticmethod
    def compute_noise_variance_anomaly(image_path: Path) -> float:
        """Checks regional high-frequency noise inconsistency (detects spliced overlays or AI smoothing)."""
        try:
            with Image.open(image_path) as img:
                gray = np.asarray(img.convert("L"), dtype=np.float32)
            h, w = gray.shape
            if h < 32 or w < 32:
                return 0.0
            # Simple 3x3 Laplacian response
            lap = (
                -4.0 * gray[1:-1, 1:-1]
                + gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
            )
            # Split into 4 quadrants to check noise variance uniformity
            mh, mw = lap.shape[0] // 2, lap.shape[1] // 2
            quad_vars = [
                float(np.var(lap[:mh, :mw])),
                float(np.var(lap[:mh, mw:])),
                float(np.var(lap[mh:, :mw])),
                float(np.var(lap[mh:, mw:])),
            ]
            mean_var = max(float(np.mean(quad_vars)), 1e-3)
            ratio = float(np.std(quad_vars)) / mean_var
            return round(min(30.0, ratio * 15.0), 1)
        except Exception:
            return 0.0

    @staticmethod
    def extract_metadata(image_path: Path) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {}
        editing_tools: List[str] = []
        is_screenshot_or_web = True

        try:
            with Image.open(image_path) as img:
                metadata["format"] = img.format
                metadata["dimensions"] = f"{img.width}x{img.height}"
                metadata["mode"] = img.mode

                exif_data = img.getexif()
                if exif_data and len(exif_data) > 0:
                    is_screenshot_or_web = False
                    for tag_id, val in exif_data.items():
                        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                        str_val = str(val).strip()
                        if tag_name in {"Software", "Artist", "Make", "Model", "DateTimeOriginal", "ModifyDate"}:
                            metadata[tag_name] = str_val
                        val_lower = str_val.lower()
                        for tool in KNOWN_EDITING_SOFTWARE:
                            if tool in val_lower and tool.title() not in editing_tools:
                                editing_tools.append(tool.title())
        except Exception:
            pass

        return {
            "metadata": metadata,
            "editing_tools": editing_tools,
            "is_screenshot_or_web": is_screenshot_or_web,
        }

    def analyze_image(self, image_path: Path, ela_filename: str) -> Dict[str, Any]:
        ela_path, ela_b64, anomaly_score = self.generate_ela(image_path, ela_filename)
        noise_anomaly = self.compute_noise_variance_anomaly(image_path)
        meta_info = self.extract_metadata(image_path)

        tamper_score = round(min(95.0, anomaly_score + noise_anomaly * 0.4), 1)
        forensic_flags: List[str] = []
        tamper_risk = "LOW"

        if meta_info["editing_tools"]:
            forensic_flags.append(f"Image editor / generator signature in EXIF: {', '.join(meta_info['editing_tools'])}")
            tamper_risk = "HIGH"
            tamper_score = round(min(95.0, tamper_score + 35.0), 1)

        if tamper_score > 60.0:
            forensic_flags.append("High variance in compression error levels / regional noise (potential splicing or text overlay)")
            tamper_risk = "HIGH" if tamper_risk == "HIGH" else "MEDIUM"
        else:
            forensic_flags.append("Uniform compression error distribution across the image")

        if meta_info["is_screenshot_or_web"]:
            forensic_flags.append("No camera EXIF metadata found (likely screenshot, social graphic, or re-exported image)")

        return {
            "tamper_score": tamper_score,
            "tamper_risk": tamper_risk,
            "ela_path": ela_path.name,
            "ela_b64": ela_b64,
            "noise_anomaly": noise_anomaly,
            "metadata": meta_info["metadata"],
            "editing_tools": meta_info["editing_tools"],
            "forensic_flags": forensic_flags,
        }


forensics = ImageForensicAnalyzer()
