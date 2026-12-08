import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import GEMINI_DEFAULT_MODEL


class SynthesisAgent:
    """
    Agent 3: Multimodal Synthesis & Reasoning.
    Uses Google Gemini (google-genai) when an API key is supplied—including optional
    direct image/keyframe visual inspection—or falls back to local multimodal consensus.
    """

    def __init__(self):
        self.default_model = GEMINI_DEFAULT_MODEL

    def synthesize_with_gemini(
        self,
        api_key: str,
        claim: str,
        modality: str,
        investigator_data: Dict[str, Any],
        cross_examiner_data: Dict[str, Any],
        forensics_data: Optional[Dict[str, Any]] = None,
        ml_score: float = 50.0,
        image_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        try:
            from google import genai
            from PIL import Image

            client = genai.Client(api_key=api_key)

            evidence_summary = json.dumps(
                {
                    "modality": modality,
                    "investigator_evidence": investigator_data.get("evidence", [])[:4],
                    "cross_examiner_consensus": cross_examiner_data.get("consensus"),
                    "cross_examiner_summary": cross_examiner_data.get("stance_summary"),
                    "media_tamper_score": forensics_data.get("tamper_score", 0) if forensics_data else 0,
                    "forensic_flags": forensics_data.get("forensic_flags", [])[:4] if forensics_data else [],
                    "local_ml_score": ml_score,
                },
                indent=2,
            )

            prompt = f"""
You are the Lead Multimodal Fact-Checking Analyst in VeriGuard AI.
Analyze the following {modality} submission and sub-agent telemetry:

EXTRACTED / SUBMITTED CLAIM:
"{claim}"

SUB-AGENT TELEMETRY:
{evidence_summary}

Return ONLY valid JSON with these exact keys:
{{
  "verdict": "REAL / HIGH CREDIBILITY" or "QUESTIONABLE / UNVERIFIED" or "FAKE / HIGH RISK" or "SATIRE",
  "credibility_score": <number between 0 and 100>,
  "reasoning_steps": [
    "<Step 1: Claim & linguistic assessment>",
    "<Step 2: Live web & fact-check cross-examination>",
    "<Step 3: Media forensics (image ELA / audio acoustics / video consistency)>",
    "<Step 4: Final multimodal conclusion>"
  ],
  "debunk_summary": "<Concise 2-3 sentence summary explaining whether this content is real or fake>",
  "evidence_citations": [
    {{"title": "<Source Title>", "url": "<URL>", "relevance": "<How it confirms or debunks>"}}
  ],
  "action_recommendation": "<Actionable advice for the reader>"
}}
"""
            contents: List[Any] = [prompt]
            if image_path and image_path.exists():
                try:
                    contents.append(Image.open(image_path))
                except Exception:
                    pass

            response = client.models.generate_content(
                model=self.default_model,
                contents=contents,
            )
            raw_text = (response.text or "").strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.startswith("```"):
                raw_text = raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]

            parsed = json.loads(raw_text.strip())
            parsed["engine"] = f"Google Gemini ({self.default_model})"
            return parsed
        except Exception as exc:
            print(f"Gemini synthesis fallback to local engine: {exc}")
            return self.synthesize_locally(
                claim=claim,
                modality=modality,
                investigator_data=investigator_data,
                cross_examiner_data=cross_examiner_data,
                forensics_data=forensics_data,
                ml_score=ml_score,
            )

    def synthesize_locally(
        self,
        claim: str,
        modality: str,
        investigator_data: Dict[str, Any],
        cross_examiner_data: Dict[str, Any],
        forensics_data: Optional[Dict[str, Any]] = None,
        ml_score: float = 50.0,
    ) -> Dict[str, Any]:
        consensus = cross_examiner_data.get("consensus", "INCONCLUSIVE_DEVELOPING")
        tamper_score = float(forensics_data.get("tamper_score", 0.0)) if forensics_data else 0.0

        reasoning_steps = [
            f"Analyzed {modality} claim ({len(claim)} chars) with local 3-model ML ensemble (score: {ml_score}%)."
        ]
        citations = []

        sources = investigator_data.get("evidence", [])
        if sources:
            reasoning_steps.append(f"Investigator Agent retrieved {len(sources)} web/fact-check references.")
            for s in sources[:3]:
                citations.append(
                    {
                        "title": s.get("title", ""),
                        "url": s.get("url", ""),
                        "relevance": f"Domain: {s.get('domain', 'Web')}",
                    }
                )
        else:
            reasoning_steps.append("Live web search returned no external corroborating articles (offline or unindexed claim).")

        if forensics_data:
            reasoning_steps.append(
                f"Media forensics evaluated {modality} integrity with tamper anomaly score of {tamper_score}%."
            )

        if consensus == "DEBUNKED_BY_FACT_CHECKERS":
            verdict = "FAKE / HIGH RISK"
            score = max(5.0, min(25.0, ml_score * 0.35))
            summary = "Independent fact-checkers and credible reporting flagged this claim as false or misleading."
            recommendation = "Do not share. Claim contradicts verified fact-check findings."
        elif consensus == "SATIRE_PARODY":
            verdict = "SATIRE"
            score = 15.0
            summary = "Content traces to a known satirical source and is not factual journalism."
            recommendation = "Treat as parody/satire rather than real news."
        elif consensus == "CONFIRMED_BY_ESTABLISHED_PRESS":
            verdict = "REAL / HIGH CREDIBILITY"
            score = max(72.0, min(95.0, ml_score * 0.5 + 45.0))
            summary = "Corroborated by multiple Tier-1 news or scientific institutions without debunk notices."
            recommendation = "Consistent with verified reporting from established outlets."
        elif consensus == "UNVERIFIED_FRINGE_ONLY":
            verdict = "FAKE / HIGH RISK"
            score = max(12.0, min(38.0, ml_score * 0.45))
            summary = "Claim appears only on unverified third-party domains without Tier-1 press corroboration."
            recommendation = "High disinformation risk; verify with reputable news agencies."
        else:
            # Rely on local ML + media forensics when web search is inconclusive or offline
            adjusted = ml_score - (tamper_score * 0.25 if forensics_data else 0.0)
            score = max(8.0, min(92.0, adjusted))
            if score >= 70.0:
                verdict = "REAL / HIGH CREDIBILITY"
                summary = "Local NLP ensemble and media integrity checks indicate credible reporting."
                recommendation = "Likely credible based on local AI analysis; check primary sources for breaking updates."
            elif score >= 45.0:
                verdict = "QUESTIONABLE / UNVERIFIED"
                summary = cross_examiner_data.get("stance_summary", "Mixed or unverified signals detected.")
                recommendation = "Unconfirmed claim. Await official statements or established press coverage."
            else:
                verdict = "FAKE / HIGH RISK"
                summary = "Local NLP ensemble and forensic signals indicate high probability of fabricated or clickbait news."
                recommendation = "High likelihood of fake or manipulated content. Do not share without verification."

        reasoning_steps.append(f"Synthesized final verdict: {verdict} ({round(score, 1)}% credibility).")

        return {
            "verdict": verdict,
            "credibility_score": round(score, 1),
            "reasoning_steps": reasoning_steps,
            "debunk_summary": summary,
            "evidence_citations": citations,
            "action_recommendation": recommendation,
            "engine": "VeriGuard Local Multimodal Consensus Engine",
        }


synthesis_agent = SynthesisAgent()
