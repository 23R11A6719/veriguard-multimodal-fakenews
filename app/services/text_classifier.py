import pickle
import re
from typing import Any, Dict, List

from app.config import ENSEMBLE_MODEL_PATH, SUSPICIOUS_THRESHOLD, VERIFIED_THRESHOLD
from app.services.fact_checker import matcher

SENSATIONAL_WORDS = {
    "shocking", "unbelievable", "mind-blowing", "jaw-dropping", "insane",
    "secret revealed", "they don't want you to know", "miracle cure", "secret cure",
    "you won't believe", "doctors hate this", "exposed", "bombshell", "conspiracy",
    "destroyed", "annihilated", "silenced", "censored", "hidden truth", "wake up",
    "game changer", "plot to destroy", "bizarre trick", "total hoax", "exposed forever",
}

URGENCY_WORDS = {
    "breaking", "urgent", "emergency", "alert", "act now", "warning",
    "before it is deleted", "share now", "must watch", "spread this", "viral",
    "don't ignore", "immediately", "time is running out", "critical alert", "share immediately",
}

OUTRAGE_WORDS = {
    "evil", "corrupt", "traitor", "scandal", "blood on their hands", "scam",
    "puppet", "criminal syndicate", "poisoning", "sinister", "diabolical",
    "tyranny", "enslave", "depopulation", "stolen", "weaponized", "cabal",
}

ATTRIBUTION_PATTERNS = [
    r"\baccording to\b",
    r"\breported by\b",
    r"\bspokesperson\b",
    r"\bofficial statement\b",
    r"\bstudy published in\b",
    r"\bresearchers at\b",
    r"\bdata shows\b",
    r"\bgovernment agency\b",
    r"\bassociated press\b",
    r"\breuters\b",
    r"\bfinancial times\b",
    r"\bcentral bank\b",
    r"\bministry of\b",
    r"\bpeer-reviewed\b",
    r"\bbureau of labor statistics\b",
    r"\bworld health organization\b",
]


class TextCredibilityClassifier:
    """Combines a 3-model ML ensemble (LogReg + ComplementNB + LinearSVC) with stylometrics & fact matching."""

    def __init__(self):
        self.pipeline = None
        self.load_or_train()

    def load_or_train(self) -> None:
        if not ENSEMBLE_MODEL_PATH.exists():
            from app.training.train_models import train_and_seed
            train_and_seed()
            matcher.reload_cache()

        try:
            with open(ENSEMBLE_MODEL_PATH, "rb") as mf:
                self.pipeline = pickle.load(mf)
        except Exception as exc:
            print(f"Warning loading ensemble model, retraining: {exc}")
            from app.training.train_models import train_and_seed
            train_and_seed()
            matcher.reload_cache()
            with open(ENSEMBLE_MODEL_PATH, "rb") as mf:
                self.pipeline = pickle.load(mf)

    def analyze_linguistics(self, text: str) -> Dict[str, Any]:
        lower_text = text.lower()
        words = re.findall(r"\b[a-zA-Z]+\b", text)
        word_count = max(len(words), 1)

        sensational_hits = [w for w in SENSATIONAL_WORDS if w in lower_text]
        sensational_score = min(100.0, (len(sensational_hits) / max(word_count / 15, 1.0)) * 50.0)

        urgency_hits = [w for w in URGENCY_WORDS if w in lower_text]
        urgency_score = min(100.0, (len(urgency_hits) / max(word_count / 20, 1.0)) * 50.0)

        outrage_hits = [w for w in OUTRAGE_WORDS if w in lower_text]
        outrage_score = min(100.0, (len(outrage_hits) / max(word_count / 15, 1.0)) * 50.0)

        all_caps_words = [w for w in words if len(w) > 2 and w.isupper()]
        caps_ratio = len(all_caps_words) / word_count
        caps_penalty = min(100.0, caps_ratio * 250.0)

        exclamation_count = text.count("!")
        question_count = text.count("?")
        excessive_punct = (exclamation_count >= 2) or (question_count >= 2) or ("!?" in text) or ("?!" in text)

        attribution_hits = [
            pattern.replace(r"\b", "")
            for pattern in ATTRIBUTION_PATTERNS
            if re.search(pattern, lower_text)
        ]
        objectivity_score = min(100.0, len(attribution_hits) * 35.0 + 30.0)

        flags: List[str] = []
        if sensational_hits:
            flags.append(f"Sensationalist buzzwords detected: {', '.join(sensational_hits[:3])}")
        if urgency_hits:
            flags.append(f"Artificial urgency & viral bait detected: {', '.join(urgency_hits[:3])}")
        if outrage_hits:
            flags.append(f"Emotional / conspiracy triggers detected: {', '.join(outrage_hits[:3])}")
        if caps_ratio > 0.2:
            flags.append(f"Aggressive capitalization ({round(caps_ratio * 100)}% ALL-CAPS words)")
        if excessive_punct:
            flags.append("Abnormal punctuation (excessive exclamation/question marks)")
        if len(attribution_hits) == 0 and word_count > 15:
            flags.append("Lacks named verifiable sources or journalistic attribution")
        elif attribution_hits:
            flags.append(f"Positive: Verifiable attribution found ({', '.join(attribution_hits[:2])})")

        return {
            "sensationalism": round(sensational_score, 1),
            "urgency": round(urgency_score, 1),
            "outrage": round(outrage_score, 1),
            "caps_penalty": round(caps_penalty, 1),
            "objectivity": round(objectivity_score, 1),
            "sensational_hits": sensational_hits,
            "urgency_hits": urgency_hits,
            "outrage_hits": outrage_hits,
            "attribution_hits": attribution_hits,
            "flags": flags,
        }

    def predict_ensemble(self, text: str) -> Dict[str, Any]:
        """Returns overall ensemble probability of real news + per-model breakdown."""
        if self.pipeline is None:
            return {"ensemble_prob": 0.5, "per_model": {}}

        try:
            probs = self.pipeline.predict_proba([text])[0]
            ensemble_prob = float(probs[1])

            features = self.pipeline.named_steps["features"].transform([text])
            ensemble = self.pipeline.named_steps["ensemble"]
            per_model = {}
            for name, est in zip(
                [n for n, _ in ensemble.estimators],
                ensemble.estimators_,
            ):
                p = float(est.predict_proba(features)[0][1])
                per_model[name] = round(p * 100, 1)

            return {
                "ensemble_prob": round(ensemble_prob, 4),
                "per_model": per_model,
            }
        except Exception as exc:
            print(f"Ensemble prediction error: {exc}")
            return {"ensemble_prob": 0.5, "per_model": {}}

    def analyze(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {
                "credibility_score": 50.0,
                "verdict": "UNVERIFIED",
                "risk_level": "MEDIUM",
                "summary": "No text provided for analysis.",
                "ml_score": 50.0,
                "sensationalism_score": 0.0,
                "fact_match_score": 0.0,
                "fact_match": None,
                "flags": ["No text provided"],
                "details": {},
            }

        ling = self.analyze_linguistics(text)
        ml_info = self.predict_ensemble(text)
        ml_prob = ml_info["ensemble_prob"]
        ml_score = round(ml_prob * 100, 1)

        fact_match = matcher.match(text)
        fact_match_score = fact_match["similarity"] if fact_match else 0.0

        raw_score = (
            (ml_score * 0.50)
            + (ling["objectivity"] * 0.22)
            - (ling["sensationalism"] * 0.13)
            - (ling["urgency"] * 0.10)
            - (ling["caps_penalty"] * 0.05)
        )

        final_score = max(5.0, min(98.0, raw_score))
        flags = list(ling["flags"])

        if fact_match:
            verdict_lower = fact_match["verdict"].lower()
            if any(k in verdict_lower for k in ["false", "debunked", "misleading", "fake", "satire"]):
                penalty_factor = fact_match["similarity"] / 100.0
                final_score = max(4.0, final_score * (1.0 - (0.8 * penalty_factor)))
                flags.insert(0, f"CRITICAL: Matches known debunked claim ({fact_match['source']}: '{fact_match['claim']}')")
            elif any(k in verdict_lower for k in ["true", "verified", "correct"]):
                boost_factor = fact_match["similarity"] / 100.0
                final_score = min(98.0, final_score + (30.0 * boost_factor))
                flags.insert(0, f"VERIFIED: Matches confirmed factual reporting ({fact_match['source']})")

        final_score = round(final_score, 1)

        if final_score >= VERIFIED_THRESHOLD:
            verdict = "REAL / HIGH CREDIBILITY"
            risk_level = "LOW"
            summary = "Content aligns with authentic, attributed journalistic reporting and shows low disinformation risk."
        elif final_score >= SUSPICIOUS_THRESHOLD:
            verdict = "QUESTIONABLE / UNVERIFIED"
            risk_level = "MEDIUM"
            summary = "Mixed linguistic signals or insufficient attribution; verify with primary sources."
        else:
            verdict = "FAKE / HIGH RISK"
            risk_level = "HIGH"
            summary = "High likelihood of disinformation, clickbait manipulation, or unverified viral rumor."

        return {
            "credibility_score": final_score,
            "verdict": verdict,
            "risk_level": risk_level,
            "summary": summary,
            "ml_score": ml_score,
            "sensationalism_score": ling["sensationalism"],
            "fact_match_score": fact_match_score,
            "fact_match": fact_match,
            "flags": flags,
            "details": {
                "linguistics": ling,
                "ml_probability": ml_prob,
                "per_model_scores": ml_info["per_model"],
                "fact_match": fact_match,
            },
        }


classifier = TextCredibilityClassifier()
