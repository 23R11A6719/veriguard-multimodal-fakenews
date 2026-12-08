from typing import Any, Dict, List

TIER_1_SOURCES = {
    "reuters.com", "apnews.com", "bloomberg.com", "afp.com", "bbc.com", "bbc.co.uk",
    "ft.com", "wsj.com", "nytimes.com", "theguardian.com", "lemonde.fr", "npr.org",
    "nature.com", "science.org", "who.int", "cdc.gov", "federalreserve.gov",
    "nasa.gov", "sec.gov", "ecb.europa.eu",
}

FACT_CHECK_DOMAINS = {
    "factcheck.afp.com", "snopes.com", "politifact.com", "factcheck.org",
    "fullfact.org", "leadstories.com", "checkyourfact.com", "reuters.com/fact-check",
}

SATIRE_DOMAINS = {
    "theonion.com", "legorafi.fr", "babylonbee.com", "thedailymash.co.uk",
    "clickhole.com", "borowitzreport.com",
}

DEBUNK_MARKERS = [
    "debunk", "false", "hoax", "fake", "misleading", "no evidence", "unfounded",
    "fact check:", "disinformation", "myth", "conspiracy theory", "incorrectly claims",
    "fabricated", "scam",
]

CONFIRM_MARKERS = [
    "confirms", "announced", "official statement", "reports", "press release",
    "signed", "approved", "published in", "federal reserve said", "agency confirms",
]


class CrossExaminerAgent:
    """Agent 2: Evaluates source domain credibility and stance consensus across gathered evidence."""

    def cross_examine(self, evidence: List[Dict[str, Any]], original_claim: str) -> Dict[str, Any]:
        tier_1_matches = []
        fact_checker_matches = []
        satire_matches = []
        debunk_hits = []
        confirm_hits = []

        for item in evidence:
            domain = item.get("domain", "").lower()
            text = (item.get("title", "") + " " + item.get("snippet", "")).lower()

            if any(t in domain for t in TIER_1_SOURCES):
                tier_1_matches.append(item)
            if any(f in domain for f in FACT_CHECK_DOMAINS):
                fact_checker_matches.append(item)
            if any(s in domain for s in SATIRE_DOMAINS):
                satire_matches.append(item)

            for marker in DEBUNK_MARKERS:
                if marker in text:
                    debunk_hits.append({"marker": marker, "source": domain, "title": item.get("title", "")})
                    break

            for marker in CONFIRM_MARKERS:
                if marker in text:
                    confirm_hits.append({"marker": marker, "source": domain, "title": item.get("title", "")})
                    break

        if satire_matches:
            consensus = "SATIRE_PARODY"
            stance_summary = "Content matches a known satirical publication."
            risk_adjustment = "HIGH"
        elif fact_checker_matches or len(debunk_hits) >= 2:
            consensus = "DEBUNKED_BY_FACT_CHECKERS"
            stance_summary = "Independent fact-checkers or major outlets flagged this claim as false or misleading."
            risk_adjustment = "HIGH"
        elif len(tier_1_matches) >= 2 and len(confirm_hits) >= 1 and len(debunk_hits) == 0:
            consensus = "CONFIRMED_BY_ESTABLISHED_PRESS"
            stance_summary = f"Corroborated by {len(tier_1_matches)} Tier-1 news/scientific institutions without debunk flags."
            risk_adjustment = "LOW"
        elif len(tier_1_matches) == 0 and len(evidence) > 0:
            consensus = "UNVERIFIED_FRINGE_ONLY"
            stance_summary = "Appears only on unverified third-party domains with zero Tier-1 corroboration."
            risk_adjustment = "HIGH"
        else:
            consensus = "INCONCLUSIVE_DEVELOPING"
            stance_summary = "Sparse, offline, or mixed evidence across public web indexes."
            risk_adjustment = "MEDIUM"

        return {
            "agent": "Cross-Examiner Agent (Source Verification)",
            "consensus": consensus,
            "stance_summary": stance_summary,
            "risk_adjustment": risk_adjustment,
            "tier1_sources_count": len(tier_1_matches),
            "fact_checkers_count": len(fact_checker_matches),
            "debunk_indicators": len(debunk_hits),
            "confirm_indicators": len(confirm_hits),
            "analyzed_sources": evidence[:5],
        }


cross_examiner_agent = CrossExaminerAgent()
