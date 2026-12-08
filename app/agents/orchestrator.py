import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from app.agents.cross_examiner_agent import cross_examiner_agent
from app.agents.investigator_agent import investigator_agent
from app.agents.synthesis_agent import synthesis_agent


class MultiAgentOrchestrator:
    """Coordinates Investigator, Cross-Examiner, and Multimodal Synthesis agents."""

    def run_investigation(
        self,
        claim_text: str,
        modality: str = "text",
        forensics_data: Optional[Dict[str, Any]] = None,
        ml_score: float = 50.0,
        api_key: Optional[str] = None,
        image_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        start_time = time.time()
        agent_timeline = []

        t0 = time.time()
        investigator_result = investigator_agent.investigate(claim_text)
        agent_timeline.append(
            {
                "agent": "Agent 1: Web Investigator",
                "action": f"Searched web & fact-checks for '{investigator_result['query_used']}'",
                "findings": f"Found {investigator_result['sources_found']} live references",
                "duration": f"{round(time.time() - t0, 2)}s",
            }
        )

        t1 = time.time()
        cross_exam_result = cross_examiner_agent.cross_examine(
            investigator_result.get("evidence", []),
            claim_text,
        )
        agent_timeline.append(
            {
                "agent": "Agent 2: Bias & Fact Cross-Examiner",
                "action": "Cross-referenced domains against credibility matrix",
                "findings": f"{cross_exam_result['consensus']}: {cross_exam_result['stance_summary']}",
                "duration": f"{round(time.time() - t1, 2)}s",
            }
        )

        t2 = time.time()
        gemini_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if gemini_key:
            synthesis_result = synthesis_agent.synthesize_with_gemini(
                api_key=gemini_key,
                claim=claim_text,
                modality=modality,
                investigator_data=investigator_result,
                cross_examiner_data=cross_exam_result,
                forensics_data=forensics_data,
                ml_score=ml_score,
                image_path=image_path,
            )
        else:
            synthesis_result = synthesis_agent.synthesize_locally(
                claim=claim_text,
                modality=modality,
                investigator_data=investigator_result,
                cross_examiner_data=cross_exam_result,
                forensics_data=forensics_data,
                ml_score=ml_score,
            )

        agent_timeline.append(
            {
                "agent": "Agent 3: Multimodal Synthesis",
                "action": f"Evaluated via {synthesis_result.get('engine', 'Local Consensus')}",
                "findings": f"{synthesis_result.get('verdict')} ({synthesis_result.get('credibility_score')}%)",
                "duration": f"{round(time.time() - t2, 2)}s",
            }
        )

        return {
            "multi_agent_active": True,
            "total_duration": f"{round(time.time() - start_time, 2)}s",
            "engine": synthesis_result.get("engine", "VeriGuard Local Multimodal Consensus Engine"),
            "agent_timeline": agent_timeline,
            "verdict": synthesis_result.get("verdict"),
            "credibility_score": synthesis_result.get("credibility_score"),
            "debunk_summary": synthesis_result.get("debunk_summary"),
            "reasoning_steps": synthesis_result.get("reasoning_steps", []),
            "evidence_citations": synthesis_result.get("evidence_citations", []),
            "action_recommendation": synthesis_result.get("action_recommendation"),
            "raw_evidence": investigator_result.get("evidence", []),
        }


orchestrator = MultiAgentOrchestrator()
