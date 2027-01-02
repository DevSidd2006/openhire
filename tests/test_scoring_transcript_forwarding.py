"""Regression tests ensuring ScoringAgent receives interview_transcript so
evidence_backed_coverage validates transcript question IDs against real
exchanges in both EvaluationService and the batch orchestration graph.
"""

from datetime import datetime, timezone

import pytest

from agents.scoring.agent import ScoringAgent
from schemas.evaluation import (
    BehavioralEvaluation,
    CompetencyScore,
    MatchingScore,
    TechnicalEvaluation,
)
from schemas.interview import InterviewAnswer, InterviewQuestion, InterviewTranscript
from schemas.job import Competency, JobDescription
from schemas.resume import ParsedResume
from services.evaluation_service import EvaluationAgentFactories, EvaluationService
from utils.evidence import create_transcript_evidence


def _make_fixtures():
    job = JobDescription(
        job_id="job_1",
        title="Backend Engineer",
        description="Build reliable services",
        competencies=[
            Competency(name="Python", weight=0.5),
            Competency(name="System Design", weight=0.5),
        ],
    )
    resume = ParsedResume(
        candidate_id="cand_1",
        candidate_name="Alex Rivera",
        skills=["Python"],
    )
    transcript = InterviewTranscript(
        interview_id="int_1",
        candidate_id="cand_1",
        job_id="job_1",
        start_time=datetime.now(timezone.utc).isoformat(),
        exchanges=[
            (
                InterviewQuestion(
                    question_id="q_real_1",
                    question_text="Describe your Python work.",
                    category="technical",
                    competency="Python",
                ),
                InterviewAnswer(
                    question_id="q_real_1",
                    answer_text="I built async FastAPI microservices.",
                ),
            ),
        ],
    )
    matching_score = MatchingScore(
        match_id="match_1",
        candidate_id="cand_1",
        job_id="job_1",
        match_score=0.8,
        explanation="Good match",
        confidence=0.9,
    )
    return job, resume, transcript, matching_score


class _FakeTechEvaluator:
    async def run(self, **kwargs):
        valid_ev = create_transcript_evidence(
            text="I built async FastAPI microservices.",
            question_id="q_real_1",
            agent="technical_evaluator",
            explanation="Grounded in Q1",
            candidate_id="cand_1",
            competency="Python",
        )
        fabricated_ev = create_transcript_evidence(
            text="Fabricated quote",
            question_id="q_nonexistent_999",
            agent="technical_evaluator",
            explanation="Ungrounded question id",
            candidate_id="cand_1",
            competency="System Design",
        )
        return {
            "result": {
                "technical_evaluation": TechnicalEvaluation(
                    evaluation_id="tech_1",
                    candidate_id="cand_1",
                    job_id="job_1",
                    interview_id="int_1",
                    technical_score=8.0,
                    competency_scores=[
                        CompetencyScore(
                            competency_name="Python",
                            score=8.5,
                            confidence=0.9,
                            explanation="Strong Python",
                            evidence=[valid_ev],
                        ),
                        CompetencyScore(
                            competency_name="System Design",
                            score=7.5,
                            confidence=0.8,
                            explanation="Claimed design",
                            evidence=[fabricated_ev],
                        ),
                    ],
                    explanation="Tech eval",
                    confidence=0.85,
                )
            }
        }


class _FakeBehavEvaluator:
    async def run(self, **kwargs):
        return {
            "result": {
                "behavioral_evaluation": BehavioralEvaluation(
                    evaluation_id="behav_1",
                    candidate_id="cand_1",
                    job_id="job_1",
                    interview_id="int_1",
                    behavioral_score=8.0,
                    communication=8.0,
                    problem_solving=8.0,
                    teamwork=8.0,
                    adaptability=8.0,
                    competency_scores=[],
                    explanation="Behav eval",
                    confidence=0.85,
                )
            }
        }


class _NoopOptionalAgent:
    async def run(self, **kwargs):
        return {"result": {}}


@pytest.mark.asyncio
async def test_evaluation_service_passes_transcript_to_scoring_agent():
    job, resume, transcript, matching_score = _make_fixtures()

    service = EvaluationService(
        evaluation_repository=None,  # type: ignore[arg-type]
        session_repository=None,  # type: ignore[arg-type]
        transcript_repository=None,  # type: ignore[arg-type]
        application_repository=None,  # type: ignore[arg-type]
        dispatcher=None,  # type: ignore[arg-type]
        job_repository=None,  # type: ignore[arg-type]
        agent_factories=EvaluationAgentFactories(
            technical_evaluator=_FakeTechEvaluator,  # type: ignore[arg-type]
            behavioral_evaluator=_FakeBehavEvaluator,  # type: ignore[arg-type]
            resume_auditor=_NoopOptionalAgent,  # type: ignore[arg-type]
            integrity=_NoopOptionalAgent,  # type: ignore[arg-type]
            bias_checker=_NoopOptionalAgent,  # type: ignore[arg-type]
            scoring=ScoringAgent,
        ),
    )

    report, _warnings, fatal_reason = await service._run_agents(
        job_description=job,
        parsed_resume=resume,
        transcript=transcript,
        matching_score=matching_score,
        candidate_id="cand_1",
        run_id="eval_test_1",
    )

    assert fatal_reason is None
    assert report is not None
    # Python (weight 0.5) references real q_real_1; System Design (weight 0.5)
    # references nonexistent q_nonexistent_999 and must be excluded.
    assert report.scores.evidence_backed_coverage == pytest.approx(0.5)
