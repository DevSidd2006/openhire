"""
Report Generator Agent.
Creates comprehensive candidate evaluation reports.

Evidence policy (P2 Phase 12): this agent derives its report purely from the
already-validated upstream evaluation state (CandidateScores,
TechnicalEvaluation, BehavioralEvaluation, ClaimVerification list,
IntegrityEvaluation, BiasAudit) - it never calls an LLM to "summarize
evidence." Every piece of evidence the report exposes (via
scores.competency_scores[i].evidence, integrity_flags[i].evidence,
bias_flags[i].evidence, claim_verifications[i].evidence) already existed
upstream before this agent ran; this agent only assembles references to it,
never invents new evidence.
"""

import uuid
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent
from schemas.evaluation import (
    BehavioralEvaluation,
    BiasAudit,
    ClaimVerification,
    IntegrityEvaluation,
    TechnicalEvaluation,
)
from schemas.resume import ParsedResume
from schemas.scoring import CandidateReport, CandidateScores


class ReportGeneratorAgent(BaseAgent):
    """Generates comprehensive evaluation reports."""

    def __init__(self, **kwargs):
        super().__init__(name="report_generator", **kwargs)

    async def execute(
        self,
        candidate_scores: CandidateScores,
        parsed_resume: ParsedResume,
        technical_evaluation: TechnicalEvaluation | None = None,
        behavioral_evaluation: BehavioralEvaluation | None = None,
        bias_audit: BiasAudit | None = None,
        integrity_evaluation: IntegrityEvaluation | None = None,
        resume_audits: Optional[List[ClaimVerification]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Generate comprehensive report.

        Args:
            candidate_scores: Synthesized scores
            parsed_resume: Candidate resume
            technical_evaluation: Technical eval (optional)
            behavioral_evaluation: Behavioral eval (optional)
            bias_audit: Bias check (optional)
            integrity_evaluation: Integrity check (optional)
            resume_audits: Resume Auditor's per-claim verification results
                (optional) - previously never reached the report at all (P2
                Phase 10); now surfaced via CandidateReport.claim_verifications
                so their evidence is visible in the final output.

        Returns:
            CandidateReport with all details
        """
        self.logger.info(
            f"Generating report for candidate {parsed_resume.candidate_id}"
        )

        try:
            claim_verifications = resume_audits or []

            recommendation = self._determine_recommendation(
                candidate_scores,
                bias_audit,
                integrity_evaluation,
                claim_verifications,
            )

            # Build report
            report = CandidateReport(
                report_id=f"report_{uuid.uuid4().hex[:8]}",
                candidate_id=parsed_resume.candidate_id,
                job_id=candidate_scores.job_id,
                candidate_name=parsed_resume.candidate_name,
                scores=candidate_scores,
                technical_summary=(
                    technical_evaluation.explanation
                    if technical_evaluation
                    else "No technical evaluation"
                ),
                behavioral_summary=(
                    behavioral_evaluation.explanation
                    if behavioral_evaluation
                    else "No behavioral evaluation"
                ),
                job_fit_summary=(
                    f"Match score: {candidate_scores.job_fit_score:.1f}/10"
                    if candidate_scores.job_fit_score is not None
                    else "Match score: unknown (insufficient resume evidence)"
                ),
                recommendation=recommendation,
                strengths=self._compile_strengths(
                    technical_evaluation, behavioral_evaluation
                ),
                weaknesses=self._compile_weaknesses(
                    technical_evaluation, behavioral_evaluation
                ),
                integrity_flags=(
                    integrity_evaluation.flags if integrity_evaluation else []
                ),
                bias_flags=bias_audit.flags if bias_audit else [],
                claim_verifications=claim_verifications,
                requires_human_review=(
                    (
                        integrity_evaluation
                        and integrity_evaluation.requires_human_review
                    )
                    or (bias_audit and bias_audit.requires_human_review)
                    or any(v.requires_human_review for v in claim_verifications)
                    or self._has_insufficient_evidence_score(candidate_scores)
                    or recommendation == "human_review"
                ),
                explanation=self._generate_summary(candidate_scores, recommendation),
            )

            return {"candidate_report": report}

        except Exception as e:
            self.logger.error(f"Report generation failed: {str(e)}")
            return {"candidate_report": None, "error": str(e)}

    def _has_insufficient_evidence_score(self, scores: CandidateScores) -> bool:
        """True if any competency the scoring rubric drew on was reported
        with evidence_status="insufficient" (P2) - an evaluator claimed a
        score for it but no transcript evidence could be resolved, so a
        human should see that before trusting the number."""
        return any(
            cs.evidence_status == "insufficient" for cs in scores.competency_scores
        )

    def _determine_recommendation(
        self,
        scores: CandidateScores,
        bias_audit: BiasAudit | None = None,
        integrity_eval: IntegrityEvaluation | None = None,
        claim_verifications: Optional[List[ClaimVerification]] = None,
    ) -> str:
        """Determine the automated recommendation from the final score.

        Integrity, bias, and claim-review flags remain informational metadata
        on the report and do not block score-based recommendations.
        """
        final_score = scores.weighted_final_score

        # Score-based recommendation
        if final_score >= 8.5:
            return "strong_candidate"
        elif final_score >= 5.5:
            return "candidate"
        else:
            return "insufficient_evidence"

    def _compile_strengths(
        self,
        tech_eval: TechnicalEvaluation | None = None,
        behav_eval: BehavioralEvaluation | None = None,
    ) -> list:
        """Compile strengths from evaluations."""
        strengths = []
        if tech_eval:
            strengths.extend(tech_eval.strengths[:2])
        if behav_eval:
            strengths.extend(behav_eval.strengths[:2])
        return strengths

    def _compile_weaknesses(
        self,
        tech_eval: TechnicalEvaluation | None = None,
        behav_eval: BehavioralEvaluation | None = None,
    ) -> list:
        """Compile weaknesses from evaluations."""
        weaknesses = []
        if tech_eval:
            weaknesses.extend(tech_eval.weaknesses[:2])
        if behav_eval:
            weaknesses.extend(behav_eval.weaknesses[:2])
        return weaknesses

    def _generate_summary(self, scores: CandidateScores, recommendation: str) -> str:
        """Generate executive summary."""
        job_fit = (
            f"{scores.job_fit_score:.1f}/10"
            if scores.job_fit_score is not None
            else "unknown"
        )
        return (
            f"Recommendation: {recommendation}\n"
            f"Overall Score: {scores.weighted_final_score:.1f}/10\n"
            f"Technical: {scores.technical_score:.1f}/10 | "
            f"Behavioral: {scores.behavioral_score:.1f}/10 | "
            f"Job Fit: {job_fit}\n"
            f"See detailed sections below for evidence."
        )
