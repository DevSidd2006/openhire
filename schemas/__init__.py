"""
Pydantic schemas for all data structures.
"""

from schemas.audit import AuditLog, PipelineRun
from schemas.evaluation import (
    BehavioralEvaluation,
    BiasAudit,
    ClaimVerification,
    CompetencyScore,
    EvidenceItem,
    IntegrityEvaluation,
    MatchingScore,
    TechnicalEvaluation,
)
from schemas.interview import (
    CompetencySignal,
    InterviewAnswer,
    InterviewQuestion,
    InterviewState,
    InterviewTranscript,
    NextQuestionDecision,
    QuestionAction,
    QuestionType,
)
from schemas.job import Competency, JobDescription, Requirement
from schemas.llm_outputs import (
    AdaptiveQuestionResult,
    AnswerEvaluationResult,
    BehavioralEvaluationResult,
    BiasCheckResult,
    BiasFlagResult,
    ClaimVerificationResult,
    CompetencyJudgment,
    IntegrityCheckResult,
    IntegrityFlagResult,
    InterviewQuestionResult,
    JDAnalysisResult,
    RawCompetency,
    ResumeCertificationExtract,
    ResumeEducationExtract,
    ResumeParseResult,
    ResumeProjectExtract,
    ResumeWorkExperienceExtract,
    TechnicalEvaluationResult,
)
from schemas.resume import (
    Certification,
    Education,
    ParsedResume,
    Project,
    ResumeClaim,
    WorkExperience,
)
from schemas.scoring import (
    CandidateLeaderboard,
    CandidateReport,
    CandidateScores,
    LeaderboardEntry,
)

__all__ = [
    # Job
    "JobDescription",
    "Competency",
    "Requirement",
    # Resume
    "ParsedResume",
    "Education",
    "WorkExperience",
    "Project",
    "Certification",
    "ResumeClaim",
    # Interview
    "InterviewQuestion",
    "InterviewAnswer",
    "InterviewTranscript",
    "InterviewState",
    "QuestionType",
    "QuestionAction",
    "CompetencySignal",
    "NextQuestionDecision",
    # Evaluation
    "EvidenceItem",
    "CompetencyScore",
    "TechnicalEvaluation",
    "BehavioralEvaluation",
    "ClaimVerification",
    "IntegrityEvaluation",
    "BiasAudit",
    "MatchingScore",
    # Scoring
    "CandidateScores",
    "CandidateReport",
    "CandidateLeaderboard",
    "LeaderboardEntry",
    # Audit
    "AuditLog",
    "PipelineRun",
    # LLM output contracts (P1)
    "CompetencyJudgment",
    "TechnicalEvaluationResult",
    "BehavioralEvaluationResult",
    "ClaimVerificationResult",
    "IntegrityFlagResult",
    "IntegrityCheckResult",
    "BiasFlagResult",
    "BiasCheckResult",
    "InterviewQuestionResult",
    "RawCompetency",
    "JDAnalysisResult",
    "AnswerEvaluationResult",
    "AdaptiveQuestionResult",
    "ResumeEducationExtract",
    "ResumeWorkExperienceExtract",
    "ResumeProjectExtract",
    "ResumeCertificationExtract",
    "ResumeParseResult",
]
