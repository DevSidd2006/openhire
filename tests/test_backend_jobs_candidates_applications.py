"""
Chunk 2: Job / Candidate / Application backend.

Covers the new application layer built around the EXISTING
`JDAnalyzerAgent`, `ResumeParserAgent` and `ResumeMatcherAgent` - no agent,
provider, or matching algorithm is reimplemented here, so these tests
exercise the real (mock-provider) agents end-to-end, exactly as
tests/test_backend_foundation.py does for the interview engine.

Also pins the Application -> Interview bridge introduced in
api/routes/interview.py: `CreateSessionRequest.application_id` is optional
and additive, and the pre-existing `/sessions` contract must be completely
unaffected when it is omitted.
"""

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from core.dependencies import get_job_service
from core.errors import ConflictError, DependencyError, NotFoundError
from repositories.interfaces import (
    ApplicationRepository,
    CandidateRecord,
    CandidateRepository,
    JobRecord,
    JobRepository,
    RubricRepository,
)
from repositories.memory import (
    InMemoryApplicationRepository,
    InMemoryCandidateRepository,
    InMemoryJobRepository,
    InMemoryRubricRepository,
)
from schemas.application import ApplicationStatus
from schemas.evaluation import MatchingScore
from schemas.job import JobDescription
from services.application_service import ApplicationService, evaluate_shortlist_status
from services.candidate_service import CandidateService
from services.job_service import JobService
from services.matching_service import MatchingService
from tests.rubric_fixtures import approved_rubric

# ---------------------------------------------------------------------------
# Fixtures / sample data
# ---------------------------------------------------------------------------

_JD_TEXT = """
Senior Python Backend Developer

We are looking for a Senior Python Backend Developer.

Requirements:
- 5+ years of Python development
- Strong async/await experience
- Experience with REST APIs and SQL

Preferred:
- Kubernetes experience
"""

_RESUME_TEXT_STRONG = """
Jane Doe
Senior Backend Engineer, 6 years experience.
Skills: Python, FastAPI, SQL, REST APIs, Docker, Kubernetes, PostgreSQL.
"""

_RESUME_TEXT_WEAK = """
John Smith
Junior developer, 1 year experience.
Skills: HTML, CSS.
"""


@pytest.fixture
def app():
    return create_app()


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


def _job_service() -> JobService:
    return JobService(job_repository=InMemoryJobRepository())


def _candidate_service() -> CandidateService:
    return CandidateService(candidate_repository=InMemoryCandidateRepository())


class _StubSemanticScreening:
    """Deterministic stand-in for SemanticScreeningService.

    Injected everywhere so these tests never reach a real embedding
    provider; the semantic score's own behaviour is covered in
    tests/test_semantic_screening.py.
    """

    def __init__(self, score=0.5):
        self._score = score

    async def score(self, job, resume):
        return self._score


def _application_service(
    *,
    job_repository: JobRepository = None,
    candidate_repository: CandidateRepository = None,
    application_repository: ApplicationRepository = None,
    rubric_repository: RubricRepository = None,
    semantic_screening_service=None,
) -> ApplicationService:
    return ApplicationService(
        application_repository=application_repository
        or InMemoryApplicationRepository(),
        job_repository=job_repository or InMemoryJobRepository(),
        candidate_repository=candidate_repository or InMemoryCandidateRepository(),
        matching_service=MatchingService(),
        rubric_repository=rubric_repository,
        semantic_screening_service=semantic_screening_service
        or _StubSemanticScreening(),
    )


def _matching_score(
    *, match_score: float | None, needs_human_review: bool
) -> MatchingScore:
    return MatchingScore(
        match_id="match_test",
        candidate_id="candidate_test",
        job_id="job_test",
        match_score=match_score,
        needs_human_review=needs_human_review,
        explanation="test score",
        confidence=0.9,
    )


async def _seeded_rubric_repo(job_id: str) -> InMemoryRubricRepository:
    """A repo holding one APPROVED rubric for `job_id`.

    Matching is rubric-driven: without an approved rubric the job is
    deliberately not scorable and applications are parked as SCORING_PENDING.
    """
    repo = InMemoryRubricRepository()
    rubric = approved_rubric(job_id=job_id)
    await repo.save(rubric.model_copy(update={"status": "draft"}))
    await repo.approve(rubric.rubric_id)
    return repo


async def _seed_job(
    job_repo: JobRepository, job_service: JobService = None
) -> JobRecord:
    service = job_service or JobService(job_repository=job_repo)
    return await service.create_job(description=_JD_TEXT)


async def _seed_candidate(
    candidate_repo: CandidateRepository,
    resume_text=_RESUME_TEXT_STRONG,
    name="Jane Doe",
    candidate_service: CandidateService = None,
    user_id: str | None = None,
) -> CandidateRecord:
    service = candidate_service or CandidateService(candidate_repository=candidate_repo)
    user_id = user_id or "user_test"
    return await service.register_candidate(
        resume_text=resume_text, candidate_name=name, user_id=user_id
    )


async def _seed_candidate_record(
    candidate_repo: CandidateRepository,
    *,
    candidate_id: str,
    name: str,
    skills: list,
    total_experience_years: float,
    user_id: str | None = None,
) -> CandidateRecord:
    """Seed a CandidateRecord with CONTROLLED skills/experience, bypassing
    ResumeParserAgent entirely.

    MockLLMProvider's resume-parse response (providers/llm/mock.py) is a
    fixed deterministic payload that ignores the input resume text - so two
    different resumes parsed through the mock provider produce IDENTICAL
    skills/experience, and can never be told apart by the (real, unchanged)
    ResumeMatcherAgent. This helper creates the differentiated fixture data
    the matching-ranking tests need directly, the same way a real provider's
    varying output would - it does not change or bypass matching itself.
    """
    from schemas.resume import ParsedResume

    user_id = user_id or f"user_{candidate_id[-8:]}"
    resume = ParsedResume(
        candidate_id=candidate_id,
        candidate_name=name,
        skills=skills,
        total_experience_years=total_experience_years,
    )
    return await candidate_repo.save(
        CandidateRecord(candidate_id=candidate_id, user_id=user_id, resume=resume)
    )


# ---------------------------------------------------------------------------
# JobService
# ---------------------------------------------------------------------------


class TestJobService:
    @pytest.mark.asyncio
    async def test_create_job_analyzes_raw_text_into_a_structured_job(self):
        """Reuses JDAnalyzerAgent - not a new extraction path."""
        service = _job_service()
        record = await service.create_job(description=_JD_TEXT)
        assert record.job_id.startswith("job_")
        assert record.job.title  # extracted, not empty
        assert record.job.competencies  # extracted, not empty
        assert record.is_active is True

    @pytest.mark.asyncio
    async def test_create_job_accepts_a_caller_supplied_job_id(self):
        service = _job_service()
        record = await service.create_job(description=_JD_TEXT, job_id="job_custom_1")
        assert record.job_id == "job_custom_1"
        assert record.job.job_id == "job_custom_1"

    @pytest.mark.asyncio
    async def test_create_job_rejects_a_duplicate_caller_supplied_job_id(self):
        """save() is an upsert; a second POST must not replace the first job."""
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        original = await service.create_job(
            description=_JD_TEXT,
            job_id="job_duplicate",
            title="Original title",
            created_by_user_id="user_original",
        )

        with pytest.raises(ConflictError):
            await service.create_job(
                description=_JD_TEXT,
                job_id="job_duplicate",
                title="Replacement title",
                created_by_user_id="user_attacker",
            )

        stored = await repo.get("job_duplicate")
        assert stored.created_by_user_id == "user_original"
        assert stored.job.title == "Original title"
        assert stored.created_at == original.created_at

    @pytest.mark.asyncio
    async def test_create_job_without_an_id_still_generates_distinct_ids(self):
        service = _job_service()
        first = await service.create_job(description=_JD_TEXT, job_id="job_duplicate")
        second = await service.create_job(description=_JD_TEXT)
        third = await service.create_job(description=_JD_TEXT)

        assert second.job_id.startswith("job_")
        assert third.job_id.startswith("job_")
        assert len({first.job_id, second.job_id, third.job_id}) == 3

    @pytest.mark.asyncio
    async def test_get_job_not_found_raises_not_found(self):
        with pytest.raises(NotFoundError):
            await _job_service().get_job("never-existed")

    @pytest.mark.asyncio
    async def test_list_jobs_excludes_archived_by_default(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        record = await service.create_job(description=_JD_TEXT)
        await service.archive_job(record.job_id)

        assert await service.list_jobs() == []
        assert len(await service.list_jobs(include_archived=True)) == 1

    @pytest.mark.asyncio
    async def test_update_job_applies_only_the_fields_given(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        record = await service.create_job(description=_JD_TEXT)
        original_title = record.job.title

        updated = await service.update_job(record.job_id, {"department": "Platform"})
        assert updated.job.department == "Platform"
        assert updated.job.title == original_title  # untouched

    @pytest.mark.asyncio
    async def test_update_job_rejects_invalid_competency_weights(self):
        """Reconstructing via JobDescription(**merged) re-runs its own
        validator - an edit that breaks "weights sum to 1.0" must be
        rejected, not silently stored."""
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        record = await service.create_job(description=_JD_TEXT)

        with pytest.raises(ValueError, match="sum to 1.0"):
            await service.update_job(
                record.job_id,
                {
                    "competencies": [
                        {"name": "Python", "weight": 0.9},
                        {"name": "SQL", "weight": 0.9},
                    ]
                },
            )

    @pytest.mark.asyncio
    async def test_update_job_on_archived_job_is_a_conflict(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        record = await service.create_job(description=_JD_TEXT)
        await service.archive_job(record.job_id)

        with pytest.raises(ConflictError):
            await service.update_job(record.job_id, {"department": "Platform"})

    @pytest.mark.asyncio
    async def test_archive_job_is_idempotent(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        record = await service.create_job(description=_JD_TEXT)

        first = await service.archive_job(record.job_id)
        second = await service.archive_job(record.job_id)
        assert first.is_active is False
        assert second.is_active is False

    @pytest.mark.asyncio
    async def test_archive_unknown_job_is_not_found(self):
        with pytest.raises(NotFoundError):
            await _job_service().archive_job("never-existed")

    @pytest.mark.asyncio
    async def test_job_analysis_failure_is_a_dependency_error_not_a_fabricated_job(
        self,
    ):
        """JDAnalyzerAgent never fabricates a JobDescription on failure - a
        None result must surface as an explicit, typed failure."""

        class _BrokenAnalyzer:
            async def run(self, **kwargs):
                return {"result": {"job_description": None, "error": "LLM exploded"}}

        service = JobService(
            job_repository=InMemoryJobRepository(),
            jd_analyzer_factory=lambda: _BrokenAnalyzer(),
        )
        with pytest.raises(DependencyError):
            await service.create_job(description=_JD_TEXT)

    @pytest.mark.asyncio
    async def test_create_job_rejects_a_blank_analyzer_title(self):
        """The request title is optional; when it is omitted the analyzer's
        title is the persisted one, so it must satisfy the same nonblank
        invariant as a caller-supplied title."""

        class _BlankTitleAnalyzer:
            async def run(self, **kwargs):
                return {
                    "result": {
                        "job_description": JobDescription(
                            job_id=kwargs["job_id"],
                            title="   ",
                            description=_JD_TEXT,
                        )
                    }
                }

        service = JobService(
            job_repository=InMemoryJobRepository(),
            jd_analyzer_factory=lambda: _BlankTitleAnalyzer(),
        )

        with pytest.raises(DependencyError):
            await service.create_job(description=_JD_TEXT)

    @pytest.mark.asyncio
    async def test_create_job_rejects_an_oversized_analyzer_title(self):
        class _OversizedTitleAnalyzer:
            async def run(self, **kwargs):
                return {
                    "result": {
                        "job_description": JobDescription(
                            job_id=kwargs["job_id"],
                            title="x" * 301,
                            description=_JD_TEXT,
                        )
                    }
                }

        repo = InMemoryJobRepository()
        service = JobService(
            job_repository=repo,
            jd_analyzer_factory=lambda: _OversizedTitleAnalyzer(),
        )

        with pytest.raises(DependencyError):
            await service.create_job(description=_JD_TEXT)
        assert await repo.list_jobs() == []

    @pytest.mark.asyncio
    async def test_create_job_drafts_and_approves_a_rubric_automatically(self):
        """The product flow has no recruiter step between posting a job and
        the leaderboard - shortlisting is rubric-decided, so a job must be
        scorable the instant it is created, not after a separate manual
        draft-then-approve visit to job-detail.html."""

        class _StubGenerator:
            async def execute(self, job_description, **kwargs):
                return {
                    "rubric": approved_rubric(version=1).model_copy(
                        update={"job_id": None, "status": "draft"}
                    )
                }

        rubric_repo = InMemoryRubricRepository()
        service = JobService(
            job_repository=InMemoryJobRepository(),
            rubric_repository=rubric_repo,
            rubric_generator_factory=lambda: _StubGenerator(),
        )
        job = await service.create_job(description=_JD_TEXT)

        rubric = await rubric_repo.get_approved_for_job(job.job_id)
        assert rubric is not None
        assert rubric.job_id == job.job_id
        assert rubric.status == "approved"

    @pytest.mark.asyncio
    async def test_rubric_generation_failure_archives_the_job_and_raises(self):
        """The job row must be saved BEFORE the rubric is drafted -
        PostgresRubricRepository's job_rubrics.job_id has a foreign-key
        constraint on jobs.job_id, so a rubric cannot be inserted for a job
        that doesn't exist yet. Since there is no cross-repository
        transaction to roll the JobRecord back with, a rubric failure
        instead archives the just-created job as a compensating action, so
        it is never left live-but-unscorable."""

        job_repo = InMemoryJobRepository()

        class _BrokenGenerator:
            async def execute(self, job_description, **kwargs):
                raise RuntimeError("rubric LLM exploded")

        service = JobService(
            job_repository=job_repo,
            rubric_repository=InMemoryRubricRepository(),
            rubric_generator_factory=lambda: _BrokenGenerator(),
        )
        with pytest.raises(DependencyError):
            await service.create_job(description=_JD_TEXT, job_id="job_broken_rubric")

        archived = await job_repo.get("job_broken_rubric")
        assert (
            archived is not None
        ), "the JobRecord must still exist (it was saved before the FK-dependent rubric step)"
        assert (
            archived.is_active is False
        ), "a job whose rubric failed must be archived, not left live"
        assert archived.rubric_generation_failed is True

    @pytest.mark.asyncio
    async def test_failed_auto_rubric_job_can_be_retried_by_its_creator(self):
        """A retry with the caller's original id must be possible after the
        compensating archive, but only for the same creator and only for a
        job that failed during rubric generation."""

        class _SometimesBrokenGenerator:
            def __init__(self):
                self.calls = 0

            async def execute(self, job_description, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("rubric LLM exploded once")
                return {
                    "rubric": approved_rubric(version=1).model_copy(
                        update={"job_id": None, "status": "draft"}
                    )
                }

        generator = _SometimesBrokenGenerator()
        job_repo = InMemoryJobRepository()
        rubric_repo = InMemoryRubricRepository()
        service = JobService(
            job_repository=job_repo,
            rubric_repository=rubric_repo,
            rubric_generator_factory=lambda: generator,
        )

        with pytest.raises(DependencyError):
            await service.create_job(
                description=_JD_TEXT,
                job_id="job_retry",
                created_by_user_id="user_owner",
            )

        with pytest.raises(ConflictError):
            await service.create_job(
                description=_JD_TEXT,
                job_id="job_retry",
                created_by_user_id="user_other",
            )

        retried = await service.create_job(
            description=_JD_TEXT,
            job_id="job_retry",
            created_by_user_id="user_owner",
        )

        assert retried.is_active is True
        assert retried.rubric_generation_failed is False
        assert await rubric_repo.get_approved_for_job("job_retry") is not None

    @pytest.mark.asyncio
    async def test_normally_archived_job_id_cannot_be_reclaimed(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        original = await service.create_job(
            description=_JD_TEXT,
            job_id="job_archived",
            title="Original",
            created_by_user_id="user_owner",
        )
        await service.archive_job(original.job_id)

        with pytest.raises(ConflictError):
            await service.create_job(
                description=_JD_TEXT,
                job_id="job_archived",
                title="Replacement",
                created_by_user_id="user_owner",
            )

        stored = await repo.get("job_archived")
        assert stored.job.title == "Original"
        assert stored.is_active is False

    @pytest.mark.asyncio
    async def test_create_job_without_a_rubric_repository_skips_auto_rubric(self):
        """Backward compatible: callers that construct JobService without a
        rubric_repository (as most of this test file's other tests do) keep
        working exactly as before - only the real app wiring
        (core/dependencies.py) always supplies one."""
        service = JobService(job_repository=InMemoryJobRepository())
        job = await service.create_job(description=_JD_TEXT)
        assert job.job_id is not None

    @pytest.mark.asyncio
    async def test_create_practice_job_stamps_is_practice_and_creator(self):
        service = JobService(job_repository=InMemoryJobRepository())
        job = await service.create_job(
            description=_JD_TEXT,
            is_practice=True,
            created_by_user_id="user_candidate1",
        )
        assert job.is_practice is True
        assert job.created_by_user_id == "user_candidate1"

    @pytest.mark.asyncio
    async def test_create_real_job_defaults_to_not_practice(self):
        service = JobService(job_repository=InMemoryJobRepository())
        job = await service.create_job(description=_JD_TEXT)
        assert job.is_practice is False
        assert job.created_by_user_id is None

    @pytest.mark.asyncio
    async def test_list_jobs_excludes_practice_jobs(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        real = await service.create_job(description=_JD_TEXT)
        practice = await service.create_job(
            description=_JD_TEXT,
            is_practice=True,
            created_by_user_id="user_candidate1",
        )

        listed = await service.list_jobs()
        listed_ids = {j.job_id for j in listed}
        assert real.job_id in listed_ids
        assert practice.job_id not in listed_ids

    @pytest.mark.asyncio
    async def test_list_practice_jobs_for_user_is_scoped_to_that_user(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        mine = await service.create_job(
            description=_JD_TEXT,
            is_practice=True,
            created_by_user_id="user_a",
        )
        await service.create_job(
            description=_JD_TEXT,
            is_practice=True,
            created_by_user_id="user_b",
        )
        await service.create_job(description=_JD_TEXT)  # a real job

        mine_list = await service.list_practice_jobs_for_user("user_a")
        assert [j.job_id for j in mine_list] == [mine.job_id]


# ---------------------------------------------------------------------------
# CandidateService
# ---------------------------------------------------------------------------


class TestCandidateService:
    @pytest.mark.asyncio
    async def test_register_candidate_parses_raw_resume_text(self):
        service = _candidate_service()
        record = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG,
            candidate_name="Jane Doe",
            user_id="user_test",
        )
        assert record.candidate_id.startswith("cand_")
        assert record.resume.candidate_name == "Jane Doe"
        assert record.used_fallback is False

    @pytest.mark.asyncio
    async def test_register_candidate_accepts_a_caller_supplied_candidate_id(self):
        service = _candidate_service()
        record = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG,
            candidate_name="Jane Doe",
            user_id="user_owner",
            candidate_id="cand_custom_1",
        )
        assert record.candidate_id == "cand_custom_1"
        assert record.resume.candidate_id == "cand_custom_1"

    @pytest.mark.asyncio
    async def test_register_candidate_rejects_a_duplicate_caller_supplied_id(self):
        """A second POST must not take over another user's candidate profile."""
        repo = InMemoryCandidateRepository()
        service = CandidateService(candidate_repository=repo)
        original = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG,
            candidate_name="Jane Doe",
            user_id="user_owner",
            candidate_id="cand_duplicate",
        )

        with pytest.raises(ConflictError):
            await service.register_candidate(
                resume_text=_RESUME_TEXT_WEAK,
                candidate_name="John Smith",
                user_id="user_attacker",
                candidate_id="cand_duplicate",
            )

        stored = await repo.get("cand_duplicate")
        assert stored.user_id == "user_owner"
        assert stored.resume.candidate_name == "Jane Doe"
        assert stored.created_at == original.created_at

    @pytest.mark.asyncio
    async def test_register_candidate_without_an_id_still_generates_distinct_ids(self):
        service = _candidate_service()
        first = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG, candidate_name="Jane", user_id="user_test"
        )
        second = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG, candidate_name="Jane", user_id="user_test"
        )

        assert first.candidate_id.startswith("cand_")
        assert second.candidate_id.startswith("cand_")
        assert first.candidate_id != second.candidate_id

    @pytest.mark.asyncio
    async def test_get_candidate_not_found_raises_not_found(self):
        with pytest.raises(NotFoundError):
            await _candidate_service().get_candidate("never-existed")

    @pytest.mark.asyncio
    async def test_list_candidates(self):
        repo = InMemoryCandidateRepository()
        service = CandidateService(candidate_repository=repo)
        await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG, candidate_name="Jane", user_id="user_test"
        )
        await service.register_candidate(
            resume_text=_RESUME_TEXT_WEAK, candidate_name="John", user_id="user_test"
        )
        assert len(await service.list_candidates()) == 2

    @pytest.mark.asyncio
    async def test_update_candidate_direct_field_patch(self):
        repo = InMemoryCandidateRepository()
        service = CandidateService(candidate_repository=repo)
        record = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG, candidate_name="Jane", user_id="user_test"
        )

        updated = await service.update_candidate(
            record.candidate_id, patch={"skills": ["Python", "Go"]}
        )
        assert updated.resume.skills == ["Python", "Go"]
        # Unset fields survive the patch untouched.
        assert updated.resume.candidate_name == "Jane"

    @pytest.mark.asyncio
    async def test_update_candidate_reparse_replaces_the_resume(self):
        repo = InMemoryCandidateRepository()
        service = CandidateService(candidate_repository=repo)
        record = await service.register_candidate(
            resume_text=_RESUME_TEXT_STRONG, candidate_name="Jane", user_id="user_test"
        )
        original_skills = record.resume.skills

        updated = await service.update_candidate(
            record.candidate_id, resume_text=_RESUME_TEXT_WEAK
        )
        # candidate_name is a caller-supplied argument to ResumeParserAgent,
        # not something the (mock) LLM extracts - it must survive a reparse.
        assert updated.resume.candidate_name == "Jane"
        # MockLLMProvider's resume-parse response is a fixed deterministic
        # payload regardless of input text, so a reparse yields identical
        # extracted fields - this only proves the parser ran again, not that
        # its output differs (a real provider's would).
        assert original_skills == updated.resume.skills

    @pytest.mark.asyncio
    async def test_candidate_parse_failure_is_a_dependency_error(self):
        class _BrokenParser:
            async def run(self, **kwargs):
                return {
                    "result": {
                        "parsed_resume": None,
                        "error": "even the fallback failed",
                    }
                }

        service = CandidateService(
            candidate_repository=InMemoryCandidateRepository(),
            resume_parser_factory=lambda: _BrokenParser(),
        )
        with pytest.raises(DependencyError):
            await service.register_candidate(
                resume_text=_RESUME_TEXT_STRONG,
                candidate_name="Jane",
                user_id="user_test",
            )


# ---------------------------------------------------------------------------
# ApplicationService: apply / duplicate / matching / shortlisting
# ---------------------------------------------------------------------------


class TestApplicationServiceApply:
    @pytest.mark.asyncio
    async def test_apply_creates_a_submitted_application(self):
        job_repo, candidate_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)
        service = _application_service(
            job_repository=job_repo, candidate_repository=candidate_repo
        )

        application = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )
        assert application.status == ApplicationStatus.SUBMITTED
        assert application.application_id.startswith("app_")
        assert application.matching_score is None

    def test_review_flag_does_not_block_rubric_shortlist(self):
        score = _matching_score(match_score=0.80, needs_human_review=True)
        assert evaluate_shortlist_status(score) == ApplicationStatus.SHORTLISTED

    def test_review_flag_does_not_block_rubric_rejection(self):
        score = _matching_score(match_score=0.20, needs_human_review=True)
        assert evaluate_shortlist_status(score) == ApplicationStatus.REJECTED

    def test_missing_rubric_score_uses_semantic_score(self):
        score = _matching_score(match_score=None, needs_human_review=True)
        assert (
            evaluate_shortlist_status(score, semantic_score=0.80)
            == ApplicationStatus.SHORTLISTED
        )

    def test_missing_scores_remain_scoring_pending(self):
        score = _matching_score(match_score=None, needs_human_review=True)
        assert evaluate_shortlist_status(score) == ApplicationStatus.SCORING_PENDING

    @pytest.mark.asyncio
    async def test_apply_to_unknown_job_is_not_found(self):
        candidate_repo = InMemoryCandidateRepository()
        candidate = await _seed_candidate(candidate_repo)
        service = _application_service(candidate_repository=candidate_repo)
        with pytest.raises(NotFoundError):
            await service.apply(
                job_id="never-existed", candidate_id=candidate.candidate_id
            )

    @pytest.mark.asyncio
    async def test_apply_with_unknown_candidate_is_not_found(self):
        job_repo = InMemoryJobRepository()
        job = await _seed_job(job_repo)
        service = _application_service(job_repository=job_repo)
        with pytest.raises(NotFoundError):
            await service.apply(job_id=job.job_id, candidate_id="never-existed")

    @pytest.mark.asyncio
    async def test_apply_to_an_archived_job_is_a_conflict(self):
        job_repo, candidate_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
        )
        job_service = JobService(job_repository=job_repo)
        job = await _seed_job(job_repo, job_service)
        await job_service.archive_job(job.job_id)
        candidate = await _seed_candidate(candidate_repo)
        service = _application_service(
            job_repository=job_repo, candidate_repository=candidate_repo
        )

        with pytest.raises(ConflictError):
            await service.apply(job_id=job.job_id, candidate_id=candidate.candidate_id)

    @pytest.mark.asyncio
    async def test_duplicate_application_is_a_conflict_not_a_second_row(self):
        """Chunk 2 Step 9's explicit case: at most one application per
        (job, candidate) pair."""
        job_repo, candidate_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
        )
        application_repo = InMemoryApplicationRepository()
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )

        first = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )
        with pytest.raises(ConflictError):
            await service.apply(job_id=job.job_id, candidate_id=candidate.candidate_id)

        # Still exactly one stored application for this pair.
        assert len(await application_repo.list_for_job(job.job_id)) == 1
        assert (await application_repo.get(first.application_id)) is not None

    @pytest.mark.asyncio
    async def test_get_application_not_found(self):
        with pytest.raises(NotFoundError):
            await _application_service().get_application("never-existed")


class TestApplicationServiceMatching:
    @pytest.mark.asyncio
    async def test_matching_scores_a_candidate_without_deciding(self):
        """Automated matching scores and automatically shortlists qualifying
        candidates, immediately on apply() when a rubric already exists -
        never waiting for a recruiter to separately trigger matching."""
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(
            candidate_repo, _RESUME_TEXT_STRONG, "Jane Doe"
        )
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        application = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )

        assert application.matching_score is not None
        assert application.status in (
            ApplicationStatus.SHORTLISTED,
            ApplicationStatus.NEEDS_HUMAN_REVIEW,
        )

        # A recruiter's subsequent bulk /match call finds nothing left to do.
        result = await service.run_matching_for_job(job.job_id)
        assert result.attempted == 0
        assert result.errors == []

    @pytest.mark.asyncio
    async def test_matching_run_ranks_applications_by_match_score(self):
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        strong = await _seed_candidate_record(
            candidate_repo,
            candidate_id="cand_strong",
            name="Jane Doe",
            skills=["Python", "REST APIs", "SQL", "Kubernetes"],
            total_experience_years=6,
        )
        weak = await _seed_candidate_record(
            candidate_repo,
            candidate_id="cand_weak",
            name="John Smith",
            skills=["HTML", "CSS"],
            total_experience_years=1,
        )
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        await service.apply(job_id=job.job_id, candidate_id=weak.candidate_id)
        await service.apply(job_id=job.job_id, candidate_id=strong.candidate_id)

        result = await service.run_matching_for_job(job.job_id)
        scores = [a.matching_score.match_score for a in result.applications]
        assert scores == sorted(scores, reverse=True)
        # The strong candidate (more skill overlap) must rank first.
        assert result.applications[0].candidate_id == strong.candidate_id

    @pytest.mark.asyncio
    async def test_matching_run_on_unknown_job_is_not_found(self):
        with pytest.raises(NotFoundError):
            await _application_service().run_matching_for_job("never-existed")

    @pytest.mark.asyncio
    async def test_matching_does_not_re_score_the_same_rubric_version(self):
        """A scored application now stays SUBMITTED, so idempotency is keyed
        on the rubric version rather than on the status having moved on."""
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(
            candidate_repo, _RESUME_TEXT_STRONG, "Jane Doe"
        )
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        await service.apply(job_id=job.job_id, candidate_id=candidate.candidate_id)
        first_run = await service.run_matching_for_job(job.job_id)
        first_status = first_run.applications[0].status

        second_run = await service.run_matching_for_job(job.job_id)
        assert second_run.attempted == 0  # nothing left SUBMITTED
        assert second_run.applications[0].status == first_status

    @pytest.mark.asyncio
    async def test_one_candidates_matching_failure_does_not_abort_the_batch(self):
        """Mirrors orchestration/graph.py:node_match_resumes's own
        resilience contract."""
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        good = await _seed_candidate(candidate_repo, _RESUME_TEXT_STRONG, "Jane Doe")
        bad = await _seed_candidate(candidate_repo, _RESUME_TEXT_WEAK, "John Smith")

        from schemas.evaluation import MatchingScore

        class _FlakyMatcherAgent:
            async def run(self, *, job_rubric, parsed_resume, **kwargs):
                if parsed_resume.candidate_id == bad.candidate_id:
                    return {"result": {"matching_score": None, "error": "boom"}}
                return {
                    "result": {
                        "matching_score": MatchingScore(
                            match_id="m1",
                            candidate_id=parsed_resume.candidate_id,
                            job_id=job_rubric.job_id,
                            rubric_version=job_rubric.version,
                            match_score=0.9,
                            coverage=1.0,
                            band="strong",
                            explanation="ok",
                            confidence=0.9,
                        )
                    }
                }

        matching_service = MatchingService(
            resume_matcher_factory=lambda: _FlakyMatcherAgent()
        )
        application_service = ApplicationService(
            application_repository=application_repo,
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            matching_service=matching_service,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
            semantic_screening_service=_StubSemanticScreening(),
        )
        # Scoring now happens immediately inside apply() (a rubric already
        # exists), not deferred to a separate recruiter-triggered /match call.
        good_application = await application_service.apply(
            job_id=job.job_id, candidate_id=good.candidate_id
        )
        bad_application = await application_service.apply(
            job_id=job.job_id, candidate_id=bad.candidate_id
        )

        # Scoring succeeded, so qualifying candidate is auto-shortlisted.
        assert good_application.status == ApplicationStatus.SHORTLISTED
        assert good_application.matching_score is not None
        # The failed candidate is parked, never rejected: a system failure
        # must not look like a candidate failure.
        assert bad_application.status == ApplicationStatus.SCORING_PENDING
        assert bad_application.matching_score is None

        # A later bulk /match run still finds and retries only the one that
        # never got a real score - never re-scoring the already-decided one.
        result = await application_service.run_matching_for_job(job.job_id)
        assert result.errors == [bad.candidate_id]
        assert result.matched_count == 0
        bad_application = await application_repo.get_for_job_and_candidate(
            job.job_id, bad.candidate_id
        )
        assert bad_application.status == ApplicationStatus.SCORING_PENDING

    @pytest.mark.asyncio
    async def test_get_shortlist_returns_only_shortlisted_ranked_by_score(self):
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        strong = await _seed_candidate_record(
            candidate_repo,
            candidate_id="cand_strong2",
            name="Jane Doe",
            skills=["Python", "REST APIs", "SQL", "Kubernetes"],
            total_experience_years=6,
        )
        weak = await _seed_candidate_record(
            candidate_repo,
            candidate_id="cand_weak2",
            name="John Smith",
            skills=["HTML", "CSS"],
            total_experience_years=1,
        )
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        await service.apply(job_id=job.job_id, candidate_id=strong.candidate_id)
        await service.apply(job_id=job.job_id, candidate_id=weak.candidate_id)
        await service.run_matching_for_job(job.job_id)

        shortlist = await service.get_shortlist(job.job_id)
        assert all(a.status == ApplicationStatus.SHORTLISTED for a in shortlist)
        # Confirms the shortlist is a genuine filter (not "everything"): the
        # weak candidate's real skill/experience mismatch against the JD
        # (agents/resume_matcher/agent.py's deterministic scoring) keeps
        # them out of it, whatever the exact score turns out to be.
        assert len(shortlist) < 2

    @pytest.mark.asyncio
    async def test_manual_shortlist_computes_matching_score_when_missing(self):
        """A recruiter's manual shortlist override on an application that
        applied before this job had an approved rubric (so apply() itself
        never had one to score against) must still leave the application
        with a `matching_score`, since evaluation later strictly requires
        one and never fabricates it."""
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)
        service_without_rubric = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
        )
        application = await service_without_rubric.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )
        assert application.matching_score is None

        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        shortlisted = await service.shortlist(application.application_id)
        assert shortlisted.status == ApplicationStatus.SHORTLISTED
        assert shortlisted.matching_score is not None

    @pytest.mark.asyncio
    async def test_manual_shortlist_without_approved_rubric_still_shortlists(self):
        """No approved rubric means no score can honestly be computed - the
        override must still succeed (never blocked by a missing score), just
        without a matching_score."""
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
        )
        application = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )

        shortlisted = await service.shortlist(application.application_id)
        assert shortlisted.status == ApplicationStatus.SHORTLISTED
        assert shortlisted.matching_score is None

    @pytest.mark.asyncio
    async def test_manual_shortlist_preserves_existing_matching_score(self):
        """An application already matched (e.g. rubric run already scored
        it) must not be re-scored by the manual override."""
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        await service.apply(job_id=job.job_id, candidate_id=candidate.candidate_id)
        await service.run_matching_for_job(job.job_id)
        application = await application_repo.get_for_job_and_candidate(
            job.job_id, candidate.candidate_id
        )
        original_score = application.matching_score
        assert original_score is not None

        shortlisted = await service.shortlist(application.application_id)
        assert shortlisted.matching_score == original_score


class TestApplicationServiceInterviewLink:
    @pytest.mark.asyncio
    async def test_link_interview_session_requires_shortlisted_status(self):
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)
        # No approved rubric: apply() has nothing to auto-score against, so
        # the application stays SUBMITTED - exactly the pre-shortlist state
        # this test needs to exercise the gate.
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
        )
        application = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )

        with pytest.raises(ConflictError):
            await service.link_interview_session(
                application.application_id, "session_xyz"
            )

    @pytest.mark.asyncio
    async def test_link_interview_session_succeeds_once_shortlisted(self):
        job_repo, candidate_repo, application_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
            InMemoryApplicationRepository(),
        )
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(
            candidate_repo, _RESUME_TEXT_STRONG, "Jane Doe"
        )
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        application = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )
        # Force-shortlist directly (avoids depending on the mock matcher's
        # exact recommendation for this fixture).
        shortlisted = application.model_copy(
            update={"status": ApplicationStatus.SHORTLISTED}
        )
        await application_repo.save(shortlisted)

        linked = await service.link_interview_session(
            application.application_id, "session_abc"
        )
        assert linked.status == ApplicationStatus.INTERVIEW_LINKED
        assert linked.session_id == "session_abc"


# ---------------------------------------------------------------------------
# In-memory repository contracts
# ---------------------------------------------------------------------------


class TestInMemoryRepositories:
    @pytest.mark.asyncio
    async def test_job_repository_save_is_idempotent_and_preserves_created_at(self):
        repo = InMemoryJobRepository()
        service = JobService(job_repository=repo)
        record = await service.create_job(description=_JD_TEXT, job_id="job_x")
        updated = await service.update_job("job_x", {"department": "Eng"})
        assert updated.created_at == record.created_at

    @pytest.mark.asyncio
    async def test_candidate_repository_absence_returns_none(self):
        assert await InMemoryCandidateRepository().get("never-existed") is None

    @pytest.mark.asyncio
    async def test_application_repository_scoped_listings(self):
        repo = InMemoryApplicationRepository()
        job_repo, candidate_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
        )
        job1 = await _seed_job(job_repo)
        c1 = await _seed_candidate(candidate_repo, _RESUME_TEXT_STRONG, "Jane")
        c2 = await _seed_candidate(candidate_repo, _RESUME_TEXT_WEAK, "John")
        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=repo,
        )
        await service.apply(job_id=job1.job_id, candidate_id=c1.candidate_id)
        await service.apply(job_id=job1.job_id, candidate_id=c2.candidate_id)

        assert len(await repo.list_for_job(job1.job_id)) == 2
        assert len(await repo.list_for_candidate(c1.candidate_id)) == 1
        assert await repo.list_for_candidate("never-existed") == []


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class TestJobsApi:
    def test_create_get_list_update_archive_job(self, client):
        created = client.post("/jobs", json={"description": _JD_TEXT})
        assert created.status_code == 201
        body = created.json()
        job_id = body["job_id"]
        assert body["is_active"] is True
        assert body["job"]["competencies"]

        fetched = client.get(f"/jobs/{job_id}")
        assert fetched.status_code == 200
        assert fetched.json()["job_id"] == job_id

        listed = client.get("/jobs").json()
        assert any(j["job_id"] == job_id for j in listed["jobs"])

        patched = client.patch(f"/jobs/{job_id}", json={"department": "Platform"})
        assert patched.status_code == 200
        assert patched.json()["job"]["department"] == "Platform"

        archived = client.post(f"/jobs/{job_id}/archive")
        assert archived.status_code == 200
        assert archived.json()["is_active"] is False

        # Archived jobs are excluded from the default listing.
        listed_after = client.get("/jobs").json()
        assert not any(j["job_id"] == job_id for j in listed_after["jobs"])
        listed_with_archived = client.get("/jobs?include_archived=true").json()
        assert any(j["job_id"] == job_id for j in listed_with_archived["jobs"])

    def test_get_unknown_job_is_404(self, client):
        response = client.get("/jobs/never-existed")
        assert response.status_code == 404
        assert response.json()["error"] == "not_found"

    @pytest.mark.parametrize(
        "patch,field",
        [
            ({"openings": None}, "body.openings"),
            (
                {
                    "competencies": [
                        {"name": "private-test-text", "weight": 0.9},
                        {"name": "SQL", "weight": 0.9},
                    ]
                },
                "body.competencies",
            ),
        ],
    )
    def test_invalid_job_patch_returns_422_without_saving(self, client, patch, field):
        created = client.post("/jobs", json={"description": _JD_TEXT})
        assert created.status_code == 201
        job_id = created.json()["job_id"]
        original_job = created.json()["job"]

        response = client.patch(f"/jobs/{job_id}", json=patch)

        assert response.status_code == 422
        assert response.json()["error"] == "validation_error"
        assert any(error["field"] == field for error in response.json()["errors"])
        assert "private-test-text" not in response.text
        assert client.get(f"/jobs/{job_id}").json()["job"] == original_job

    def test_stored_job_validation_failure_remains_a_server_error(self, app):
        class _CorruptJobRepository(InMemoryJobRepository):
            async def get(self, job_id):
                JobDescription.model_validate({"openings": None})

        app.dependency_overrides[get_job_service] = lambda: JobService(
            job_repository=_CorruptJobRepository()
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.patch(
                "/jobs/job_corrupt", json={"department": "Platform"}
            )

        assert response.status_code == 500
        assert response.json()["error"] == "internal_error"

    def test_practice_job_is_excluded_from_the_default_listing(self, client):
        practice = client.post(
            "/jobs", json={"description": _JD_TEXT, "is_practice": True}
        )
        assert practice.status_code == 201
        assert practice.json()["is_practice"] is True

        listed = client.get("/jobs").json()
        assert not any(j["job_id"] == practice.json()["job_id"] for j in listed["jobs"])

    def test_practice_mine_lists_only_the_callers_own_practice_jobs(self, client):
        practice = client.post(
            "/jobs", json={"description": _JD_TEXT, "is_practice": True}
        )
        assert practice.status_code == 201

        mine = client.get("/jobs/practice/mine")
        assert mine.status_code == 200
        assert any(
            j["job_id"] == practice.json()["job_id"] for j in mine.json()["jobs"]
        )

    def test_create_job_with_an_existing_id_is_409_and_does_not_replace_it(
        self, client
    ):
        first = client.post(
            "/jobs",
            json={
                "description": _JD_TEXT,
                "job_id": "job_http_duplicate",
                "title": "Original",
            },
        )
        assert first.status_code == 201

        second = client.post(
            "/jobs",
            json={
                "description": _JD_TEXT,
                "job_id": "job_http_duplicate",
                "title": "Replacement",
            },
        )
        assert second.status_code == 409
        assert second.json()["error"] == "conflict"

        fetched = client.get("/jobs/job_http_duplicate").json()
        assert fetched["job"]["title"] == "Original"

    def test_openapi_documents_duplicate_id_conflicts(self, client):
        paths = client.get("/openapi.json").json()["paths"]

        assert "409" in paths["/jobs"]["post"]["responses"]
        assert "409" in paths["/candidates"]["post"]["responses"]

    def test_create_job_requires_nonempty_description(self, client):
        response = client.post("/jobs", json={"description": ""})
        assert response.status_code == 422

    def test_create_job_rejects_whitespace_only_title(self, client):
        response = client.post("/jobs", json={"description": _JD_TEXT, "title": "   "})
        assert response.status_code == 422

    def test_create_job_trims_surrounding_whitespace_from_title(self, client):
        response = client.post(
            "/jobs", json={"description": _JD_TEXT, "title": "  Backend Engineer  "}
        )
        assert response.status_code == 201
        assert response.json()["job"]["title"] == "Backend Engineer"

    def test_patch_job_rejects_whitespace_only_title(self, client):
        created = client.post(
            "/jobs", json={"description": _JD_TEXT, "title": "Backend Engineer"}
        )
        assert created.status_code == 201
        job_id = created.json()["job_id"]

        patched = client.patch(f"/jobs/{job_id}", json={"title": "   "})

        assert patched.status_code == 422
        assert (
            client.get(f"/jobs/{job_id}").json()["job"]["title"] == "Backend Engineer"
        )

    def test_patch_job_rejects_an_oversized_title(self, client):
        created = client.post(
            "/jobs", json={"description": _JD_TEXT, "title": "Backend Engineer"}
        )
        assert created.status_code == 201
        job_id = created.json()["job_id"]

        patched = client.patch(f"/jobs/{job_id}", json={"title": "x" * 301})

        assert patched.status_code == 422
        assert (
            client.get(f"/jobs/{job_id}").json()["job"]["title"] == "Backend Engineer"
        )


class TestCandidatesApi:
    def test_create_get_list_update_candidate(self, client):
        created = client.post(
            "/candidates",
            json={"resume_text": _RESUME_TEXT_STRONG, "candidate_name": "Jane Doe"},
        )
        assert created.status_code == 201
        body = created.json()
        candidate_id = body["candidate_id"]
        assert body["resume"]["candidate_name"] == "Jane Doe"

        fetched = client.get(f"/candidates/{candidate_id}")
        assert fetched.status_code == 200

        listed = client.get("/candidates").json()
        assert any(c["candidate_id"] == candidate_id for c in listed["candidates"])

        patched = client.patch(f"/candidates/{candidate_id}", json={"skills": ["Rust"]})
        assert patched.status_code == 200
        assert patched.json()["resume"]["skills"] == ["Rust"]

    def test_create_candidate_with_an_existing_id_is_409_and_does_not_replace_it(
        self, client
    ):
        first = client.post(
            "/candidates",
            json={
                "resume_text": _RESUME_TEXT_STRONG,
                "candidate_name": "Jane Doe",
                "candidate_id": "cand_http_duplicate",
            },
        )
        assert first.status_code == 201

        second = client.post(
            "/candidates",
            json={
                "resume_text": _RESUME_TEXT_WEAK,
                "candidate_name": "John Smith",
                "candidate_id": "cand_http_duplicate",
            },
        )
        assert second.status_code == 409
        assert second.json()["error"] == "conflict"

        fetched = client.get("/candidates/cand_http_duplicate").json()
        assert fetched["resume"]["candidate_name"] == "Jane Doe"

    def test_get_unknown_candidate_is_404(self, client):
        response = client.get("/candidates/never-existed")
        assert response.status_code == 404


class TestApplicationsApi:
    def _create_job(self, client):
        return client.post("/jobs", json={"description": _JD_TEXT}).json()["job_id"]

    def _create_candidate(
        self, client, resume_text=_RESUME_TEXT_STRONG, name="Jane Doe"
    ):
        return client.post(
            "/candidates", json={"resume_text": resume_text, "candidate_name": name}
        ).json()["candidate_id"]

    def test_apply_get_list(self, client):
        job_id = self._create_job(client)
        candidate_id = self._create_candidate(client)

        created = client.post(
            "/applications", json={"job_id": job_id, "candidate_id": candidate_id}
        )
        assert created.status_code == 201
        application_id = created.json()["application"]["application_id"]
        # Job creation already auto-drafts and approves a rubric
        # (services/job_service.py), so apply() auto-scores and decides
        # immediately - never left at "submitted" waiting on a recruiter.
        assert created.json()["application"]["status"] in ("shortlisted", "rejected")

        fetched = client.get(f"/applications/{application_id}")
        assert fetched.status_code == 200

        by_job = client.get(f"/applications?job_id={job_id}").json()
        assert by_job["total"] == 1
        by_candidate = client.get(f"/applications?candidate_id={candidate_id}").json()
        assert by_candidate["total"] == 1

    def test_list_requires_exactly_one_filter(self, client):
        assert client.get("/applications").status_code == 400
        job_id = self._create_job(client)
        candidate_id = self._create_candidate(client)
        assert (
            client.get(
                f"/applications?job_id={job_id}&candidate_id={candidate_id}"
            ).status_code
            == 400
        )

    def test_duplicate_application_is_409(self, client):
        job_id = self._create_job(client)
        candidate_id = self._create_candidate(client)
        client.post(
            "/applications", json={"job_id": job_id, "candidate_id": candidate_id}
        )
        second = client.post(
            "/applications", json={"job_id": job_id, "candidate_id": candidate_id}
        )
        assert second.status_code == 409
        assert second.json()["error"] == "conflict"

    def test_apply_to_unknown_job_is_404(self, client):
        candidate_id = self._create_candidate(client)
        response = client.post(
            "/applications",
            json={"job_id": "never-existed", "candidate_id": candidate_id},
        )
        assert response.status_code == 404

    def test_match_and_shortlist_endpoints(self, client):
        job_id = self._create_job(client)
        strong_id = self._create_candidate(client, _RESUME_TEXT_STRONG, "Jane Doe")
        # Job creation already auto-approved a rubric, so apply() has
        # already scored this application by the time /match is called -
        # /match's job here is just to confirm it is idempotent, a genuine
        # no-op re-run rather than double-scoring.
        client.post("/applications", json={"job_id": job_id, "candidate_id": strong_id})

        draft = client.post(f"/jobs/{job_id}/rubric/draft").json()
        client.post(f"/jobs/{job_id}/rubric/{draft['rubric_id']}/approve")

        match_response = client.post(f"/jobs/{job_id}/match")
        assert match_response.status_code == 200
        body = match_response.json()
        assert body["matched"] == 0
        assert body["job_id"] == job_id

        shortlist = client.get(f"/jobs/{job_id}/shortlist").json()
        assert isinstance(shortlist["applications"], list)
        assert len(shortlist["applications"]) == 1


# ---------------------------------------------------------------------------
# Application -> Interview bridge (additive to /sessions)
# ---------------------------------------------------------------------------


class TestApplicationInterviewBridge:
    def _job_description_payload(self, job_id="job_bridge"):
        return {
            "job_id": job_id,
            "title": "Backend Engineer",
            "description": "Test role",
            "competencies": [{"name": "Python", "weight": 1.0}],
        }

    def _resume_payload(self, candidate_id="cand_bridge"):
        return {
            "candidate_id": candidate_id,
            "candidate_name": "Test Candidate",
            "skills": ["Python"],
        }

    def test_sessions_endpoint_is_unchanged_when_application_id_is_omitted(
        self, client
    ):
        """The whole point of the additive design: not supplying
        application_id must behave EXACTLY as the pre-Chunk-2 endpoint."""
        payload = {
            "candidate_id": "cand_bridge_1",
            "job_id": "job_bridge_1",
            "job_description": self._job_description_payload("job_bridge_1"),
            "parsed_resume": self._resume_payload("cand_bridge_1"),
        }
        response = client.post("/sessions", json=payload)
        assert response.status_code == 201
        body = response.json()
        assert body["application_id"] is None
        assert "session_id" in body

    def test_application_id_mismatch_with_job_or_candidate_is_400(self, client, app):
        from repositories.interfaces import Application
        from schemas.application import ApplicationStatus as Status

        application_repo = app.state.container.application_repository
        import asyncio

        async def _seed():
            return await application_repo.save(
                Application(
                    application_id="app_bridge_1",
                    job_id="job_bridge_other",
                    candidate_id="cand_bridge_other",
                    status=Status.SHORTLISTED,
                )
            )

        asyncio.run(_seed())

        payload = {
            "candidate_id": "cand_bridge_2",
            "job_id": "job_bridge_2",
            "job_description": self._job_description_payload("job_bridge_2"),
            "parsed_resume": self._resume_payload("cand_bridge_2"),
            "application_id": "app_bridge_1",
        }
        response = client.post("/sessions", json=payload)
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_request"

    def test_application_must_be_shortlisted_before_linking(self, client, app):
        import asyncio

        from repositories.interfaces import Application, CandidateRecord
        from schemas.application import ApplicationStatus as Status
        from schemas.resume import ParsedResume

        application_repo = app.state.container.application_repository
        candidate_repo = app.state.container.candidate_repository

        async def _seed():
            # create_session's ownership check needs a CandidateRecord to
            # exist (AUTH_ENABLED=false always resolves the request
            # principal to "user_anonymous") - without one it 404s before
            # ever reaching the shortlist-status check this test targets.
            await candidate_repo.save(
                CandidateRecord(
                    candidate_id="cand_bridge_3",
                    user_id="user_anonymous",
                    resume=ParsedResume(
                        candidate_id="cand_bridge_3",
                        candidate_name="Test Candidate",
                        skills=["Python"],
                    ),
                )
            )
            return await application_repo.save(
                Application(
                    application_id="app_bridge_3",
                    job_id="job_bridge_3",
                    candidate_id="cand_bridge_3",
                    status=Status.SUBMITTED,
                )
            )

        asyncio.run(_seed())

        payload = {
            "candidate_id": "cand_bridge_3",
            "job_id": "job_bridge_3",
            "job_description": self._job_description_payload("job_bridge_3"),
            "parsed_resume": self._resume_payload("cand_bridge_3"),
            "application_id": "app_bridge_3",
        }
        response = client.post("/sessions", json=payload)
        assert response.status_code == 409
        assert response.json()["error"] == "conflict"

    def test_shortlisted_application_is_linked_on_session_creation(self, client, app):
        import asyncio

        from repositories.interfaces import Application, CandidateRecord
        from schemas.application import ApplicationStatus as Status
        from schemas.resume import ParsedResume

        application_repo = app.state.container.application_repository
        candidate_repo = app.state.container.candidate_repository

        async def _seed():
            await candidate_repo.save(
                CandidateRecord(
                    candidate_id="cand_bridge_4",
                    user_id="user_anonymous",
                    resume=ParsedResume(
                        candidate_id="cand_bridge_4",
                        candidate_name="Test Candidate",
                        skills=["Python"],
                    ),
                )
            )
            return await application_repo.save(
                Application(
                    application_id="app_bridge_4",
                    job_id="job_bridge_4",
                    candidate_id="cand_bridge_4",
                    status=Status.SHORTLISTED,
                )
            )

        asyncio.run(_seed())

        payload = {
            "candidate_id": "cand_bridge_4",
            "job_id": "job_bridge_4",
            "job_description": self._job_description_payload("job_bridge_4"),
            "parsed_resume": self._resume_payload("cand_bridge_4"),
            "application_id": "app_bridge_4",
        }
        response = client.post("/sessions", json=payload)
        assert response.status_code == 201
        body = response.json()
        assert body["application_id"] == "app_bridge_4"

        application = asyncio.run(application_repo.get("app_bridge_4"))
        assert application.status == Status.INTERVIEW_LINKED
        assert application.session_id == body["session_id"]

    def test_retried_session_creation_does_not_orphan_the_linked_session(
        self, client, app
    ):
        """A client retry of POST /sessions (e.g. after its own timeout
        while the first, still-in-flight call was slow) must not spin up a
        second session and silently re-point application.session_id at it -
        repositories/interfaces.py:SessionRecord documents session_id as set
        once and never changing. The retry should be treated as asking for
        the same session back, unchanged."""
        import asyncio

        from repositories.interfaces import Application, CandidateRecord
        from schemas.application import ApplicationStatus as Status
        from schemas.resume import ParsedResume

        application_repo = app.state.container.application_repository
        candidate_repo = app.state.container.candidate_repository

        async def _seed():
            await candidate_repo.save(
                CandidateRecord(
                    candidate_id="cand_bridge_5",
                    user_id="user_anonymous",
                    resume=ParsedResume(
                        candidate_id="cand_bridge_5",
                        candidate_name="Test Candidate",
                        skills=["Python"],
                    ),
                )
            )
            return await application_repo.save(
                Application(
                    application_id="app_bridge_5",
                    job_id="job_bridge_5",
                    candidate_id="cand_bridge_5",
                    status=Status.SHORTLISTED,
                )
            )

        asyncio.run(_seed())

        payload = {
            "candidate_id": "cand_bridge_5",
            "job_id": "job_bridge_5",
            "job_description": self._job_description_payload("job_bridge_5"),
            "parsed_resume": self._resume_payload("cand_bridge_5"),
            "application_id": "app_bridge_5",
        }
        first = client.post("/sessions", json=payload)
        assert first.status_code == 201
        first_session_id = first.json()["session_id"]

        # The "retry": same application, still SHORTLISTED-then-INTERVIEW_LINKED,
        # POSTing /sessions again exactly as a client would after a client-side
        # timeout.
        second = client.post("/sessions", json=payload)
        assert second.status_code == 201
        assert second.json()["session_id"] == first_session_id

        application = asyncio.run(application_repo.get("app_bridge_5"))
        assert application.session_id == first_session_id


class TestSemanticScoreWithoutRubric:
    """A job with no approved rubric must still produce a ranking signal.

    Before semantic screening existed, an application to such a job was
    parked as SCORING_PENDING with nothing on it at all, and the resume
    leaderboard had literally nothing to order by.
    """

    @pytest.mark.asyncio
    async def test_no_rubric_still_stores_a_semantic_score(self):
        job_repo, candidate_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
        )
        application_repo = InMemoryApplicationRepository()
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)

        service = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=None,  # no approved rubric for this job
            semantic_screening_service=_StubSemanticScreening(0.71),
        )
        application = await service.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )

        await service.run_matching_for_job(job.job_id)

        stored = await application_repo.get(application.application_id)
        # Parked for rubric scoring, but no longer empty-handed.
        assert stored.status == ApplicationStatus.SCORING_PENDING
        assert stored.semantic_score == 0.71
        # The semantic score is emphatically not a decision.
        assert stored.matching_score is None

    @pytest.mark.asyncio
    async def test_scoring_pending_applications_are_scored_once_a_rubric_is_approved(
        self,
    ):
        """The no-rubric branch promises these get picked up later.

        `pending` used to filter on SUBMITTED alone, so an application parked
        as SCORING_PENDING was stranded there permanently and approving a
        rubric never rescued it.
        """
        job_repo, candidate_repo = (
            InMemoryJobRepository(),
            InMemoryCandidateRepository(),
        )
        application_repo = InMemoryApplicationRepository()
        job = await _seed_job(job_repo)
        candidate = await _seed_candidate(candidate_repo)

        without_rubric = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=None,
        )
        application = await without_rubric.apply(
            job_id=job.job_id, candidate_id=candidate.candidate_id
        )
        await without_rubric.run_matching_for_job(job.job_id)
        assert (await application_repo.get(application.application_id)).status == (
            ApplicationStatus.SCORING_PENDING
        )

        # A recruiter now approves a rubric; the parked application is picked up.
        with_rubric = _application_service(
            job_repository=job_repo,
            candidate_repository=candidate_repo,
            application_repository=application_repo,
            rubric_repository=await _seeded_rubric_repo(job.job_id),
        )
        result = await with_rubric.run_matching_for_job(job.job_id)

        assert result.attempted == 1
        stored = await application_repo.get(application.application_id)
        assert stored.status != ApplicationStatus.SCORING_PENDING
        assert stored.matching_score is not None
