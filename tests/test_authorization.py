"""Route-level ownership: authentication says *who*, not *which records*.

These tests pin the boundary added by `api/authorization.py`: with
`AUTH_ENABLED=true`, a caller may only read or mutate the jobs, applications
and evaluations they own. A second tenant gets 404 (not 403) so an id cannot
be used to probe for another tenant's data.
"""
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from core.config import AppSettings, get_settings
from core.container import build_default_container
from core.security import JWTAuthProvider
from repositories.interfaces import CandidateRecord, EvaluationJob, SessionRecord
from schemas.resume import ParsedResume
from services.auth_service import AuthService
from utils.interview_session import SessionStatus

_JD_TEXT = """
Senior Python Backend Developer

Requirements:
- 5+ years of Python development
- Strong async/await experience
- Experience with REST APIs and SQL
"""


def _settings() -> AppSettings:
    return AppSettings(
        auth_enabled=True,
        # Not a production secret - long enough for the auth layer, and
        # distinct from the public placeholders startup validation rejects.
        jwt_secret_key="ownership-tests-only-secret-key-0123456789abcdef",
    )


@pytest.fixture
def client():
    settings = _settings()
    app = create_app(settings)

    # `create_app`'s lifespan only installs a JWT provider when a database is
    # configured (core/container.py), and startup validation rightly refuses
    # `AUTH_ENABLED=true` without one. These tests need auth over the
    # in-memory repositories, so install the provider by hand and skip the
    # lifespan: no context manager means it never runs.
    container = build_default_container(settings)
    container.auth_provider = JWTAuthProvider(
        AuthService(user_repository=container.user_repository, settings=settings)
    )
    app.state.container = container
    app.dependency_overrides[get_settings] = lambda: settings

    test_client = TestClient(app)
    try:
        yield test_client
    finally:
        test_client.close()


def _signup(client: TestClient, email: str, user_type: str) -> dict:
    response = client.post(
        "/auth/signup",
        json={"email": email, "password": "password123", "user_type": user_type},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _create_job(client: TestClient, token: str) -> str:
    response = client.post(
        "/jobs", json={"description": _JD_TEXT}, headers=_headers(token)
    )
    assert response.status_code == 201, response.text
    return response.json()["job_id"]


def test_a_recruiter_cannot_mutate_or_read_another_recruiters_job_data(client):
    """The public posting stays readable; its applicants and results do not."""
    owner = _signup(client, "owner@example.com", "recruiter")
    stranger = _signup(client, "stranger@example.com", "recruiter")
    owner_headers = _headers(owner["access_token"])
    stranger_headers = _headers(stranger["access_token"])

    job_id = _create_job(client, owner["access_token"])

    # A job posting is a public document, so the stranger can still read it -
    # that is what makes the 404s below meaningful rather than a bad token.
    assert client.get(f"/jobs/{job_id}", headers=stranger_headers).status_code == 200

    assert client.patch(
        f"/jobs/{job_id}", json={"department": "Hijacked"}, headers=stranger_headers
    ).status_code == 404
    assert client.post(
        f"/jobs/{job_id}/archive", headers=stranger_headers
    ).status_code == 404
    assert client.get(
        f"/jobs/{job_id}/applications", headers=stranger_headers
    ).status_code == 404
    assert client.get(
        f"/jobs/{job_id}/shortlist", headers=stranger_headers
    ).status_code == 404
    assert client.get(
        f"/jobs/{job_id}/leaderboard", headers=stranger_headers
    ).status_code == 404
    # Ownership is checked before the agent runs, so this cannot start work.
    assert client.post(
        f"/jobs/{job_id}/match", headers=stranger_headers
    ).status_code == 404

    # The owner is unaffected by the checks above.
    patched = client.patch(
        f"/jobs/{job_id}", json={"department": "Platform"}, headers=owner_headers
    )
    assert patched.status_code == 200
    assert patched.json()["job"]["department"] == "Platform"


def test_a_stranger_cannot_mutate_an_archived_job_back_into_use(client):
    owner = _signup(client, "archive-owner@example.com", "recruiter")
    stranger = _signup(client, "archive-stranger@example.com", "recruiter")
    job_id = _create_job(client, owner["access_token"])

    archived = client.post(
        f"/jobs/{job_id}/archive", headers=_headers(owner["access_token"])
    )
    assert archived.status_code == 200

    response = client.post(
        f"/jobs/{job_id}/match", headers=_headers(stranger["access_token"])
    )
    assert response.status_code == 404


def test_an_evaluation_is_visible_only_to_its_recruiter_and_its_candidate(client):
    """The evaluation id is not a bearer capability for the sealed report."""
    recruiter_owner = _signup(client, "eval-owner@example.com", "recruiter")
    recruiter_stranger = _signup(client, "eval-stranger@example.com", "recruiter")
    candidate = _signup(client, "eval-candidate@example.com", "candidate")

    job_id = _create_job(client, recruiter_owner["access_token"])
    owner_headers = _headers(recruiter_owner["access_token"])
    stranger_headers = _headers(recruiter_stranger["access_token"])
    candidate_headers = _headers(candidate["access_token"])

    container = client.app.state.container

    # Seed the evaluation pipeline's stored facts directly: the point under
    # test is the access check, not the agents that normally produce them.
    container.session_repository._records["sess_eval_1"] = SessionRecord(
        session_id="sess_eval_1",
        candidate_id="cand_eval_1",
        job_id=job_id,
        status=SessionStatus.SEALED,
        interview_id="int_eval_1",
    )
    container.candidate_repository._candidates["cand_eval_1"] = CandidateRecord(
        candidate_id="cand_eval_1",
        user_id=candidate["user"]["user_id"],
        resume=ParsedResume(
            candidate_id="cand_eval_1",
            candidate_name="Eval Candidate",
            email="eval-candidate@example.com",
        ),
    )
    container.evaluation_repository._jobs["eval_1"] = EvaluationJob(
        evaluation_id="eval_1",
        session_id="sess_eval_1",
        interview_id="int_eval_1",
        candidate_id="cand_eval_1",
        job_id=job_id,
    )

    assert client.get("/evaluations/eval_1", headers=owner_headers).status_code == 200
    assert client.get("/evaluations/eval_1", headers=candidate_headers).status_code == 200

    assert client.get("/evaluations/eval_1", headers=stranger_headers).status_code == 404
    # Retry is management, not read: even the candidate it is about may not
    # restart evaluation work.
    assert client.post(
        "/evaluations/eval_1/retry", headers=stranger_headers
    ).status_code == 404
    assert client.post(
        "/evaluations/eval_1/retry", headers=candidate_headers
    ).status_code == 404


def test_unknown_and_not_yours_look_identical(client):
    """404 either way, so the response cannot confirm another tenant's ids."""
    stranger = _signup(client, "probe@example.com", "recruiter")
    stranger_headers = _headers(stranger["access_token"])

    unknown_job = client.get(
        "/jobs/job_does_not_exist/applications", headers=stranger_headers
    )
    assert unknown_job.status_code == 404

    unknown_evaluation = client.get(
        "/evaluations/eval_does_not_exist", headers=stranger_headers
    )
    assert unknown_evaluation.status_code == 404
    assert unknown_job.json()["error"] == unknown_evaluation.json()["error"] == "not_found"


def test_rubric_routes_are_scoped_to_the_job_owner(client):
    """The rubric lifecycle and screening leaderboard are another front door
    to the job's candidate data, so they use the same owner check."""
    owner = _signup(client, "rubric-owner@example.com", "recruiter")
    stranger = _signup(client, "rubric-stranger@example.com", "recruiter")
    owner_headers = _headers(owner["access_token"])
    stranger_headers = _headers(stranger["access_token"])

    job_id = _create_job(client, owner["access_token"])

    assert client.get(
        f"/jobs/{job_id}/rubric/versions", headers=stranger_headers
    ).status_code == 404
    assert client.get(
        f"/jobs/{job_id}/match-leaderboard", headers=stranger_headers
    ).status_code == 404
    assert client.post(
        f"/jobs/{job_id}/rubric/draft", headers=stranger_headers
    ).status_code == 404

    # Owner access still works.
    assert client.get(
        f"/jobs/{job_id}/rubric/versions", headers=owner_headers
    ).status_code == 200
    assert client.get(
        f"/jobs/{job_id}/match-leaderboard", headers=owner_headers
    ).status_code == 200
    drafted = client.post(f"/jobs/{job_id}/rubric/draft", headers=owner_headers)
    assert drafted.status_code == 201, drafted.text
    rubric_id = drafted.json()["rubric_id"]

    assert client.post(
        f"/jobs/{job_id}/rubric/{rubric_id}/approve", headers=stranger_headers
    ).status_code == 404


def test_application_endpoints_resolve_ownership_through_the_job(client):
    """An application id is not a second way around the job ownership check."""
    owner = _signup(client, "app-owner@example.com", "recruiter")
    stranger = _signup(client, "app-stranger@example.com", "recruiter")
    candidate = _signup(client, "app-candidate@example.com", "candidate")
    owner_headers = _headers(owner["access_token"])
    stranger_headers = _headers(stranger["access_token"])
    candidate_headers = _headers(candidate["access_token"])

    job_id = _create_job(client, owner["access_token"])
    container = client.app.state.container
    container.candidate_repository._candidates["cand_app_1"] = CandidateRecord(
        candidate_id="cand_app_1",
        user_id=candidate["user"]["user_id"],
        resume=ParsedResume(
            candidate_id="cand_app_1",
            candidate_name="App Candidate",
            email="app-candidate@example.com",
        ),
    )

    created = client.post(
        "/applications",
        json={"job_id": job_id, "candidate_id": "cand_app_1"},
        headers=candidate_headers,
    )
    assert created.status_code == 201, created.text
    application_id = created.json()["application"]["application_id"]

    # The owner and the applicant can read it; the other tenant cannot, on
    # any of the application-scoped paths.
    assert client.get(
        f"/applications/{application_id}", headers=owner_headers
    ).status_code == 200
    assert client.get(
        f"/applications/{application_id}", headers=candidate_headers
    ).status_code == 200

    for method, path in [
        ("get", f"/applications/{application_id}"),
        ("post", f"/applications/{application_id}/shortlist"),
        ("post", f"/applications/{application_id}/reject"),
        ("get", f"/applications/{application_id}/interview"),
        ("get", f"/applications/{application_id}/evaluation"),
        ("get", f"/applications/{application_id}/transcript"),
    ]:
        response = getattr(client, method)(path, headers=stranger_headers)
        assert response.status_code == 404, f"{method.upper()} {path}: {response.text}"

    # The job-scoped listing path is covered by the same ownership rule.
    assert client.get(
        f"/applications?job_id={job_id}", headers=stranger_headers
    ).status_code == 404
    assert client.get(
        f"/applications?job_id={job_id}", headers=owner_headers
    ).status_code == 200

