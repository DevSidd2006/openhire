"""Route-level ownership checks.

`core.security` answers "who is calling"; this module answers "may this caller
touch *this record*". The two are deliberately separate: identity is a
property of the request, while ownership is a property of the stored row and
therefore needs a repository lookup that `core.security` must not depend on.

Every check here is inert while `AUTH_ENABLED=false`, matching the rest of the
auth boundary (see core/security.py) so the zero-configuration local app
keeps working exactly as before. Once auth is on, a caller who is not the
record's owner is answered with **404, not 403**: telling a stranger that a
job/application/evaluation exists but belongs to someone else leaks the
existence and shape of another tenant's data (core/errors.py's NotFoundError
maps to the project's standard not_found body).

Ownership is resolved through the stored row rather than trusted from the
URL, so every alternate path to the same data (job -> applications,
application -> interview/evaluation/transcript, job -> rubric) reaches the
same decision.
"""
from __future__ import annotations

from typing import Optional

from fastapi import Depends, Query

from core.config import AppSettings, get_settings
from core.container import ServiceContainer
from core.dependencies import get_container
from core.errors import NotFoundError, UnauthorizedError
from core.security import Principal, PrincipalType, require_authenticated


def _is_privileged(principal: Principal) -> bool:
    """Admins and the service itself may act across tenants; recruiters and
    candidates may not."""
    return principal.principal_type in (PrincipalType.ADMIN, PrincipalType.SERVICE)


def _unattributed(owner_id: Optional[str]) -> bool:
    """A record created before `created_by_user_id` existed cannot be
    attributed. It stays reachable by any authenticated caller exactly as
    before, rather than disappearing from its legitimate owner."""
    return not owner_id


async def _ensure_job_owner(
    job_id: str,
    principal: Principal,
    container: ServiceContainer,
) -> None:
    """Raise 404 unless the caller created `job_id` (or is privileged)."""
    record = await container.job_repository.get(job_id)
    if record is None:
        # Losing the race with a real deletion is the same answer as "not
        # yours" - the route would 404 one line later anyway.
        raise NotFoundError("No job found.", internal_detail=f"job_id={job_id!r} not found")
    if _is_privileged(principal) or _unattributed(record.created_by_user_id):
        return
    if record.created_by_user_id != principal.subject_id:
        raise NotFoundError(
            "No job found.",
            internal_detail=(
                f"principal subject_id={principal.subject_id!r} attempted to "
                f"access job {job_id!r} owned by {record.created_by_user_id!r}"
            ),
        )


def _require_identity(principal: Principal) -> None:
    if principal.subject_id is None:
        raise UnauthorizedError()


async def require_job_owner(
    job_id: str,
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Require that the caller created `job_id` (or is an admin).

    Attached to every route that mutates or exposes a job's candidate data -
    edit, archive, matching, applications, leaderboard, rubric lifecycle.
    Plain `GET /jobs` and `GET /jobs/{job_id}` stay public: a job posting is a
    public document, its applicants and results are not.
    """
    if not settings.auth_enabled:
        return principal
    _require_identity(principal)
    await _ensure_job_owner(job_id, principal, container)
    return principal


async def require_job_query_owner(
    job_id: Optional[str] = Query(default=None),
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Ownership for `GET /applications?job_id=...`.

    This is the job-scoped listing path that bypasses `/jobs/{job_id}/...`.
    When the request is candidate-scoped (`candidate_id=...`) there is no job
    to own here; the route validates candidate ownership itself.
    """
    if not settings.auth_enabled or not job_id:
        return principal
    _require_identity(principal)
    await _ensure_job_owner(job_id, principal, container)
    return principal


async def require_application_access(
    application_id: str,
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Require that the caller owns the application's *job* or *candidate*.

    Without this, `/applications/{id}` (and the interview/evaluation/
    transcript lookups under it) is a second front door around the job
    ownership check: a recruiter who learns an application id can read
    another tenant's candidate data.
    """
    if not settings.auth_enabled:
        return principal
    _require_identity(principal)
    if _is_privileged(principal):
        return principal

    application = await container.application_repository.get(application_id)
    if application is None:
        raise NotFoundError(
            "No application found.",
            internal_detail=f"application_id={application_id!r} not found",
        )

    # Recruiter path: application -> job -> created_by_user_id.
    job = await container.job_repository.get(application.job_id)
    if job is not None and (
        _unattributed(job.created_by_user_id)
        or job.created_by_user_id == principal.subject_id
    ):
        return principal

    # Candidate path: the application is theirs if its candidate record is
    # linked to this user account.
    candidate = await container.candidate_repository.get(application.candidate_id)
    if candidate is not None and candidate.user_id == principal.subject_id:
        return principal

    raise NotFoundError(
        "No application found.",
        internal_detail=(
            f"principal subject_id={principal.subject_id!r} is neither the "
            f"job owner nor the candidate for application {application_id!r}"
        ),
    )


async def _ensure_evaluation_owner(
    evaluation_id: str,
    principal: Principal,
    container: ServiceContainer,
    *,
    allow_candidate: bool,
) -> None:
    evaluation = await container.evaluation_repository.get(evaluation_id)
    if evaluation is None:
        raise NotFoundError(
            "No evaluation found.",
            internal_detail=f"evaluation_id={evaluation_id!r} not found",
        )
    if _is_privileged(principal):
        return

    # Evaluation carries its job_id directly; no session indirection needed.
    job = await container.job_repository.get(evaluation.job_id)
    if job is not None and (
        _unattributed(job.created_by_user_id)
        or job.created_by_user_id == principal.subject_id
    ):
        return

    if allow_candidate:
        candidate = await container.candidate_repository.get(evaluation.candidate_id)
        if candidate is not None and candidate.user_id == principal.subject_id:
            return

    raise NotFoundError(
        "No evaluation found.",
        internal_detail=(
            f"principal subject_id={principal.subject_id!r} is neither the "
            f"owning recruiter nor the candidate for evaluation {evaluation_id!r}"
        ),
    )


async def require_evaluation_access(
    evaluation_id: str,
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Read access: the owning recruiter, the candidate it is about, or admin.

    An evaluation carries the full sealed report for one candidate, so the
    unguessable id alone is not an authorisation. 404 otherwise, so an id
    cannot be used as a capability token.
    """
    if not settings.auth_enabled:
        return principal
    _require_identity(principal)
    await _ensure_evaluation_owner(
        evaluation_id, principal, container, allow_candidate=True
    )
    return principal


async def require_evaluation_management(
    evaluation_id: str,
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Mutating access: only the owning recruiter or an admin.

    A candidate may READ their report, but retrying an evaluation restarts
    work and changes its state, which is a recruiter/admin decision. Reusing
    the read dependency here would let a candidate mutate their own
    evaluation.
    """
    if not settings.auth_enabled:
        return principal
    _require_identity(principal)
    await _ensure_evaluation_owner(
        evaluation_id, principal, container, allow_candidate=False
    )
    return principal


__all__ = [
    "require_application_access",
    "require_evaluation_access",
    "require_evaluation_management",
    "require_job_owner",
    "require_job_query_owner",
]
