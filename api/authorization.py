"""Route-level ownership checks.

`core.security` answers "who is calling"; this module answers "may this caller
touch *this record*". The two are deliberately separate: identity is a
property of the request, while ownership is a property of the stored row and
therefore needs a repository lookup that `core.security` must not depend on.

Every check here is inert while `AUTH_ENABLED=false`, matching the rest of
the auth boundary (see core/security.py) so the zero-configuration local app
keeps working exactly as before. Once auth is on, a caller who is not the
record's owner is answered with **404, not 403**: telling a stranger that a
job/evaluation exists but belongs to someone else leaks the existence and
shape of another tenant's data (core/errors.py's NotFoundError maps to the
project's standard not_found body).
"""
from __future__ import annotations

from fastapi import Depends

from core.config import AppSettings, get_settings
from core.container import ServiceContainer
from core.dependencies import get_container
from core.errors import NotFoundError, UnauthorizedError
from core.security import Principal, PrincipalType, require_authenticated


def _is_privileged(principal: Principal) -> bool:
    """Admins and the service itself may act across tenants; recruiters and
    candidates may not."""
    return principal.principal_type in (PrincipalType.ADMIN, PrincipalType.SERVICE)


async def require_job_owner(
    job_id: str,
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Require that the caller created `job_id` (or is an admin).

    Attached to every route that mutates or exposes a job's candidate data -
    edit, archive, matching, applications, leaderboard. Plain `GET /jobs`
    and `GET /jobs/{job_id}` stay public: a job posting is a public document,
    its applicants and results are not.
    """
    if not settings.auth_enabled:
        return principal
    if principal.subject_id is None:
        raise UnauthorizedError()

    record = await container.job_repository.get(job_id)
    if record is None:
        # Losing the race with a real deletion is the same answer as "not
        # yours" - the route would 404 one line later anyway.
        raise NotFoundError("No job found.", internal_detail=f"job_id={job_id!r} not found")

    if _is_privileged(principal):
        return principal

    # Jobs created before `created_by_user_id` existed cannot be attributed;
    # they stay reachable by any authenticated caller exactly as before,
    # rather than disappearing from their legitimate owners.
    if record.created_by_user_id and record.created_by_user_id != principal.subject_id:
        raise NotFoundError(
            "No job found.",
            internal_detail=(
                f"principal subject_id={principal.subject_id!r} attempted to "
                f"access job {job_id!r} owned by {record.created_by_user_id!r}"
            ),
        )
    return principal


async def require_evaluation_access(
    evaluation_id: str,
    principal: Principal = Depends(require_authenticated),
    settings: AppSettings = Depends(get_settings),
    container: ServiceContainer = Depends(get_container),
) -> Principal:
    """Require that the caller owns the evaluation, either as the recruiter
    who owns its job or as the candidate it was produced for (or as admin).

    An evaluation carries the full sealed report for one candidate, so the
    unguessable id alone is not an authorisation (the previous capability-only
    model allowed any authenticated caller who obtained an id - from a shared
    link, a log, or another endpoint - to read it).
    """
    if not settings.auth_enabled:
        return principal
    if principal.subject_id is None:
        raise UnauthorizedError()
    if _is_privileged(principal):
        return principal

    evaluation = await container.evaluation_repository.get(evaluation_id)
    if evaluation is None:
        raise NotFoundError(
            "No evaluation found.",
            internal_detail=f"evaluation_id={evaluation_id!r} not found",
        )

    # Recruiter path: evaluation -> session -> job -> created_by_user_id.
    session = await container.session_repository.get(evaluation.session_id)
    if session is not None:
        job = await container.job_repository.get(session.job_id)
        if job is not None and job.created_by_user_id == principal.subject_id:
            return principal

    # Candidate path: the evaluation is theirs if the candidate record that
    # owns it is linked to this user account.
    candidate = await container.candidate_repository.get(evaluation.candidate_id)
    if candidate is not None and candidate.user_id == principal.subject_id:
        return principal

    raise NotFoundError(
        "No evaluation found.",
        internal_detail=(
            f"principal subject_id={principal.subject_id!r} is neither the "
            f"owning recruiter nor the candidate for evaluation {evaluation_id!r}"
        ),
    )


__all__ = ["require_evaluation_access", "require_job_owner"]
