"""
Candidate endpoints.

Thin translators, same pattern as api/routes/jobs.py: no resume-parsing
logic lives here - that stays inside `agents/resume_parser/agent.py` via
`services/candidate_service.py`.
"""

from fastapi import APIRouter, Depends, File, Form, UploadFile

from api.models_candidates import (
    CandidateListResponse,
    CandidateResponse,
    ParseResumeFileResponse,
    RegisterCandidateRequest,
    UpdateCandidateRequest,
)
from core.dependencies import get_candidate_service
from core.errors import BadRequestError, NotFoundError
from core.security import Principal, require_admin, require_authenticated
from services.candidate_service import CandidateService
from utils.resume_documents import (
    ResumeExtractionError,
    UnsupportedResumeFormatError,
    extract_resume_text,
)

router = APIRouter(prefix="/candidates", tags=["candidates"])

# Resumes are text-dominant documents; 5 MB is generous headroom over any
# real resume while still well under AppSettings.max_request_body_bytes'
# global default (12 MB) - a friendlier, format-specific message instead of
# just letting the global body-size limit reject it anonymously.
_MAX_RESUME_FILE_BYTES = 5 * 1024 * 1024


@router.post(
    "",
    response_model=CandidateResponse,
    status_code=201,
    responses={
        409: {
            "description": "A candidate with the supplied candidate_id already exists."
        },
    },
)
async def register_candidate(
    payload: RegisterCandidateRequest,
    service: CandidateService = Depends(get_candidate_service),
    principal: Principal = Depends(require_authenticated),
) -> CandidateResponse:
    """POST /candidates - parse raw resume text (via the existing
    `ResumeParserAgent`) into a structured candidate profile and store it.

    Errors: 409 if a caller-supplied `candidate_id` is already stored; 503
    `dependency_unavailable` only if even the parser's own deterministic
    fallback fails (a genuine unexpected error - see
    agents/resume_parser/agent.py's module docstring); 422 for a missing
    `resume_text`/`candidate_name`.

    The candidate is linked to the authenticated user (principal.subject_id).
    When AUTH_ENABLED=false (tests/dev), subject_id is None, so we use a
    default test user_id.
    """
    user_id = principal.subject_id or "user_anonymous"
    record = await service.register_candidate(
        resume_text=payload.resume_text,
        candidate_name=payload.candidate_name,
        candidate_id=payload.candidate_id,
        user_id=user_id,
    )
    return CandidateResponse.from_record(record)


@router.post("/parse-resume-file", response_model=ParseResumeFileResponse)
async def parse_resume_file(
    resume_file: UploadFile = File(...),
    candidate_name: str = Form(..., min_length=1, max_length=200),
    service: CandidateService = Depends(get_candidate_service),
    principal: Principal = Depends(require_authenticated),
) -> ParseResumeFileResponse:
    """POST /candidates/parse-resume-file - upload a .pdf/.docx resume,
    extract its plain text, and run the EXISTING `ResumeParserAgent` on it
    for a preview the candidate can review/edit.

    Does NOT create a candidate record - that still only happens via the
    existing `POST /candidates` (unmodified), once the candidate confirms
    the (possibly edited) text this endpoint extracted. `candidate_name` is
    required here for the same reason it is on `POST /candidates`: the
    parser takes it as an input rather than detecting it from the resume
    (agents/resume_parser/agent.py has no "extract the candidate's name"
    step) - the frontend collects it before the upload, not after.

    Errors: 400 `invalid_request` for a non-PDF/DOCX file, an empty upload,
    an oversized upload, or a file with no extractable text (corrupted,
    password-protected, or a scanned image with no text layer); 503
    `dependency_unavailable` if even the parser's own deterministic
    fallback fails.
    """
    content = await resume_file.read()
    if not content:
        raise BadRequestError("The uploaded file is empty.")
    if len(content) > _MAX_RESUME_FILE_BYTES:
        raise BadRequestError(
            f"The uploaded resume is too large (max "
            f"{_MAX_RESUME_FILE_BYTES // (1024 * 1024)} MB)."
        )

    try:
        resume_text, source_format = extract_resume_text(
            resume_file.filename or "", content
        )
    except (UnsupportedResumeFormatError, ResumeExtractionError) as exc:
        raise BadRequestError(str(exc)) from exc

    parsed_resume, used_fallback, warning = await service.preview_resume(
        resume_text=resume_text,
        candidate_name=candidate_name,
    )
    parsed_resume = parsed_resume.model_copy(update={"source_format": source_format})
    return ParseResumeFileResponse(
        parsed_resume=parsed_resume,
        resume_text=resume_text,
        used_fallback=used_fallback,
        parse_warning=warning,
    )


@router.get("/me", response_model=CandidateResponse)
async def get_my_candidate(
    service: CandidateService = Depends(get_candidate_service),
    principal: Principal = Depends(require_authenticated),
) -> CandidateResponse:
    """GET /candidates/me - the authenticated caller's own candidate
    profile, resolved by `user_id` rather than a remembered `candidate_id`.

    The real fix for a real bug: `candidate_id` used to be knowable to the
    frontend ONLY as a side effect of `POST /candidates` succeeding
    (apply.html cached it into the browser's stored user object right
    there); logging back in later overwrote that cached object without it
    (login.html only ever stored name/role/user_id), so a returning
    candidate's own dashboard had no candidate_id to query applications
    with and showed zero even though the application still existed
    server-side. This endpoint lets the frontend re-resolve it from the
    one thing that IS always available after login - the authenticated
    user_id - instead of only ever caching a value handed to it once.

    Registered ahead of `/{candidate_id}` below so "me" is never captured
    as a candidate_id.

    Errors: 404 `not_found` if this user has not registered a candidate
    profile yet (a normal, valid state - e.g. between signup and their
    first resume upload).
    """
    user_id = principal.subject_id or "user_anonymous"
    record = await service.get_for_user(user_id)
    if record is None:
        raise NotFoundError(
            "No candidate profile registered for this user yet",
            internal_detail=f"user_id={user_id!r}",
        )
    return CandidateResponse.from_record(record)


@router.get("/{candidate_id}", response_model=CandidateResponse)
async def get_candidate(
    candidate_id: str,
    service: CandidateService = Depends(get_candidate_service),
    principal: Principal = Depends(require_authenticated),
) -> CandidateResponse:
    """GET /candidates/{candidate_id} - a recruiter reviewing an applicant
    (e.g. screening.html's "View Resume") may read ANY candidate; a
    candidate may only read their own.

    Errors: 404 `not_found`, 403 `forbidden` if a non-recruiter caller does
    not own this candidate.
    """
    if principal.has_scopes(["recruiter:read"]):
        return CandidateResponse.from_record(await service.get_candidate(candidate_id))
    user_id = principal.subject_id or "user_anonymous"
    record = await service.validate_candidate_ownership(candidate_id, user_id)
    return CandidateResponse.from_record(record)


@router.get("", response_model=CandidateListResponse)
async def list_candidates(
    service: CandidateService = Depends(get_candidate_service),
    principal: Principal = Depends(require_admin),
) -> CandidateListResponse:
    """GET /candidates - every registered candidate. Admin only.

    Each row carries a full parsed resume (name, email, phone, location), so
    this is the platform's entire candidate PII in one response. It is not
    gated on `recruiter:read`: signup lets anyone pick the recruiter role,
    so that scope would not keep a stranger out. Recruiters reach their
    applicants through `GET /jobs/{job_id}/applications` instead.

    Errors: 401 if unauthenticated, 403 `forbidden` if not an active admin.
    Inert while AUTH_ENABLED=false, like every other auth dependency.
    """
    records = await service.list_candidates()
    return CandidateListResponse.from_records(records)


@router.patch("/{candidate_id}", response_model=CandidateResponse)
async def update_candidate(
    candidate_id: str,
    payload: UpdateCandidateRequest,
    service: CandidateService = Depends(get_candidate_service),
    principal: Principal = Depends(require_authenticated),
) -> CandidateResponse:
    """PATCH /candidates/{candidate_id} - re-parse (`resume_text`) and/or a
    direct field edit; see services/candidate_service.py:update_candidate
    for exactly how the two combine.

    Errors: 404 `not_found`, 403 `forbidden` if the candidate does not belong
    to the authenticated user; 503 `dependency_unavailable` if a supplied
    `resume_text` fails to parse even via the fallback.
    """
    user_id = principal.subject_id or "user_anonymous"
    await service.validate_candidate_ownership(candidate_id, user_id)
    data = payload.model_dump(exclude_unset=True)
    resume_text = data.pop("resume_text", None)
    record = await service.update_candidate(
        candidate_id, resume_text=resume_text, patch=data
    )
    return CandidateResponse.from_record(record)
