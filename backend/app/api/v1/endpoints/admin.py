from datetime import datetime, timedelta
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user
from app.db.llm_session import get_llm_analytics_db
from app.db.session import get_db
from app.models.chat import ChatMessage, ChatSession, GuardrailViolation
from app.models.llm_response_metric import LLMResponseMetric
from app.models.request_log import APIRequestLog
from app.models.user import RoleEnum, User

router = APIRouter()


class AnalyticsOverview(BaseModel):
    totalQueries: int
    guardrailBlocks: int
    avgLatency: str
    activeUsers: int
    blockedUsers: int


class GuardrailViolationOut(BaseModel):
    id: int
    user_id: str
    user_email: Optional[str] = None
    user_name: Optional[str] = None
    user_state: Optional[str] = None
    keyword_used: Optional[str] = None
    question: Optional[str] = None
    created_at: str


class GuardrailViolationListResponse(BaseModel):
    total: int
    items: List[GuardrailViolationOut]


class UserSummaryOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    state: Optional[str] = None
    national_id_linked: str
    is_active: bool
    is_blocked: bool
    created_at: str


class UserSummaryListResponse(BaseModel):
    total: int
    items: List[UserSummaryOut]


class BlockUserPayload(BaseModel):
    blocked: bool


class BlockUserResponse(BaseModel):
    message: str
    user: UserSummaryOut


class APIRequestLogOut(BaseModel):
    id: int
    method: str
    endpoint_pattern: Optional[str] = None
    path: str
    full_url: str
    status_code: int
    response_time_ms: float
    llm_response_time_ms: Optional[float] = None
    user_id: Optional[str] = None
    user_email: Optional[str] = None
    created_at: str


class APIRequestLogListResponse(BaseModel):
    total: int
    items: List[APIRequestLogOut]


class LLMResponseLogOut(BaseModel):
    id: int
    request_path: str
    llm_response_time_ms: float
    user_id: Optional[str] = None
    user_email: Optional[str] = None
    created_at: str


class LLMResponseLogListResponse(BaseModel):
    total: int
    items: List[LLMResponseLogOut]


class RequestBreakdownItem(BaseModel):
    label: str
    count: int


class EndpointPerformanceItem(BaseModel):
    endpoint: str
    count: int
    avg_response_time_ms: float


class RequestTrendPoint(BaseModel):
    date: str
    count: int
    avg_response_time_ms: float


class LLMResponseTrendPoint(BaseModel):
    date: str
    avg_llm_response_time_ms: float


class LLMInvocationTrendPoint(BaseModel):
    date: str
    count: int
    avg_llm_response_time_ms: float


class LLMPathPerformanceItem(BaseModel):
    path: str
    count: int
    avg_llm_response_time_ms: float


class APIRequestAnalyticsResponse(BaseModel):
    total_requests: int
    avg_response_time_ms: float
    avg_llm_response_time_ms: float
    error_rate_percent: float
    slow_requests: int
    method_breakdown: List[RequestBreakdownItem]
    status_breakdown: List[RequestBreakdownItem]
    top_endpoints: List[EndpointPerformanceItem]
    trend: List[RequestTrendPoint]
    llm_response_trend: List[LLMResponseTrendPoint]


class LLMResponseAnalyticsResponse(BaseModel):
    total_invocations: int
    avg_llm_response_time_ms: float
    slow_invocations: int
    top_paths: List[LLMPathPerformanceItem]
    trend: List[LLMInvocationTrendPoint]


def require_admin(current_user: User) -> User:
    if current_user.role not in (RoleEnum.SUPER_ADMIN, RoleEnum.REGIONAL_ADMIN):
        raise HTTPException(status_code=403, detail="Unauthorized")
    return current_user


def serialize_user(user: User) -> UserSummaryOut:
    return UserSummaryOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.value if hasattr(user.role, "value") else str(user.role),
        state=user.state,
        national_id_linked=user.national_id_linked,
        is_active=bool(user.is_active),
        is_blocked=bool(user.is_blocked),
        created_at=user.created_at.isoformat() if user.created_at else "",
    )


async def get_scoped_user_ids(db: AsyncSession, current_user: User) -> List[int]:
    if current_user.role == RoleEnum.SUPER_ADMIN:
        result = await db.execute(select(User.id))
    else:
        result = await db.execute(
            select(User.id).where(User.state == current_user.state)
        )
    return [row[0] for row in result.all()]


def parse_method_filter(method: Optional[str]) -> Optional[str]:
    if method is None:
        return None
    value = method.strip().upper()
    if not value:
        return None
    return value


def apply_filters(statement, filters: List):
    for condition in filters:
        statement = statement.where(condition)
    return statement


@router.get("/overview", response_model=AnalyticsOverview)
async def get_admin_overview(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    current_user = require_admin(current_user)

    query = (
        select(func.count(ChatMessage.id))
        .join(ChatSession, ChatMessage.session_id == ChatSession.id)
        .join(User, ChatSession.user_id == User.id)
        .where(ChatMessage.role == "user")
    )
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        query = query.where(User.state == current_user.state)

    query_result = await db.execute(query)
    total_queries = int(query_result.scalar() or 0)

    scoped_user_ids = await get_scoped_user_ids(db, current_user)
    scoped_user_ids_str = [str(user_id) for user_id in scoped_user_ids]

    guardrail_blocks = 0
    if current_user.role == RoleEnum.SUPER_ADMIN:
        guardrail_result = await db.execute(select(func.count(GuardrailViolation.id)))
        guardrail_blocks = int(guardrail_result.scalar() or 0)
    elif scoped_user_ids_str:
        guardrail_result = await db.execute(
            select(func.count(GuardrailViolation.id)).where(
                GuardrailViolation.user_id.in_(scoped_user_ids_str)
            )
        )
        guardrail_blocks = int(guardrail_result.scalar() or 0)

    active_users_query = select(func.count(User.id)).where(
        User.is_active.is_(True),
        User.is_blocked.is_(False),
    )
    blocked_users_query = select(func.count(User.id)).where(User.is_blocked.is_(True))
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        active_users_query = active_users_query.where(User.state == current_user.state)
        blocked_users_query = blocked_users_query.where(User.state == current_user.state)

    active_users_result = await db.execute(active_users_query)
    blocked_users_result = await db.execute(blocked_users_query)

    return AnalyticsOverview(
        totalQueries=total_queries,
        guardrailBlocks=guardrail_blocks,
        avgLatency="N/A",
        activeUsers=int(active_users_result.scalar() or 0),
        blockedUsers=int(blocked_users_result.scalar() or 0),
    )


@router.get("/guardrail-violations", response_model=GuardrailViolationListResponse)
async def get_guardrail_violations(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    search: Optional[str] = Query(default=None, min_length=1, max_length=255),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)

    filters: List = []
    scoped_user_ids_str: List[str] = []
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        scoped_user_ids = await get_scoped_user_ids(db, current_user)
        scoped_user_ids_str = [str(user_id) for user_id in scoped_user_ids]
        if not scoped_user_ids_str:
            return GuardrailViolationListResponse(total=0, items=[])
        filters.append(GuardrailViolation.user_id.in_(scoped_user_ids_str))

    if search:
        normalized_search = search.strip().lower()
        search_clauses = [
            func.lower(func.coalesce(GuardrailViolation.keyword_used, "")).like(f"%{normalized_search}%"),
            func.lower(func.coalesce(GuardrailViolation.question, "")).like(f"%{normalized_search}%"),
        ]
        if normalized_search.isdigit():
            search_clauses.append(GuardrailViolation.user_id == normalized_search)

        matched_users_stmt = select(User.id).where(
            or_(
                func.lower(User.email).like(f"%{normalized_search}%"),
                func.lower(User.full_name).like(f"%{normalized_search}%"),
            )
        )
        if current_user.role == RoleEnum.REGIONAL_ADMIN:
            matched_users_stmt = matched_users_stmt.where(User.state == current_user.state)
        matched_users_result = await db.execute(matched_users_stmt)
        matched_user_ids_str = [str(row[0]) for row in matched_users_result.all()]
        if matched_user_ids_str:
            search_clauses.append(GuardrailViolation.user_id.in_(matched_user_ids_str))

        filters.append(or_(*search_clauses))

    total_stmt = apply_filters(select(func.count(GuardrailViolation.id)), filters)
    total_result = await db.execute(total_stmt)
    total = int(total_result.scalar() or 0)

    violations_stmt = apply_filters(
        select(GuardrailViolation)
        .order_by(desc(GuardrailViolation.created_at))
        .offset(offset)
        .limit(limit),
        filters,
    )

    violations_result = await db.execute(violations_stmt)
    violations = violations_result.scalars().all()

    user_ids = sorted({
        int(violation.user_id)
        for violation in violations
        if violation.user_id and str(violation.user_id).isdigit()
    })
    user_details: Dict[str, Dict[str, Optional[str]]] = {}
    if user_ids:
        users_stmt = select(User.id, User.email, User.full_name, User.state).where(User.id.in_(user_ids))
        users_result = await db.execute(users_stmt)
        user_details = {
            str(row.id): {
                "email": row.email,
                "full_name": row.full_name,
                "state": row.state,
            }
            for row in users_result.all()
        }

    return GuardrailViolationListResponse(
        total=total,
        items=[
            GuardrailViolationOut(
                id=v.id,
                user_id=v.user_id,
                user_email=user_details.get(v.user_id, {}).get("email"),
                user_name=user_details.get(v.user_id, {}).get("full_name"),
                user_state=user_details.get(v.user_id, {}).get("state"),
                keyword_used=v.keyword_used,
                question=v.question,
                created_at=v.created_at.isoformat() if v.created_at else "",
            )
            for v in violations
        ],
    )


@router.get("/users", response_model=UserSummaryListResponse)
async def get_users_for_admin(
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    include_admins: bool = Query(default=True),
    search: Optional[str] = Query(default=None, min_length=1, max_length=255),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)

    filters: List = []
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        filters.append(User.state == current_user.state)
    if not include_admins:
        filters.append(User.role == RoleEnum.USER)
    if search:
        normalized_search = search.strip()
        search_clauses = [
            func.lower(User.email).like(f"%{normalized_search.lower()}%"),
        ]
        search_clauses.append(func.lower(User.full_name).like(f"%{normalized_search.lower()}%"))
        if normalized_search.isdigit():
            search_clauses.append(User.id == int(normalized_search))
        filters.append(or_(*search_clauses))

    total_stmt = apply_filters(select(func.count(User.id)), filters)
    total_result = await db.execute(total_stmt)
    total = int(total_result.scalar() or 0)

    stmt = apply_filters(
        select(User)
        .order_by(desc(User.created_at))
        .offset(offset)
        .limit(limit),
        filters,
    )
    result = await db.execute(stmt)
    users = result.scalars().all()
    return UserSummaryListResponse(
        total=total,
        items=[serialize_user(user) for user in users],
    )


@router.get("/request-logs", response_model=APIRequestLogListResponse)
async def get_api_request_logs(
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    method: Optional[str] = Query(default=None),
    status_code: Optional[int] = Query(default=None, ge=100, le=599),
    search: Optional[str] = Query(default=None, min_length=1, max_length=255),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)

    filters: List = []
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        scoped_user_ids = await get_scoped_user_ids(db, current_user)
        scoped_user_ids_str = [str(user_id) for user_id in scoped_user_ids]
        if not scoped_user_ids_str:
            return APIRequestLogListResponse(total=0, items=[])
        filters.append(APIRequestLog.user_id.in_(scoped_user_ids_str))

    parsed_method = parse_method_filter(method)
    if parsed_method:
        filters.append(APIRequestLog.method == parsed_method)
    if status_code is not None:
        filters.append(APIRequestLog.status_code == status_code)
    if search:
        normalized_search = search.strip().lower()
        search_clauses = [
            func.lower(APIRequestLog.path).like(f"%{normalized_search}%"),
            func.lower(func.coalesce(APIRequestLog.endpoint_pattern, "")).like(f"%{normalized_search}%"),
            func.lower(APIRequestLog.full_url).like(f"%{normalized_search}%"),
        ]
        if normalized_search.isdigit():
            search_clauses.append(APIRequestLog.user_id == normalized_search)
        filters.append(or_(*search_clauses))

    total_stmt = apply_filters(select(func.count(APIRequestLog.id)), filters)
    total_result = await db.execute(total_stmt)
    total = int(total_result.scalar() or 0)

    logs_stmt = apply_filters(
        select(APIRequestLog)
        .order_by(desc(APIRequestLog.created_at))
        .offset(offset)
        .limit(limit),
        filters,
    )
    logs_result = await db.execute(logs_stmt)
    logs = logs_result.scalars().all()

    user_ids = sorted({
        int(log.user_id)
        for log in logs
        if log.user_id and str(log.user_id).isdigit()
    })
    user_email_lookup: Dict[str, str] = {}
    if user_ids:
        users_result = await db.execute(
            select(User.id, User.email).where(User.id.in_(user_ids))
        )
        user_email_lookup = {str(row.id): row.email for row in users_result.all()}

    return APIRequestLogListResponse(
        total=total,
        items=[
            APIRequestLogOut(
                id=log.id,
                method=log.method,
                endpoint_pattern=log.endpoint_pattern,
                path=log.path,
                full_url=log.full_url,
                status_code=log.status_code,
                response_time_ms=float(log.response_time_ms or 0),
                llm_response_time_ms=(
                    round(float(log.llm_response_time_ms), 2)
                    if log.llm_response_time_ms is not None
                    else None
                ),
                user_id=log.user_id,
                user_email=user_email_lookup.get(str(log.user_id)),
                created_at=log.created_at.isoformat() if log.created_at else "",
            )
            for log in logs
        ],
    )


@router.get("/request-analytics", response_model=APIRequestAnalyticsResponse)
async def get_api_request_analytics(
    days: int = Query(default=7, ge=1, le=30),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)
    since = datetime.utcnow() - timedelta(days=days - 1)

    filters: List = [APIRequestLog.created_at >= since]
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        scoped_user_ids = await get_scoped_user_ids(db, current_user)
        scoped_user_ids_str = [str(user_id) for user_id in scoped_user_ids]
        if not scoped_user_ids_str:
            return APIRequestAnalyticsResponse(
                total_requests=0,
                avg_response_time_ms=0.0,
                avg_llm_response_time_ms=0.0,
                error_rate_percent=0.0,
                slow_requests=0,
                method_breakdown=[],
                status_breakdown=[],
                top_endpoints=[],
                trend=[],
                llm_response_trend=[],
            )
        filters.append(APIRequestLog.user_id.in_(scoped_user_ids_str))

    total_result = await db.execute(
        apply_filters(select(func.count(APIRequestLog.id)), filters)
    )
    total_requests = int(total_result.scalar() or 0)

    avg_result = await db.execute(
        apply_filters(select(func.avg(APIRequestLog.response_time_ms)), filters)
    )
    avg_response_time_ms = float(avg_result.scalar() or 0)

    avg_llm_result = await db.execute(
        apply_filters(select(func.avg(APIRequestLog.llm_response_time_ms)), filters)
    )
    avg_llm_response_time_ms = float(avg_llm_result.scalar() or 0)

    error_result = await db.execute(
        apply_filters(
            select(func.count(APIRequestLog.id)).where(APIRequestLog.status_code >= 400),
            filters,
        )
    )
    error_requests = int(error_result.scalar() or 0)

    slow_result = await db.execute(
        apply_filters(
            select(func.count(APIRequestLog.id)).where(APIRequestLog.response_time_ms >= 1000),
            filters,
        )
    )
    slow_requests = int(slow_result.scalar() or 0)

    method_rows = await db.execute(
        apply_filters(
            select(APIRequestLog.method, func.count(APIRequestLog.id))
            .group_by(APIRequestLog.method)
            .order_by(desc(func.count(APIRequestLog.id))),
            filters,
        )
    )
    method_breakdown = [
        RequestBreakdownItem(label=(row[0] or "UNKNOWN"), count=int(row[1] or 0))
        for row in method_rows.all()
    ]

    status_rows = await db.execute(
        apply_filters(
            select(APIRequestLog.status_code, func.count(APIRequestLog.id))
            .group_by(APIRequestLog.status_code)
            .order_by(APIRequestLog.status_code.asc()),
            filters,
        )
    )
    status_breakdown = [
        RequestBreakdownItem(label=str(row[0]), count=int(row[1] or 0))
        for row in status_rows.all()
    ]

    endpoint_rows = await db.execute(
        apply_filters(
            select(
                func.coalesce(APIRequestLog.endpoint_pattern, APIRequestLog.path),
                func.count(APIRequestLog.id),
                func.avg(APIRequestLog.response_time_ms),
            )
            .group_by(func.coalesce(APIRequestLog.endpoint_pattern, APIRequestLog.path))
            .order_by(desc(func.count(APIRequestLog.id)))
            .limit(8),
            filters,
        )
    )
    top_endpoints = [
        EndpointPerformanceItem(
            endpoint=row[0] or "Unknown",
            count=int(row[1] or 0),
            avg_response_time_ms=round(float(row[2] or 0), 2),
        )
        for row in endpoint_rows.all()
    ]

    trend_rows_result = await db.execute(
        apply_filters(
            select(APIRequestLog.created_at, APIRequestLog.response_time_ms),
            filters,
        )
    )
    trend_rows = trend_rows_result.all()

    trend_map: Dict[str, Dict[str, float]] = {}
    for i in range(days):
        day = (since + timedelta(days=i)).date().isoformat()
        trend_map[day] = {"count": 0, "total_ms": 0.0}

    for row in trend_rows:
        created_at = row[0]
        if not created_at:
            continue
        day_key = created_at.date().isoformat()
        if day_key not in trend_map:
            continue
        trend_map[day_key]["count"] += 1
        trend_map[day_key]["total_ms"] += float(row[1] or 0)

    trend = [
        RequestTrendPoint(
            date=day,
            count=int(meta["count"]),
            avg_response_time_ms=round(
                float(meta["total_ms"]) / meta["count"], 2
            ) if meta["count"] else 0.0,
        )
        for day, meta in sorted(trend_map.items(), key=lambda item: item[0])
    ]

    llm_trend_rows_result = await db.execute(
        apply_filters(
            select(APIRequestLog.created_at, APIRequestLog.llm_response_time_ms).where(
                APIRequestLog.llm_response_time_ms.is_not(None)
            ),
            filters,
        )
    )
    llm_trend_rows = llm_trend_rows_result.all()

    llm_trend_map: Dict[str, Dict[str, float]] = {}
    for i in range(days):
        day = (since + timedelta(days=i)).date().isoformat()
        llm_trend_map[day] = {"count": 0, "total_ms": 0.0}

    for row in llm_trend_rows:
        created_at = row[0]
        llm_time = row[1]
        if not created_at or llm_time is None:
            continue
        day_key = created_at.date().isoformat()
        if day_key not in llm_trend_map:
            continue
        llm_trend_map[day_key]["count"] += 1
        llm_trend_map[day_key]["total_ms"] += float(llm_time)

    llm_response_trend = [
        LLMResponseTrendPoint(
            date=day,
            avg_llm_response_time_ms=round(
                float(meta["total_ms"]) / meta["count"], 2
            ) if meta["count"] else 0.0,
        )
        for day, meta in sorted(llm_trend_map.items(), key=lambda item: item[0])
    ]

    error_rate_percent = round((error_requests / total_requests) * 100, 2) if total_requests else 0.0

    return APIRequestAnalyticsResponse(
        total_requests=total_requests,
        avg_response_time_ms=round(avg_response_time_ms, 2),
        avg_llm_response_time_ms=round(avg_llm_response_time_ms, 2),
        error_rate_percent=error_rate_percent,
        slow_requests=slow_requests,
        method_breakdown=method_breakdown,
        status_breakdown=status_breakdown,
        top_endpoints=top_endpoints,
        trend=trend,
        llm_response_trend=llm_response_trend,
    )


@router.get("/llm-response-logs", response_model=LLMResponseLogListResponse)
async def get_llm_response_logs(
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    search: Optional[str] = Query(default=None, min_length=1, max_length=255),
    db: AsyncSession = Depends(get_db),
    llm_db: AsyncSession = Depends(get_llm_analytics_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)

    filters: List = []
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        scoped_user_ids = await get_scoped_user_ids(db, current_user)
        scoped_user_ids_str = [str(user_id) for user_id in scoped_user_ids]
        if not scoped_user_ids_str:
            return LLMResponseLogListResponse(total=0, items=[])
        filters.append(LLMResponseMetric.user_id.in_(scoped_user_ids_str))

    if search:
        normalized_search = search.strip().lower()
        search_clauses = [
            func.lower(LLMResponseMetric.request_path).like(f"%{normalized_search}%"),
        ]
        if normalized_search.isdigit():
            search_clauses.append(LLMResponseMetric.user_id == normalized_search)
        filters.append(or_(*search_clauses))

    total_stmt = apply_filters(select(func.count(LLMResponseMetric.id)), filters)
    total_result = await llm_db.execute(total_stmt)
    total = int(total_result.scalar() or 0)

    logs_stmt = apply_filters(
        select(LLMResponseMetric)
        .order_by(desc(LLMResponseMetric.created_at))
        .offset(offset)
        .limit(limit),
        filters,
    )
    logs_result = await llm_db.execute(logs_stmt)
    logs = logs_result.scalars().all()

    user_ids = sorted({
        int(log.user_id)
        for log in logs
        if log.user_id and str(log.user_id).isdigit()
    })
    user_email_lookup: Dict[str, str] = {}
    if user_ids:
        users_result = await db.execute(
            select(User.id, User.email).where(User.id.in_(user_ids))
        )
        user_email_lookup = {str(row.id): row.email for row in users_result.all()}

    return LLMResponseLogListResponse(
        total=total,
        items=[
            LLMResponseLogOut(
                id=log.id,
                request_path=log.request_path,
                llm_response_time_ms=round(float(log.llm_response_time_ms or 0), 2),
                user_id=log.user_id,
                user_email=user_email_lookup.get(str(log.user_id)),
                created_at=log.created_at.isoformat() if log.created_at else "",
            )
            for log in logs
        ],
    )


@router.get("/llm-response-analytics", response_model=LLMResponseAnalyticsResponse)
async def get_llm_response_analytics(
    days: int = Query(default=7, ge=1, le=30),
    db: AsyncSession = Depends(get_db),
    llm_db: AsyncSession = Depends(get_llm_analytics_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)
    since = datetime.utcnow() - timedelta(days=days - 1)

    filters: List = [LLMResponseMetric.created_at >= since]
    if current_user.role == RoleEnum.REGIONAL_ADMIN:
        scoped_user_ids = await get_scoped_user_ids(db, current_user)
        scoped_user_ids_str = [str(user_id) for user_id in scoped_user_ids]
        if not scoped_user_ids_str:
            trend = [
                LLMInvocationTrendPoint(
                    date=(since + timedelta(days=i)).date().isoformat(),
                    count=0,
                    avg_llm_response_time_ms=0.0,
                )
                for i in range(days)
            ]
            return LLMResponseAnalyticsResponse(
                total_invocations=0,
                avg_llm_response_time_ms=0.0,
                slow_invocations=0,
                top_paths=[],
                trend=trend,
            )
        filters.append(LLMResponseMetric.user_id.in_(scoped_user_ids_str))

    total_result = await llm_db.execute(
        apply_filters(select(func.count(LLMResponseMetric.id)), filters)
    )
    total_invocations = int(total_result.scalar() or 0)

    avg_result = await llm_db.execute(
        apply_filters(select(func.avg(LLMResponseMetric.llm_response_time_ms)), filters)
    )
    avg_llm_response_time_ms = float(avg_result.scalar() or 0)

    slow_result = await llm_db.execute(
        apply_filters(
            select(func.count(LLMResponseMetric.id)).where(
                LLMResponseMetric.llm_response_time_ms >= 1000
            ),
            filters,
        )
    )
    slow_invocations = int(slow_result.scalar() or 0)

    top_paths_result = await llm_db.execute(
        apply_filters(
            select(
                LLMResponseMetric.request_path,
                func.count(LLMResponseMetric.id),
                func.avg(LLMResponseMetric.llm_response_time_ms),
            )
            .group_by(LLMResponseMetric.request_path)
            .order_by(desc(func.count(LLMResponseMetric.id)))
            .limit(8),
            filters,
        )
    )
    top_paths = [
        LLMPathPerformanceItem(
            path=row[0] or "Unknown",
            count=int(row[1] or 0),
            avg_llm_response_time_ms=round(float(row[2] or 0), 2),
        )
        for row in top_paths_result.all()
    ]

    trend_rows_result = await llm_db.execute(
        apply_filters(
            select(
                LLMResponseMetric.created_at,
                LLMResponseMetric.llm_response_time_ms,
            ),
            filters,
        )
    )
    trend_rows = trend_rows_result.all()

    trend_map: Dict[str, Dict[str, float]] = {}
    for i in range(days):
        day = (since + timedelta(days=i)).date().isoformat()
        trend_map[day] = {"count": 0, "total_ms": 0.0}

    for row in trend_rows:
        created_at = row[0]
        llm_time = row[1]
        if not created_at or llm_time is None:
            continue
        day_key = created_at.date().isoformat()
        if day_key not in trend_map:
            continue
        trend_map[day_key]["count"] += 1
        trend_map[day_key]["total_ms"] += float(llm_time)

    trend = [
        LLMInvocationTrendPoint(
            date=day,
            count=int(meta["count"]),
            avg_llm_response_time_ms=round(
                float(meta["total_ms"]) / meta["count"], 2
            ) if meta["count"] else 0.0,
        )
        for day, meta in sorted(trend_map.items(), key=lambda item: item[0])
    ]

    return LLMResponseAnalyticsResponse(
        total_invocations=total_invocations,
        avg_llm_response_time_ms=round(avg_llm_response_time_ms, 2),
        slow_invocations=slow_invocations,
        top_paths=top_paths,
        trend=trend,
    )


@router.patch("/users/{target_user_id}/block", response_model=BlockUserResponse)
async def block_or_unblock_user(
    target_user_id: int,
    payload: BlockUserPayload,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    current_user = require_admin(current_user)

    result = await db.execute(select(User).where(User.id == target_user_id))
    target_user = result.scalar_one_or_none()
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found")
    if target_user.id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot block your own account")
    if target_user.role != RoleEnum.USER:
        raise HTTPException(
            status_code=400,
            detail="Only USER accounts can be blocked/unblocked from this action",
        )
    if (
        current_user.role == RoleEnum.REGIONAL_ADMIN
        and target_user.state != current_user.state
    ):
        raise HTTPException(status_code=403, detail="Cannot manage users outside your state")

    target_user.is_blocked = payload.blocked
    await db.commit()
    await db.refresh(target_user)

    status_text = "blocked" if payload.blocked else "unblocked"
    return BlockUserResponse(
        message=f"User {target_user.email} has been {status_text}",
        user=serialize_user(target_user),
    )
