import time
import re
import urllib.parse
from fastapi import FastAPI
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from jose import JWTError, jwt
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.security import ALGORITHM, SECRET_KEY
from app.core.config import settings
from app.db.qdrant import init_qdrant
from app.kafka_consumer import broker
from app.db.session import AsyncSessionLocal, engine
from app.db.llm_base import LLMAnalyticsBase
from app.db.llm_session import llm_analytics_engine
from app.models.llm_response_metric import LLMResponseMetric
from app.models.request_log import APIRequestLog
from app.models.user import Base

async def init_db():
    async with engine.begin() as conn:
        # This creates all tables defined in your models
        await conn.run_sync(Base.metadata.create_all)
        try:
            await conn.run_sync(ensure_api_request_log_llm_column)
        except Exception:
            # Keep startup resilient if schema mutation privileges are restricted.
            pass
    try:
        await ensure_llm_analytics_database_exists()
        async with llm_analytics_engine.begin() as llm_conn:
            # Dedicated tables for LLM-only analytics data.
            await llm_conn.run_sync(LLMAnalyticsBase.metadata.create_all)
    except Exception:
        # LLM analytics DB should not block core API startup.
        pass


def ensure_api_request_log_llm_column(sync_conn):
    table_name = APIRequestLog.__tablename__
    inspector = inspect(sync_conn)
    if table_name not in inspector.get_table_names():
        return

    existing_columns = {column["name"] for column in inspector.get_columns(table_name)}
    if "llm_response_time_ms" in existing_columns:
        return

    sync_conn.execute(
        text(f"ALTER TABLE {table_name} ADD COLUMN llm_response_time_ms FLOAT NULL")
    )


async def ensure_llm_analytics_database_exists():
    # If a full override URL is provided, assume database provisioning is handled externally.
    if settings.LLM_ANALYTICS_DATABASE_URL:
        return

    llm_db_name = settings.LLM_MYSQL_DB.strip()
    if not re.fullmatch(r"[A-Za-z0-9_]+", llm_db_name):
        return

    encoded_password = urllib.parse.quote_plus(settings.MYSQL_PASSWORD)
    server_url = (
        f"mysql+aiomysql://{settings.MYSQL_USER}:{encoded_password}"
        f"@{settings.MYSQL_HOST}:{settings.MYSQL_PORT}"
    )
    bootstrap_engine = create_async_engine(server_url, echo=True, future=True)
    try:
        async with bootstrap_engine.begin() as conn:
            await conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{llm_db_name}`"))
    finally:
        await bootstrap_engine.dispose()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup Events
    await init_qdrant()
    await init_db()
    await broker.connect()
    await broker.start()
    yield
    # Shutdown Events
    await broker.disconnect()

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan
)


def extract_user_id(request: Request):
    auth_header = request.headers.get("authorization", "")
    if not auth_header.lower().startswith("bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    if not token:
        return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        return str(user_id) if user_id is not None else None
    except JWTError:
        return None


@app.middleware("http")
async def log_api_requests(request: Request, call_next):
    started_at = time.perf_counter()
    response = None
    try:
        response = await call_next(request)
        return response
    finally:
        path = request.url.path
        if not (path.startswith("/api/") or path == "/health"):
            return

        duration_ms = (time.perf_counter() - started_at) * 1000
        route = request.scope.get("route")
        endpoint_pattern = getattr(route, "path", None) if route else None
        status_code = response.status_code if response is not None else 500
        llm_response_time_ms = getattr(request.state, "llm_response_time_ms", None)
        if not isinstance(llm_response_time_ms, (int, float)):
            llm_response_time_ms = None

        try:
            async with AsyncSessionLocal() as session:
                session.add(
                    APIRequestLog(
                        method=request.method.upper(),
                        endpoint_pattern=endpoint_pattern,
                        path=path,
                        full_url=str(request.url),
                        query_string=request.url.query or None,
                        status_code=status_code,
                        response_time_ms=round(duration_ms, 2),
                        llm_response_time_ms=round(float(llm_response_time_ms), 2) if llm_response_time_ms is not None else None,
                        user_id=extract_user_id(request),
                    )
                )
                await session.commit()
        except Exception:
            # Request logging must never block the primary API flow.
            pass

# CORS Middleware (GovAI Next.js Frontend connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.api.v1.api import api_router

@app.get("/health")
async def health_check():
    return {"status": "ok", "app": settings.PROJECT_NAME}

# Include API routers
app.include_router(api_router, prefix=settings.API_V1_STR)
