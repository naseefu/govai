from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings

llm_analytics_engine = create_async_engine(
    settings.RESOLVED_LLM_ANALYTICS_DATABASE_URL,
    echo=True,
    future=True,
)

AsyncLLMAnalyticsSessionLocal = async_sessionmaker(
    bind=llm_analytics_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_llm_analytics_db():
    async with AsyncLLMAnalyticsSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()
