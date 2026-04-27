from sqlalchemy import Column, DateTime, Float, Integer, String
from sqlalchemy.sql import func

from app.db.llm_base import LLMAnalyticsBase


class LLMResponseMetric(LLMAnalyticsBase):
    __tablename__ = "llm_response_metrics"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(255), nullable=True, index=True)
    session_id = Column(Integer, nullable=True, index=True)
    request_path = Column(String(1024), nullable=False, index=True)
    llm_response_time_ms = Column(Float, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
