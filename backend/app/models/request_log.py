from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.sql import func

from app.db.base import Base


class APIRequestLog(Base):
    __tablename__ = "api_request_logs"

    id = Column(Integer, primary_key=True, index=True)
    method = Column(String(10), nullable=False, index=True)
    endpoint_pattern = Column(String(512), nullable=True, index=True)
    path = Column(String(1024), nullable=False, index=True)
    full_url = Column(Text, nullable=False)
    query_string = Column(Text, nullable=True)
    status_code = Column(Integer, nullable=False, index=True)
    response_time_ms = Column(Float, nullable=False)
    llm_response_time_ms = Column(Float, nullable=True)
    user_id = Column(String(255), nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
