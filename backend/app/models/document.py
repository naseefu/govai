import enum
from sqlalchemy import Column, Integer, String, Enum, DateTime, JSON, ForeignKey
from sqlalchemy.sql import func
from app.db.base import Base

class DocumentStatusEnum(str, enum.Enum):
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    PROCESSING = "PROCESSING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"

class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    doc_identifier = Column(String(100), unique=True, index=True, nullable=False) # Maps to tracking_number
    status = Column(Enum(DocumentStatusEnum), default=DocumentStatusEnum.PENDING_VERIFICATION)
    state = Column(String(100), nullable=False, default="Global") 
    complex_data = Column(JSON, nullable=True) # Accepting the entire JSON tree
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
