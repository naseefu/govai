from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional, Any, Dict
from pydantic import BaseModel
from app.db.session import get_db
from app.models.document import Document
from app.core.security import get_current_user
from app.models.user import User
import os
from fastapi.responses import FileResponse

router = APIRouter()


class DocumentResponse(BaseModel):
    id: int
    doc_identifier: str
    status: str
    state: str
    created_at: str
    complex_data: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


@router.get("", response_model=List[DocumentResponse])
async def get_user_documents(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Fetch all documents for the authenticated user, including full JSON payload."""
    result = await db.execute(
        select(Document).where(Document.user_id == current_user.id).order_by(Document.created_at.desc())
    )
    docs = result.scalars().all()
    return [
        DocumentResponse(
            id=d.id,
            doc_identifier=d.doc_identifier,
            status=d.status.value if hasattr(d.status, 'value') else str(d.status),
            state=d.state or "",
            created_at=d.created_at.isoformat() if d.created_at else "",
            complex_data=d.complex_data
        )
        for d in docs
    ]


# --- NEW DOWNLOAD ROUTE ---
@router.get("/download/{filename}")
async def download_document(filename: str):
    """
    Serves the generated PDF file to the frontend.
    """
    # os.path.basename ensures no directory traversal attacks (e.g. passing "../../../etc/passwd")
    safe_filename = os.path.basename(filename)
    file_path = os.path.join("exports", safe_filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found or has expired.")

    return FileResponse(
        path=file_path,
        media_type='application/pdf',
        filename=safe_filename
    )