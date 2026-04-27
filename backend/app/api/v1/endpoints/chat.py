from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from typing import Optional, List
from langchain_core.messages import HumanMessage, AIMessage
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.agents.workflow import gov_agent
from app.core.security import get_current_user
from app.db.llm_session import AsyncLLMAnalyticsSessionLocal
from app.db.session import get_db
from app.models.llm_response_metric import LLMResponseMetric
from app.models.user import User
from app.models.chat import ChatSession, ChatMessage, ChatSessionStatusEnum

router = APIRouter()


# --- Schemas ---
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[int] = None
    doc_filter: Optional[str] = None  # None = all docs, tracking_number = specific doc


class ChatResponse(BaseModel):
    session_id: int
    reply: str
    guardrails_passed: bool


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: str

    class Config:
        from_attributes = True


class SessionOut(BaseModel):
    id: int
    title: str
    doc_filter: Optional[str]
    updated_at: str
    messages: List[MessageOut] = []

    class Config:
        from_attributes = True


async def log_llm_response_metric(
    user_id: int,
    chat_session_id: int,
    request_path: str,
    llm_response_time_ms: float,
):
    try:
        async with AsyncLLMAnalyticsSessionLocal() as llm_db:
            llm_db.add(
                LLMResponseMetric(
                    user_id=str(user_id),
                    session_id=chat_session_id,
                    request_path=request_path,
                    llm_response_time_ms=round(float(llm_response_time_ms), 2),
                )
            )
            await llm_db.commit()
    except Exception:
        # Dedicated analytics logging should never block chat response flow.
        pass


# --- Endpoints ---

@router.get("/sessions", response_model=List[SessionOut])
async def get_sessions(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.user_id == current_user.id)
        .order_by(ChatSession.updated_at.desc())
        .limit(30)
    )
    sessions = result.scalars().all()
    return [
        SessionOut(
            id=s.id,
            title=s.title,
            doc_filter=s.doc_filter,
            updated_at=s.updated_at.isoformat() if s.updated_at else s.created_at.isoformat(),
            messages=[]
        ) for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=SessionOut)
async def get_session_messages(
    session_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    result = await db.execute(
        select(ChatSession)
        .options(selectinload(ChatSession.messages))
        .where(ChatSession.id == session_id, ChatSession.user_id == current_user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return SessionOut(
        id=session.id,
        title=session.title,
        doc_filter=session.doc_filter,
        updated_at=session.updated_at.isoformat() if session.updated_at else session.created_at.isoformat(),
        messages=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                created_at=m.created_at.isoformat()
            ) for m in session.messages
        ]
    )


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == current_user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    await db.delete(session)
    await db.commit()


@router.post("", response_model=ChatResponse)
async def chat_with_agent(
        request: ChatRequest,
        http_request: Request,
        db: AsyncSession = Depends(get_db),
        current_user: User = Depends(get_current_user)
):
    """
    Enterprise Chat Endpoint with session history and document filtering.
    """
    try:
        # 1. Get or create session
        session = None
        history_messages = []  # List to hold LangChain message objects

        if request.session_id:
            res = await db.execute(
                select(ChatSession).where(
                    ChatSession.id == request.session_id,
                    ChatSession.user_id == current_user.id
                )
            )
            session = res.scalar_one_or_none()

            # Fetch existing message history if session exists
            if session:
                msg_res = await db.execute(
                    select(ChatMessage)
                    .where(ChatMessage.session_id == session.id)
                    .order_by(ChatMessage.created_at.asc())
                )
                db_messages = msg_res.scalars().all()

                # Convert DB models to LangChain message models
                for m in db_messages:
                    if m.role == "user":
                        history_messages.append(HumanMessage(content=m.content))
                    elif m.role == "ai":
                        history_messages.append(AIMessage(content=m.content))

        if not session:
            # Auto-title: use first ~40 chars of message
            title = request.message[:40] + ("…" if len(request.message) > 40 else "")
            session = ChatSession(
                user_id=current_user.id,
                title=title,
                doc_filter=request.doc_filter
            )
            db.add(session)
            await db.flush()  # get session.id without full commit

        # 2. Append the NEW user message to the LangChain history array
        history_messages.append(HumanMessage(content=request.message))

        # Save current user message to DB
        user_msg = ChatMessage(session_id=session.id, role="user", content=request.message)
        db.add(user_msg)

        # 3. Run LangGraph agent with full history
        initial_state = {
            "messages": history_messages,  # Full conversation history passed here
            "user_id": str(current_user.id),
            "doc_filter": session.doc_filter,
            "pii_mapping": {},
            "guardrails_passed": True,
            "retrieved_context": "",
            "llm_response_time_ms": 0.0,
            "llm_invoked": False,
        }

        final_state = await gov_agent.ainvoke(initial_state)
        llm_response_time_ms = final_state.get("llm_response_time_ms")
        llm_invoked = bool(final_state.get("llm_invoked"))

        # The AI's reply is the last message in the updated state
        reply = final_state["messages"][-1].content

        # 4. Save AI message to DB
        ai_msg = ChatMessage(session_id=session.id, role="ai", content=reply)
        db.add(ai_msg)
        await db.commit()

        if llm_invoked and isinstance(llm_response_time_ms, (int, float)):
            rounded_llm_time = round(float(llm_response_time_ms), 2)
            http_request.state.llm_response_time_ms = rounded_llm_time
            await log_llm_response_metric(
                user_id=current_user.id,
                chat_session_id=session.id,
                request_path=str(http_request.url.path),
                llm_response_time_ms=rounded_llm_time,
            )

        return ChatResponse(
            session_id=session.id,
            reply=reply,
            guardrails_passed=final_state.get("guardrails_passed", True)
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
