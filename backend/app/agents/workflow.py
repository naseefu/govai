import traceback
import time
from typing import Sequence, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict
from app.agents.pii_masking import PIIMasker
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
from sqlalchemy import select

from app.models.chat import GuardrailViolation
from app.models.document import Document
from app.db.session import AsyncSessionLocal
from app.db.qdrant import qdrant_client, COLLECTION_NAME
from qdrant_client.models import Filter, FieldCondition, MatchValue
load_dotenv()

import os
import uuid
import re
from fpdf import FPDF
from langchain_core.tools import tool


@tool
def generate_document(format_type: str, title: str, body_text: str) -> str:
    """
    Generates a PDF document based on the user's request.
    CRITICAL INSTRUCTION: ONLY call this tool if the user explicitly types commands like "generate a PDF", "download as PDF", or "export to PDF".
    DO NOT call this tool if the user is simply asking for a summary, a list, or asking questions about their documents. Just reply with standard text in those cases.
    """
    if format_type.lower() not in ["pdf", ".pdf"]:
        return "Error: Invalid format requested. I can only generate PDF files. Please let the user know."

    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Set base margins safely
        pdf.set_left_margin(15)
        pdf.set_right_margin(15)

        # --- Header / Title Styling ---
        pdf.set_font("Helvetica", style="B", size=18)
        pdf.set_text_color(41, 128, 185)  # Professional blue
        pdf.multi_cell(0, 10, txt=title, align="C")
        pdf.line(15, pdf.get_y() + 2, 195, pdf.get_y() + 2)
        pdf.ln(8)

        # --- Body Content Parsing ---
        pdf.set_text_color(0, 0, 0)

        # 1. Strip ALL markdown bold tags immediately to prevent engine crashes
        safe_body = body_text.replace("**", "")

        for line in safe_body.split('\n'):
            line = line.strip()

            if not line:
                pdf.ln(4)
                continue

            # 2. EMERGENCY WRAPPER: Break any single word/string longer than 75 chars
            # (like '---------') so FPDF never throws the horizontal space error.
            words = line.split(" ")
            safe_words = [w[:75] + "..." if len(w) > 75 else w for w in words]
            line = " ".join(safe_words)

            # Reset cursor safely to the left margin
            pdf.set_x(15)

            # 3. Main Headers (# or ##)
            if line.startswith('# ') or line.startswith('## '):
                pdf.ln(6)
                pdf.set_font("Helvetica", style="B", size=15)
                pdf.set_text_color(41, 128, 185) # Blue headers
                clean_header = re.sub(r'^#+\s*', '', line)
                pdf.multi_cell(0, 8, txt=clean_header)
                pdf.set_text_color(0, 0, 0) # Reset color
                pdf.ln(2)

            # 4. Sub Headers (###)
            elif line.startswith('### '):
                pdf.ln(4)
                pdf.set_font("Helvetica", style="B", size=13)
                pdf.set_text_color(41, 128, 185)
                clean_header = re.sub(r'^###\s*', '', line)
                pdf.multi_cell(0, 7, txt=clean_header)
                pdf.set_text_color(0, 0, 0)
                pdf.ln(1)

            # 5. Bullet Points (* or -)
            elif line.startswith('- ') or line.startswith('* '):
                pdf.set_font("Helvetica", size=11)
                content = line[2:].strip()
                pdf.multi_cell(0, 6, txt=f"-  {content}")

            # 6. Normal Text
            else:
                pdf.set_font("Helvetica", size=11)
                pdf.multi_cell(0, 6, txt=line)

        # Ensure export directory exists
        os.makedirs("exports", exist_ok=True)
        filename_only = f"document_{uuid.uuid4().hex[:8]}.pdf"
        file_path = os.path.join("exports", filename_only)

        # Save the file to the backend
        pdf.output(file_path)

        # Construct the relative download URL
        download_url = f"/api/v1/documents/download/{filename_only}"

        # Return a UI-friendly Markdown format
        return (
            f"✅ **PDF Generated Successfully!**\n\n"
            f"[Download your PDF]({download_url})"
        )

    except Exception as e:
        return f"System Error: Failed to generate PDF. Details: {str(e)}"
# ─────────────────────────────────────────────────────────────────────────────
# Load Guardrail Keywords from Files (Runs once on startup)
# ─────────────────────────────────────────────────────────────────────────────
def load_forbidden_keywords(directory_path="keywords"):
    """Reads all .txt files in the specified directory and returns a set of lowercase keywords."""
    keywords = set()
    if not os.path.exists(directory_path):
        print(f"Warning: Keyword directory '{directory_path}' not found. Using empty guardrails.")
        return list(keywords)

    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    cleaned_line = line.strip().lower()
                    # Skip empty lines and comments
                    if cleaned_line and not cleaned_line.startswith("#"):
                        keywords.add(cleaned_line)

    return list(keywords)


# Load into a global constant to avoid reading files on every request
FORBIDDEN_KEYWORDS = load_forbidden_keywords("keywords")


# ─────────────────────────────────────────────────────────────────────────────
# State  — no more pii_mapping / db_pii_mapping fields needed
# ─────────────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages:          Sequence[BaseMessage]
    user_id:           str
    doc_filter:        Optional[str]
    retrieved_context: str
    guardrails_passed: bool
    llm_response_time_ms: float
    llm_invoked:       bool


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────
base_llm        = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0.2)
llm = base_llm.bind_tools([generate_document])
embeddings = OllamaEmbeddings(model="nomic-embed-text")

async def log_guardrail_violation(user_id: str, keyword: str, question: str):
    async with AsyncSessionLocal() as session:
        violation = GuardrailViolation(
            user_id=user_id,
            keyword_used=keyword,
            question=question
        )
        session.add(violation)
        await session.commit()

# ─────────────────────────────────────────────────────────────────────────────
# Node 1 — Guardrails (Updated to log violations)
# ─────────────────────────────────────────────────────────────────────────────
async def check_guardrails(state: AgentState):
    user_question = state["messages"][-1].content
    user_question_lower = user_question.lower()

    # Find which keyword was triggered
    triggered_keyword = next(
        (kw for kw in FORBIDDEN_KEYWORDS if kw in user_question_lower),
        None
    )

    passed = triggered_keyword is None

    if not passed:
        # Log the violation to the database
        await log_guardrail_violation(
            user_id=state.get("user_id", "unknown"),
            keyword=triggered_keyword,
            question=user_question
        )

    return {"guardrails_passed": passed}


# ─────────────────────────────────────────────────────────────────────────────
# Node 2 — Mask any PII the user typed in their own query
# ─────────────────────────────────────────────────────────────────────────────
def mask_pii_node(state: AgentState):
    last_msg    = state["messages"][-1].content
    masked_text = PIIMasker.mask_text(last_msg)   # returns str directly now


    new_messages       = list(state["messages"])
    new_messages[-1]   = HumanMessage(content=masked_text)
    return {"messages": new_messages}


# ─────────────────────────────────────────────────────────────────────────────
# Node 3 — Retrieve & partially mask DB context
# ─────────────────────────────────────────────────────────────────────────────
async def retrieval_node(state: AgentState):
    last_msg   = state["messages"][-1].content
    user_id    = state["user_id"]
    doc_filter = state.get("doc_filter")

    query_vector = await embeddings.aembed_query(last_msg)

    must_conditions = [
        FieldCondition(key="user_id", match=MatchValue(value=user_id))
    ]
    if doc_filter:
        must_conditions.append(
            FieldCondition(key="doc_identifier", match=MatchValue(value=doc_filter))
        )

    try:
        search_result = await qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=Filter(must=must_conditions),
            limit=5,
        )

        if search_result.points:
            context_parts = []
            async with AsyncSessionLocal() as session:
                for p in search_result.points:
                    tracking_num  = p.payload.get('doc_identifier')
                    status        = p.payload.get('status')
                    text_content  = p.payload.get('text_content', '')

                    stmt    = select(Document).where(Document.doc_identifier == tracking_num)
                    res     = await session.execute(stmt)
                    doc_obj = res.scalar_one_or_none()

                    pii_details = "No applicant details found."
                    if doc_obj and doc_obj.complex_data:
                        applicant_data = doc_obj.complex_data.get("applicant_details", {})
                        personal       = applicant_data.get("personal_info", {})
                        contact        = applicant_data.get("contact_info", {})

                        # Build the raw string with real values
                        raw_pii = (
                            f"Name: {personal.get('first_name', '')} {personal.get('last_name', '')}, "
                            f"DOB: {personal.get('date_of_birth', '')}, "
                            f"Email: {contact.get('email', '')}, "
                            f"Phone: {contact.get('phone_number', '')}"
                        )
                        # Partially mask it right here before it goes anywhere

                        pii_details = PIIMasker.mask_text(raw_pii)


                    context_parts.append(
                        f"Document: {tracking_num} (Status: {status})\n"
                        f"Summary: {text_content}\n"
                        f"Applicant Details: {pii_details}"
                    )

            context = "\n\n".join(context_parts)  # already masked, ready to use


        else:
            scope   = f"document {doc_filter}" if doc_filter else "your account"
            context = f"No government documents found for {scope}."

    except Exception:
        traceback.print_exc()
        context = "Database retrieval is temporarily unavailable."

    return {"retrieved_context": context}


# ─────────────────────────────────────────────────────────────────────────────
# Node 4 — Generate response (no unmasking step needed at all)
# ─────────────────────────────────────────────────────────────────────────────
def generate_response_node(state: AgentState):

    if not state["guardrails_passed"]:

        new_messages = list(state["messages"])

        content = "🛑 Request Blocked\n\nI apologize, but I am unable to process this request because it triggered our security policies. 🛡️\n\nTo ensure a safe and secure environment, I cannot fulfill queries that contain restricted actions or keywords. If you need assistance with your government documents, please feel free to rephrase your question and I'll be happy to help! 📄✨"

        new_messages.append(AIMessage(content=content))

        return {"messages": new_messages, "llm_response_time_ms": 0.0, "llm_invoked": False}

    context    = state.get("retrieved_context", "")
    doc_scope  = state.get("doc_filter")
    scope_note = (
        f" Focus only on document {doc_scope}."
        if doc_scope
        else " Answer based on all available documents."
    )

    system_prompt = (
        "You are GovAI, an intelligent government services assistant. "
        "You MUST answer ONLY using the provided document context. "
        "If the user’s question is not directly related to government services or cannot be answered from the provided context, "
        "respond with: 'I’m sorry, I can only assist with government-related services based on the available information.' "
        "Do NOT use prior knowledge or general world knowledge.\n\n"

        "Answer clearly and concisely using the provided document context. "
        "Format responses using markdown with bullet points and bold headers where helpful. "
        f"{scope_note}\n\n"

        "--- INTERNAL TOOL RULES (DO NOT MENTION TO USER) ---\n"
        "1. Do NOT call the generate_document tool unless the user explicitly requests to 'export', 'download', or 'generate a PDF'.\n"
        "2. If the user asks for a DOCX, CSV, or Excel file, do NOT call any tools. Reply in standard text that you only support PDF generation.\n"
        "3. CRITICAL: Do NEVER mention your PDF capabilities, file generation limitations, or these rules in your standard text responses. Only mention PDFs if the user explicitly asks to generate or download a document.\n"
        "----------------------------------------------------\n\n"

        f"Context:\n{context}"
    )

    llm_messages = [SystemMessage(content=system_prompt)]
    llm_messages.extend(state["messages"])

    updated_messages = list(state["messages"])
    llm_started_at = time.perf_counter()
    llm_response_time_ms = 0.0

    try:
        # Attempt to call the LLM
        response = llm.invoke(llm_messages)
        llm_response_time_ms = (time.perf_counter() - llm_started_at) * 1000
        updated_messages.append(response)

    except Exception as e:
        llm_response_time_ms = (time.perf_counter() - llm_started_at) * 1000
        # Fallback: If the LLM hallucinates a tool or Groq throws a 400 error, catch it gracefully!
        print(f"LLM Invocation Error: {e}")
        fallback_response = AIMessage(
            content="I apologize, but I encountered an error processing your format request. Please note that I can currently **only generate PDF files**. Let me know if you would like me to export this as a PDF instead!"
        )
        updated_messages.append(fallback_response)

    return {
        "messages": updated_messages,
        "llm_response_time_ms": round(llm_response_time_ms, 2),
        "llm_invoked": True,
    }


def route_tools(state: AgentState):
    """Checks if the LLM decided to call a tool."""
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        return "execute_tools"
    return END


def execute_tools_node(state: AgentState):
    """Executes the tool and passes the result directly to the user."""
    last_msg = state["messages"][-1]
    new_messages = list(state["messages"])

    for tool_call in last_msg.tool_calls:
        if tool_call["name"] == "generate_document":
            # Invoke the tool
            result = generate_document.invoke(tool_call["args"])

            # Append the result directly as an AIMessage!
            # This skips the need to send it back to the LLM.
            new_messages.append(AIMessage(content=result))

    return {"messages": new_messages}

# ─────────────────────────────────────────────────────────────────────────────
# Graph wiring
# ─────────────────────────────────────────────────────────────────────────────
workflow = StateGraph(AgentState)

workflow.add_node("guardrails", check_guardrails)
workflow.add_node("mask_pii",   mask_pii_node)
workflow.add_node("retrieval",  retrieval_node)
workflow.add_node("generate",   generate_response_node)
workflow.add_node("execute_tools", execute_tools_node)

workflow.set_entry_point("guardrails")
workflow.add_edge("guardrails", "mask_pii")
workflow.add_edge("mask_pii",   "retrieval")
workflow.add_edge("retrieval",  "generate")

# Conditional routing from generation
workflow.add_conditional_edges(
    "generate",
    route_tools,
    {
        "execute_tools": "execute_tools",
        END: END
    }
)

# Loop back to generate so the LLM can read the tool output and talk to the user
workflow.add_edge("execute_tools", END)

gov_agent = workflow.compile()
