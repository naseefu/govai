import uuid
import httpx
from typing import Any, Dict
from faststream import FastStream
from faststream.kafka import KafkaBroker
from sqlalchemy import select
from qdrant_client.models import PointStruct

from app.core.config import settings
from app.db.qdrant import qdrant_client, COLLECTION_NAME
from app.db.session import AsyncSessionLocal
from app.models.document import Document, DocumentStatusEnum
from app.models.user import User

# Use the broker defined in your config
broker = KafkaBroker(settings.KAFKA_BROKER_URL)
kafka_app = FastStream(broker)

# Ollama Configuration
OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text"


@broker.subscriber("gov_document_updates")
async def handle_document_update(data: Dict[str, Any]):
    """
    FastStream automatically parses JSON bytes into a dict.
    By type-hinting 'data: dict', we avoid the Pydantic ValidationError.
    """
    print(f"RECEIVED MESSAGE PAYLOAD: {data}")

    try:
        # Extract metadata from the dictionary
        identifiers = data.get("identifiers", {})
        nat_id = identifiers.get("national_id_linked")
        tracking_num = identifiers.get("tracking_number")

        app_metadata = data.get("application_metadata", {})
        status_raw = app_metadata.get("current_status", "PROCESSING")

        async with AsyncSessionLocal() as session:
            # 1. Verify User Exists
            user_stmt = select(User).where(User.national_id_linked == nat_id)
            user_res = await session.execute(user_stmt)
            user = user_res.scalar_one_or_none()

            if not user:
                print(f"Skipping: User with National ID {nat_id} not found in database.")
                return

            # 2. Check if Document exists to Update or Create
            stmt = select(Document).where(Document.doc_identifier == tracking_num)
            result = await session.execute(stmt)
            doc = result.scalar_one_or_none()

            if not doc:
                print(f"Creating new document record for {tracking_num}")
                doc = Document(
                    user_id=user.id,
                    doc_identifier=tracking_num,
                    status=DocumentStatusEnum(status_raw),
                    state=user.state or "Global",
                    complex_data=data
                )
                session.add(doc)
            else:
                print(f"Updating existing document {tracking_num}")
                doc.status = DocumentStatusEnum(status_raw)
                doc.complex_data = data

            await session.commit()
            await session.refresh(doc)

        # 3. Prepare Text for Vector Embedding
        workflow = data.get("workflow", {})
        next_steps = data.get("next_steps", [])

        nl_text = (
            f"search_document: Document {tracking_num} for user {nat_id} is at Stage {workflow.get('current_stage')}. "
            f"Target complete by {workflow.get('estimated_completion_date')}. "
        )

        print(nl_text)

        if next_steps:
            steps_desc = ", ".join([f"{s.get('action_required')} by {s.get('deadline')}" for s in next_steps])
            nl_text += f"Next Actions Required: {steps_desc}."

        # 4. Generate Embedding via Ollama
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    OLLAMA_URL,
                    json={"model": EMBEDDING_MODEL, "prompt": nl_text},
                    timeout=30.0
                )
                response.raise_for_status()
                vector = response.json().get("embedding")
        except Exception as ollama_err:
            print(f"Ollama Connection Error: {ollama_err}. Ensure Ollama is running and '{EMBEDDING_MODEL}' is pulled.")
            return

        if vector:
            doc_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, tracking_num))
            await qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=doc_uuid,
                        vector=vector,
                        payload={
                            "user_id": str(user.id),
                            "doc_identifier": tracking_num,
                            "status": status_raw,
                            "text_content": nl_text
                        }
                    )
                ]
            )
            print(f"✅ Successfully processed Kafka message and updated Qdrant for {tracking_num}")

    except Exception as e:
        # Catching-all to prevent the worker from crashing on a single bad message
        print(f"❌ Error handling Kafka message: {str(e)}")