import asyncio
from app.db.qdrant import qdrant_client, COLLECTION_NAME, init_qdrant
from qdrant_client.models import Filter, FieldCondition, MatchValue
import traceback

async def test():
    try:
        await init_qdrant()
        print("Initialized Qdrant.")
        search_result = await qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="user_id",
                        match=MatchValue(value="1")
                    )
                ]
            ),
            limit=3
        )
        print("Search Success. Points count:", len(search_result.points))
    except Exception as e:
        print("Exception:", str(e))
        traceback.print_exc()

asyncio.run(test())
