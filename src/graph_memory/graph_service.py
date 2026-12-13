from neo4j import AsyncGraphDatabase
from datetime import datetime, timezone
import uuid
from typing import Optional

class GraphMemoryService:
    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        connection_timeout: float = 2.0,
    ):
        self._driver = AsyncGraphDatabase.driver(
            uri,
            auth=(user, password),
            connection_timeout=connection_timeout,
            connection_acquisition_timeout=connection_timeout,
            max_connection_pool_size=10,
        )

    async def close(self):
        await self._driver.close()

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #
    async def record_query_event(
        self,
        speaker_id: str,
        session_id: str,
        query_transcript: str,
        retrieved_chunk_ids: list[str],
        prior_query_id: Optional[str] = None,
    ) -> str:
        query_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        async with self._driver.session() as session:
            await session.run("""
                MERGE (sp:Speaker {speaker_id: $speaker_id})
                  ON CREATE SET sp.enrolled_at = $now

                MERGE (sess:Session {session_id: $session_id})
                  ON CREATE SET sess.started_at = $now, sess.speaker_id = $speaker_id

                MERGE (sp)-[:HAD_SESSION]->(sess)

                CREATE (q:Query {
                    query_id:   $query_id,
                    transcript: $transcript,
                    timestamp:  $now
                })
                MERGE (sess)-[:CONTAINS]->(q)
            """, speaker_id=speaker_id, session_id=session_id,
                 query_id=query_id, transcript=query_transcript, now=now)

            if retrieved_chunk_ids:
                await session.run("""
                    MATCH (q:Query {query_id: $query_id})
                    UNWIND $chunk_ids AS chunk_id
                        MERGE (d:Document {chunk_id: chunk_id})
                        MERGE (q)-[:RETRIEVED]->(d)
                """, query_id=query_id, chunk_ids=retrieved_chunk_ids)

            if prior_query_id:
                await session.run("""
                    MATCH (prev:Query {query_id: $prior_id})
                    MATCH (curr:Query {query_id: $curr_id})
                    MERGE (curr)-[:FOLLOWS]->(prev)
                """, prior_id=prior_query_id, curr_id=query_id)

            if len(retrieved_chunk_ids) > 1:
                await session.run("""
                    UNWIND $chunk_ids AS id1
                    UNWIND $chunk_ids AS id2
                    WITH id1, id2 WHERE id1 < id2
                    MATCH (d1:Document {chunk_id: id1})
                    MATCH (d2:Document {chunk_id: id2})
                    MERGE (d1)-[r:CO_RETRIEVED]-(d2)
                      ON CREATE SET r.count = 1
                      ON MATCH  SET r.count = r.count + 1
                """, chunk_ids=retrieved_chunk_ids)

        return query_id

    # ------------------------------------------------------------------ #
    # Read path
    # ------------------------------------------------------------------ #
    async def get_speaker_retrieval_history(
        self, speaker_id: str, days: int = 7, top_k: int = 5
    ) -> list[str]:
        async with self._driver.session() as session:
            result = await session.run("""
                MATCH (sp:Speaker {speaker_id: $speaker_id})
                      -[:HAD_SESSION]->(sess:Session)
                      -[:CONTAINS]->(q:Query)
                      -[:RETRIEVED]->(d:Document)
                WHERE sess.started_at >= datetime() - duration({days: $days})
                RETURN d.chunk_id AS chunk_id, count(*) AS freq
                ORDER BY freq DESC
                LIMIT $top_k
            """, speaker_id=speaker_id, days=days, top_k=top_k)
            return [record["chunk_id"] async for record in result]

    async def get_session_context_docs(
        self, current_query_id: str, hops: int = 3
    ) -> list[str]:
        async with self._driver.session() as session:
            result = await session.run(f"""
                MATCH (q:Query {{query_id: $qid}})-[:FOLLOWS*1..{hops}]->(prev:Query)
                      -[:RETRIEVED]->(d:Document)
                RETURN DISTINCT d.chunk_id AS chunk_id
            """, qid=current_query_id)
            return [record["chunk_id"] async for record in result]

    async def get_coretrieval_neighbors(
        self, chunk_ids: list[str], min_weight: int = 2, top_k: int = 5
    ) -> list[str]:
        async with self._driver.session() as session:
            result = await session.run("""
                MATCH (d:Document)-[r:CO_RETRIEVED]-(neighbor:Document)
                WHERE d.chunk_id IN $chunk_ids
                  AND NOT neighbor.chunk_id IN $chunk_ids
                  AND r.count >= $min_weight
                RETURN neighbor.chunk_id AS chunk_id, sum(r.count) AS total_weight
                ORDER BY total_weight DESC
                LIMIT $top_k
            """, chunk_ids=chunk_ids, min_weight=min_weight, top_k=top_k)
            return [record["chunk_id"] async for record in result]
        
    async def get_speaker_analytics(self, speaker_id: str) -> dict:
        query = """
        MATCH (sp:Speaker {speaker_id: $speaker_id})
        OPTIONAL MATCH (sp)-[:HAD_SESSION]->(s:Session)
        OPTIONAL MATCH (s)-[:CONTAINS]->(q:Query)
        OPTIONAL MATCH (q)-[:RETRIEVED]->(d:Document)
        
        WITH sp, count(DISTINCT s) as total_sessions, count(DISTINCT q) as total_queries, d
        WITH sp, total_sessions, total_queries, d, count(d) as doc_retrieval_count
        ORDER BY doc_retrieval_count DESC
        
        WITH sp, total_sessions, total_queries, collect({doc_id: d.chunk_id, count: doc_retrieval_count}) AS raw_docs
        
        RETURN {
            speaker_id: sp.speaker_id,
            total_sessions: total_sessions,
            total_queries_asked: total_queries,
            top_retrieved_documents: [doc IN raw_docs WHERE doc.doc_id IS NOT NULL][0..5]
        } AS analytics
        """
        async with self._driver.session() as session:
            result = await session.run(query, speaker_id=speaker_id)
            record = await result.single()
            if record and record["analytics"]:
                return record["analytics"]
            return {
                "speaker_id": speaker_id,
                "total_sessions": 0,
                "total_queries_asked": 0,
                "top_retrieved_documents": []
            }

    # ------------------------------------------------------------------ #
    # Privacy erasure path
    # ------------------------------------------------------------------ #
    async def delete_speaker_data(self, speaker_id: str) -> dict[str, int]:
        """Delete a speaker's sessions and queries, then the speaker node.

        Document nodes are shared knowledge-base records and are retained.
        """
        counters: dict[str, int] = {
            "nodes_deleted": 0,
            "relationships_deleted": 0,
        }
        statements = (
            """
            MATCH (sp:Speaker {speaker_id: $speaker_id})
                  -[:HAD_SESSION]->(:Session)
                  -[:CONTAINS]->(q:Query)
            DETACH DELETE q
            """,
            """
            MATCH (sp:Speaker {speaker_id: $speaker_id})
                  -[:HAD_SESSION]->(sess:Session)
            DETACH DELETE sess
            """,
            """
            MATCH (sp:Speaker {speaker_id: $speaker_id})
            DETACH DELETE sp
            """,
        )

        async with self._driver.session() as session:
            for statement in statements:
                result = await session.run(statement, speaker_id=speaker_id)
                summary = await result.consume()
                counters["nodes_deleted"] += summary.counters.nodes_deleted
                counters["relationships_deleted"] += (
                    summary.counters.relationships_deleted
                )

        return counters
