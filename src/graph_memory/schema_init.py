CONSTRAINTS = [
    "CREATE CONSTRAINT speaker_id IF NOT EXISTS FOR (s:Speaker) REQUIRE s.speaker_id IS UNIQUE",
    "CREATE CONSTRAINT session_id IF NOT EXISTS FOR (s:Session) REQUIRE s.session_id IS UNIQUE",
    "CREATE CONSTRAINT query_id   IF NOT EXISTS FOR (q:Query)   REQUIRE q.query_id   IS UNIQUE",
    "CREATE CONSTRAINT doc_id     IF NOT EXISTS FOR (d:Document) REQUIRE d.chunk_id  IS UNIQUE",
]

INDEXES = [
    "CREATE INDEX speaker_enrolled IF NOT EXISTS FOR (s:Speaker) ON (s.enrolled_at)",
    "CREATE INDEX session_time     IF NOT EXISTS FOR (s:Session) ON (s.started_at)",
    "CREATE INDEX topic_label      IF NOT EXISTS FOR (t:Topic)   ON (t.label)",
]

def initialize_schema(driver):
    with driver.session() as session:
        for stmt in CONSTRAINTS + INDEXES:
            session.run(stmt)