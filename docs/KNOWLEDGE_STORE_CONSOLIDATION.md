# Knowledge store consolidation

## Canonical storage

The canonical SQLite persistence layer is core.knowledge.store.KnowledgeStore.
Both database.db.Database and core.knowledge.knowledge_database.KnowledgeDatabase
are compatibility facades over the same store and default database path.

The canonical schema includes:
- sources: source metadata, unique by URL.
- source_reviews: topic-specific validation outcomes.
- evidences: evidence records linked to sources.
- research: research sessions.
- recommendations: recommendations linked to research sessions.

## Legacy migration

On initialization, old rows from the fuentes table are copied into sources
and source_reviews using idempotent inserts. The original fuentes table is
retained unchanged as a rollback/archive source. Existing sources, evidences,
research, and recommendations tables are preserved and extended only with
missing columns.

The migration runs in a SQLite write transaction. It does not delete legacy
rows, model files, or evidence. Duplicate source URLs are consolidated into one
canonical source record while their topic review is stored separately.

## Compatibility adapters

The old Database and KnowledgeDatabase methods remain available.
SourceManager and EvidenceCollector now persist their records instead of
keeping data only in process memory.

## Operational caution

Back up the SQLite database before first startup on a machine containing
valuable user data. The migration is designed to be idempotent and non-destructive,
but it should be exercised against a copy of the real database before production use.
