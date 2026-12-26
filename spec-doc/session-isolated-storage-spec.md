# Technical Specification: Session-Isolated Document & Embedding Storage (RAG Architecture)

**Scope:** Session isolation, Amazon S3 document storage, Pinecone vector namespace management, and automated/explicit cleanup for the Python + FastAPI RAG backend.  
**Requirement Labels:** Throughout this document, **`[MANDATORY]`** denotes MVP/release-blocking requirements; **`[OPTIONAL]`** denotes recommended production enhancements.

---

## 1. Problem Statement and Objectives

### 1.1 Problem Statement
In a multi-user RAG application where users upload documents for ad-hoc Q&A, sharing a flat S3 prefix or a single Pinecone namespace risks cross-user data leakage, stale context pollution across sessions, and unbounded storage/vector costs from abandoned uploads. Relying on client-supplied session identifiers without server-side ownership binding allows unauthorized access (IDOR) to other users' documents and embeddings.

### 1.2 Objectives
- **Strict Tenant & Session Isolation `[MANDATORY]`:** Bind every upload session to an authenticated `user_id` and isolate its raw files (S3 prefix) and vector embeddings (Pinecone namespace).
- **Zero Trust in Client Session IDs `[MANDATORY]`:** Mint session UUIDs exclusively on the backend and validate ownership, status, and expiration on every request.
- **Deterministic Lifecycle & Cleanup `[MANDATORY]`:** Support immediate user-initiated termination (*End Session*) and automatic 30-minute inactivity expiration via an idempotent background worker.
- **Resilience to Partial Failures `[MANDATORY]`:** Guarantee complete deletion of S3 object versions and Pinecone namespaces with retry, verification, and audit logging.

---

## 2. System Architecture and Workflow

### 2.1 High-Level Architecture

```mermaid
flowchart LR
    Client["Client / Frontend"] -->|"HTTPS + Auth Token + X-Session-ID"| API["FastAPI Backend"]
    
    subgraph Core["FastAPI Application Layer"]
        Auth["Auth & Session Guard Middleware"]
        Ingest["Ingestion Pipeline (Parse -> Chunk -> Embed)"]
        Retrieve["Retrieval & LLM Orchestrator"]
        CleanupAPI["Session Termination Endpoint"]
    end

    API --> Auth
    Auth --> Ingest
    Auth --> Retrieve
    Auth --> CleanupAPI

    subgraph Data["State & Storage Layer"]
        MetaDB[("Session Metadata Store (PostgreSQL / DynamoDB)")]
        S3[("Amazon S3 (sessions/{session_id}/...)")]
        Pinecone[("Pinecone Index (namespace: sess_{session_id})")]
    end

    Auth <-->|"Validate Ownership & TTL"| MetaDB
    Ingest -->|"PutObject"| S3
    Ingest -->|"Upsert Vectors"| Pinecone
    Retrieve -->|"Query (namespace-scoped)"| Pinecone
    Retrieve -.->|"Optional Presigned/Stream Read"| S3

    Worker["Scheduled Cleanup Worker (APScheduler / EventBridge)"] -->|"Poll Expired / Failed"| MetaDB
    Worker -->|"DeleteObjectVersions"| S3
    Worker -->|"Delete Namespace + Verify"| Pinecone
    CleanupAPI -->|"Mark CLEANING_UP & Trigger Async/Sync"| Worker
```

### 2.2 Session State Machine

```mermaid
stateDiagram-v2
    [*] --> ACTIVE: POST /sessions (Server mints UUIDv4)
    ACTIVE --> ACTIVE: Upload / Query (Sliding TTL +30m)
    ACTIVE --> CLEANING_UP: DELETE /sessions/{id} (End Session)
    ACTIVE --> EXPIRED: Inactivity > 30m (Worker / Lazy Check)
    EXPIRED --> CLEANING_UP: Worker claims lock (atomic update)
    CLEANING_UP --> CLEANED_UP: S3 + Pinecone verified empty
    CLEANING_UP --> CLEANUP_FAILED: Retries exhausted
    CLEANUP_FAILED --> CLEANING_UP: Manual / Scheduled retry
    CLEANED_UP --> [*]
```

---

## 3. S3 Bucket Structure and Configuration

### 3.1 Key Prefix Hierarchy `[MANDATORY]`
Use a deterministic session-rooted prefix so all session artifacts can be listed, audited, and purged with a single prefix query:

```text
s3://<APP_S3_BUCKET>/
└── sessions/
    └── {session_id}/                      # UUIDv4 minted by backend
        ├── documents/
        │   └── {document_id}/             # UUIDv4 per uploaded file
        │       └── {sanitized_filename}   # e.g., contract_v2.pdf
        └── parsed/                        # [OPTIONAL] Intermediate extracted text/JSON
            └── {document_id}.json
```

> **Filename Sanitization `[MANDATORY]`:** Strip path separators (`/`, `\`, `..`), null bytes, and non-printable characters; enforce max length (e.g., 128 chars) while storing the original display name in S3 object metadata / Session Metadata Store.

### 3.2 Bucket Configuration

| Setting | Requirement | Configuration |
| :--- | :--- | :--- |
| **Public Access** | `[MANDATORY]` | Block all public access (`BlockPublicAcls`, `IgnorePublicAcls`, `BlockPublicPolicy`, `RestrictPublicBuckets` = `true`). |
| **Encryption** | `[MANDATORY]` | Default SSE-S3 (`AES256`) or SSE-KMS (`aws:kms`) with Bucket Key enabled. |
| **Versioning** | `[MANDATORY]` | Supported & handled explicitly in cleanup (if enabled, delete all `Versions` and `DeleteMarkers`). |
| **TLS Enforcement** | `[MANDATORY]` | Bucket policy denying `s3:*` when `aws:SecureTransport` is `false`. |
| **Object Metadata** | `[MANDATORY]` | Tag/metadata on upload: `session_id`, `user_id`, `document_id`. |
| **S3 Lifecycle Rule** | `[OPTIONAL]` | Fail-safe rule on prefix `sessions/`: expire current + noncurrent versions and abort incomplete multipart uploads after **1 day** (safety net if worker/DB fails). |

---

## 4. Pinecone Index and Namespace Configuration

### 4.1 Index Specification
- **Index Mode `[MANDATORY]`:** Pinecone Serverless Index (supports arbitrary dynamic namespaces without pod-level namespace caps; if using legacy Pod-based indexes, monitor namespace quota limits).
- **Metric & Dimensions `[MANDATORY]`:** Match active Embedding Model (e.g., `cosine`, `1536` dimensions for `text-embedding-3-small`).
- **Namespace Naming `[MANDATORY]`:** `sess_{session_id}` (e.g., `sess_550e8400-e29b-41d4-a716-446655440000`). Deterministic 1:1 mapping from server-verified `session_id`.

### 4.2 Vector Record & Metadata Schema `[MANDATORY]`

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000:doc_9b1deb4d:00042",
  "values": [0.0123, -0.0456, "..."],
  "metadata": {
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "user_id": "usr_8f31a2c0",
    "document_id": "doc_9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
    "filename": "architecture_overview.pdf",
    "s3_key": "sessions/550e8400-e29b-41d4-a716-446655440000/documents/doc_9b1deb4d/architecture_overview.pdf",
    "chunk_index": 42,
    "page_number": 7,
    "text": "Extracted chunk text used for LLM context...",
    "created_at": "2026-12-26T05:30:00Z"
  }
}
```

### 4.3 Namespace Isolation & Deletion Rules
- **Query Scoping `[MANDATORY]`:** Every Pinecone `.query()` call MUST specify `namespace=f"sess_{session_id}"` AND include a defense-in-depth metadata filter `{"session_id": {"$eq": session_id}, "user_id": {"$eq": user_id}}`.
- **Upsert Batching `[MANDATORY]`:** Batch upserts (e.g., 100 vectors/batch) with bounded payload size (< 2 MB/request).
- **Deletion `[MANDATORY]`:** Use `index.delete(delete_all=True, namespace=f"sess_{session_id}")`. Treat HTTP `404` / namespace-not-found as already clean (idempotent success).
- **Verification `[MANDATORY]`:** Poll `index.describe_index_stats()` and confirm `namespaces.get(f"sess_{session_id}", {}).get("vector_count", 0) == 0` (accounting for brief eventual consistency).

---

## 5. Session Metadata Schema

> **Storage Choice `[MANDATORY]`:** Store session state in a durable, queryable datastore (PostgreSQL or DynamoDB) rather than volatile-only in-memory cache/Redis without persistence, so server restarts never orphan S3/Pinecone resources. (`[OPTIONAL]` Cache active session lookups in Redis with TTL invalidation.)

### 5.1 `sessions` Table / Collection Schema

| Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `session_id` | `UUID` (PK) | Server-generated UUIDv4. Never client-supplied on creation. |
| `user_id` | `VARCHAR(128)` (Indexed) | Authenticated owner ID extracted from verified JWT/auth principal. |
| `status` | `ENUM` | `ACTIVE`, `EXPIRED`, `CLEANING_UP`, `CLEANED_UP`, `CLEANUP_FAILED`. |
| `s3_prefix` | `VARCHAR(255)` | `sessions/{session_id}/` |
| `pinecone_namespace` | `VARCHAR(128)` | `sess_{session_id}` |
| `created_at` | `TIMESTAMPTZ` | UTC creation timestamp. |
| `last_activity_at` | `TIMESTAMPTZ` | Updated on validated session requests (upload, query, list, heartbeat). |
| `expires_at` | `TIMESTAMPTZ` (Indexed) | `last_activity_at + INTERVAL '30 minutes'`. |
| `ended_at` | `TIMESTAMPTZ` (Nullable) | Set when user calls End Session or expiration triggers. |
| `s3_cleaned_at` | `TIMESTAMPTZ` (Nullable) | Timestamp when S3 prefix verified empty (supports partial-failure recovery). |
| `pinecone_cleaned_at` | `TIMESTAMPTZ` (Nullable) | Timestamp when Pinecone namespace verified empty. |
| `cleanup_attempts` | `INTEGER` | Default `0`. Incremented per cleanup run. |
| `cleanup_locked_until` | `TIMESTAMPTZ` (Nullable) | Lease timestamp preventing concurrent workers from colliding. |
| `last_cleanup_error` | `TEXT` (Nullable) | Sanitized error message from most recent failed attempt. |

### 5.2 `session_documents` Table `[MANDATORY]`
Tracks individual files within a session for listing, ingestion status, and auditing without expensive S3 `ListObjectsV2` scans on every UI refresh.

| Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `document_id` | `UUID` (PK) | Server-generated UUIDv4. |
| `session_id` | `UUID` (FK -> `sessions`) | Cascade/indexed on `session_id`. |
| `user_id` | `VARCHAR(128)` | Denormalized owner ID for ownership checks. |
| `filename` | `VARCHAR(255)` | Original filename (display only). |
| `s3_key` | `VARCHAR(512)` | Full object key (`sessions/{session_id}/documents/{document_id}/{sanitized}`). |
| `content_type` | `VARCHAR(128)` | Validated MIME type (e.g., `application/pdf`). |
| `size_bytes` | `BIGINT` | File size in bytes. |
| `chunk_count` | `INTEGER` | Number of vectors upserted to Pinecone. |
| `ingestion_status` | `ENUM` | `UPLOADING`, `PROCESSING`, `READY`, `FAILED`. |
| `created_at` | `TIMESTAMPTZ` | UTC upload timestamp. |

### 5.3 Example JSON Record (`sessions`)
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "user_id": "usr_8f31a2c0",
  "status": "ACTIVE",
  "s3_prefix": "sessions/550e8400-e29b-41d4-a716-446655440000/",
  "pinecone_namespace": "sess_550e8400-e29b-41d4-a716-446655440000",
  "created_at": "2026-12-26T05:30:00Z",
  "last_activity_at": "2026-12-26T05:42:15Z",
  "expires_at": "2026-12-26T06:12:15Z",
  "ended_at": null,
  "s3_cleaned_at": null,
  "pinecone_cleaned_at": null,
  "cleanup_attempts": 0,
  "cleanup_locked_until": null,
  "last_cleanup_error": null
}
```

---

## 6. API Endpoint Specifications

All endpoints require `Authorization: Bearer <JWT>` (`[MANDATORY]`). `user_id` is extracted exclusively from the verified token—never from request body/query/headers.

| Method & Path | Purpose | Mandatory |
| :--- | :--- | :--- |
| `POST /api/v1/sessions` | Create a new session (server mints `session_id`). | `[MANDATORY]` |
| `GET /api/v1/sessions/{session_id}` | Get session status & TTL metadata. | `[MANDATORY]` |
| `POST /api/v1/sessions/{session_id}/documents` | Upload document, store in S3, chunk, embed, upsert to Pinecone. | `[MANDATORY]` |
| `GET /api/v1/sessions/{session_id}/documents` | List active session documents. | `[MANDATORY]` |
| `GET /api/v1/sessions/{session_id}/documents/{document_id}` | Retrieve document metadata or short-lived download URL. | `[MANDATORY]` |
| `POST /api/v1/sessions/{session_id}/query` | Run session-scoped RAG retrieval & LLM generation. | `[MANDATORY]` |
| `DELETE /api/v1/sessions/{session_id}` | Explicit *End Session* (terminate + purge S3 & Pinecone). | `[MANDATORY]` |
| `POST /api/v1/sessions/{session_id}/heartbeat` | Extend sliding TTL without uploading/querying. | `[OPTIONAL]` |

### 6.1 Key API Contracts

#### Create Session — `POST /api/v1/sessions`
- **Response `201 Created`:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "ACTIVE",
  "created_at": "2026-12-26T05:30:00Z",
  "expires_at": "2026-12-26T06:00:00Z",
  "ttl_seconds": 1800
}
```

#### Upload Document — `POST /api/v1/sessions/{session_id}/documents`
- **Request:** `multipart/form-data` (`file`: binary)
- **Response `201 Created` (or `202 Accepted` if async ingestion `[OPTIONAL]`):**
```json
{
  "document_id": "doc_9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "architecture_overview.pdf",
  "size_bytes": 482910,
  "chunk_count": 48,
  "ingestion_status": "READY",
  "expires_at": "2026-12-26T06:12:15Z"
}
```

#### List Documents — `GET /api/v1/sessions/{session_id}/documents`
- **Response `200 OK`:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "documents": [
    {
      "document_id": "doc_9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
      "filename": "architecture_overview.pdf",
      "size_bytes": 482910,
      "chunk_count": 48,
      "ingestion_status": "READY",
      "created_at": "2026-12-26T05:32:10Z"
    }
  ]
}
```

#### Retrieve Document — `GET /api/v1/sessions/{session_id}/documents/{document_id}`
- **Behavior `[MANDATORY]`:** Validates session ownership (`session.user_id == auth.user_id` and `ACTIVE`) and verifies `document_id` belongs to `session_id`, then streams file bytes from S3 (or returns a short-lived `60s` presigned GET URL with `ResponseContentDisposition=attachment`).

#### Query Session — `POST /api/v1/sessions/{session_id}/query`
- **Request:**
```json
{
  "query": "What are the encryption requirements for S3?",
  "top_k": 5
}
```
- **Response `200 OK`:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "answer": "S3 buckets require default SSE-S3 or SSE-KMS encryption with TLS enforced...",
  "citations": [
    {
      "document_id": "doc_9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
      "filename": "architecture_overview.pdf",
      "chunk_index": 42,
      "score": 0.892
    }
  ],
  "expires_at": "2026-12-26T06:15:00Z"
}
```

#### End Session — `DELETE /api/v1/sessions/{session_id}`
- **Response `200 OK` (synchronous cleanup) or `202 Accepted` (async worker handoff):**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "CLEANED_UP",
  "s3_cleaned": true,
  "pinecone_cleaned": true
}
```

---

## 7. Document Upload and Embedding Storage Workflow

### 7.1 Step-by-Step Flow `[MANDATORY]`
1. **Authenticate & Validate Session:** Extract `user_id` from JWT; fetch `session` by `session_id`; reject if missing (`404`), `user_id` mismatch (`403` or `404`), expired, or non-`ACTIVE` (`410 Gone` / `409 Conflict`).
2. **Validate File:** Check allowed extensions/MIME types (magic bytes + Content-Type), enforce max file size (e.g., 25 MB) and per-session document/storage quota, sanitize filename.
3. **Mint Document ID & S3 Key:** Generate `document_id = uuid4()`, construct `s3_key = f"sessions/{session_id}/documents/{document_id}/{sanitized_filename}"`.
4. **Persist Initial Record & Upload to S3:** Insert `session_documents` row (`PROCESSING`), upload object to S3 with `Metadata={"session_id": str(session_id), "user_id": user_id, "document_id": str(document_id)}`.
5. **Parse, Chunk & Embed:** Parse document -> split into chunks -> generate embeddings in batches.
6. **Upsert to Pinecone:** Upsert vectors into `namespace=f"sess_{session_id}"` with full metadata (`session_id`, `user_id`, `document_id`, `s3_key`, `chunk_index`, `text`).
7. **Finalize & Extend TTL:** Re-verify session was not terminated mid-upload; if terminated during step 5–6, trigger cleanup compensation for newly written artifacts. Otherwise mark document `READY` and slide `last_activity_at = now`, `expires_at = now + 30m`.

### 7.2 Pseudocode: Ingestion Handler
```python
def upload_and_index_document(auth_user, session_id, file):
    session = validate_active_session(session_id, auth_user.id)
    validate_file(file)  # size, MIME/magic bytes, session quota

    document_id = uuid4()
    safe_name = sanitize_filename(file.filename)
    s3_key = f"sessions/{session.session_id}/documents/{document_id}/{safe_name}"

    db.insert_document(document_id, session.session_id, auth_user.id, safe_name, s3_key, status="PROCESSING")

    try:
        s3.put_object(
            Bucket=ENV.S3_BUCKET,
            Key=s3_key,
            Body=file.stream,
            ContentType=file.content_type,
            Metadata={"session_id": str(session.session_id), "user_id": auth_user.id, "document_id": str(document_id)},
        )

        chunks = parse_and_chunk(file, document_id)
        vectors = build_pinecone_vectors(chunks, embeddings=embed_batches(chunks), session=session, document_id=document_id, s3_key=s3_key)

        for batch in chunked(vectors, size=100):
            pinecone_index.upsert(vectors=batch, namespace=session.pinecone_namespace)

        # Guard against race condition where user clicked End Session during embedding
        if not db.touch_session_if_active(session.session_id, ttl_minutes=30):
            cleanup_session_resources(session)
            raise SessionTerminatedError("Session ended during upload")

        db.mark_document_ready(document_id, chunk_count=len(vectors))
        return document_id
    except Exception:
        db.mark_document_failed(document_id)
        raise
```

---

## 8. Session-Based Retrieval Workflow

### 8.1 Step-by-Step Flow `[MANDATORY]`
1. **Validate Ownership & Active TTL:** Verify `session.user_id == auth_user.id`, `session.status == ACTIVE`, and `now < session.expires_at`.
2. **Slide Expiration Window:** Atomically update `last_activity_at = now` and `expires_at = now + 30 minutes`.
3. **Embed Query:** Compute query vector using the same embedding model used at ingestion.
4. **Namespace-Scoped Vector Search:** Query Pinecone strictly in `namespace=f"sess_{session_id}"` with metadata filter `{"session_id": {"$eq": str(session_id)}, "user_id": {"$eq": auth_user.id}}`.
5. **Generate LLM Response:** Assemble prompt using retrieved chunk texts; return answer + source citations (`document_id`, `filename`, `chunk_index`, `score`).

### 8.2 Pseudocode: Retrieval Handler
```python
def query_session(auth_user, session_id, query_text, top_k=5):
    session = validate_active_session(session_id, auth_user.id)
    db.touch_session_if_active(session.session_id, ttl_minutes=30)

    query_embedding = embed_text(query_text)
    results = pinecone_index.query(
        namespace=session.pinecone_namespace,
        vector=query_embedding,
        top_k=min(top_k, 20),
        include_metadata=True,
        filter={
            "session_id": {"$eq": str(session.session_id)},
            "user_id": {"$eq": auth_user.id},
        },
    )

    context_chunks = [match.metadata["text"] for match in results.matches]
    answer = llm_generate(query_text, context_chunks)
    return format_rag_response(session.session_id, answer, results.matches)
```

---

## 9. Session Expiration and Cleanup Workflow

### 9.1 Trigger Mechanisms `[MANDATORY]`
1. **Explicit Termination (*End Session*):** `DELETE /api/v1/sessions/{session_id}` atomically transitions `ACTIVE -> CLEANING_UP`, sets `ended_at = now`, and executes cleanup (synchronously for fast UX, or queues immediate background task if large).
2. **Automatic 30-Minute Inactivity Expiration:**
   - **Scheduled Worker `[MANDATORY]`:** Runs every **1–5 minutes** (e.g., APScheduler / Celery Beat / EventBridge + Lambda). Queries sessions where:
     - `(status = 'ACTIVE' AND expires_at <= now)` OR
     - `(status = 'EXPIRED')` OR
     - `(status = 'CLEANUP_FAILED' AND cleanup_attempts < MAX_ATTEMPTS)` OR
     - `(status = 'CLEANING_UP' AND cleanup_locked_until < now)` (stale worker lock recovery).
   - **Lazy Expiration Check `[OPTIONAL]`:** Any API request hitting an `ACTIVE` session with `expires_at <= now` marks it `EXPIRED` and returns `410 Gone` immediately.

### 9.2 Idempotent Deletion, Retries & Verification `[MANDATORY]`
- **Atomic Lock Acquisition:** Worker claims a session via `UPDATE sessions SET status='CLEANING_UP', cleanup_locked_until=now+5m, cleanup_attempts=cleanup_attempts+1 WHERE session_id=:id AND (cleanup_locked_until IS NULL OR cleanup_locked_until < now)`.
- **Step A — S3 Complete Purge (Version-Aware):**
  - Skip if `s3_cleaned_at IS NOT NULL` (partial failure optimization).
  - Paginate `s3.list_object_versions(Bucket=..., Prefix=f"sessions/{session_id}/")`.
  - Collect all `Versions` (`Key`, `VersionId`) and `DeleteMarkers` (`Key`, `VersionId`).
  - Batch `s3.delete_objects(..., Delete={"Objects": batch, "Quiet": False})` in chunks of **1,000**; check `Errors` array in response (S3 can return HTTP `200` with partial per-key errors).
  - Verify `list_object_versions` returns 0 remaining versions/markers; also abort any `list_multipart_uploads` under the prefix.
  - Set `s3_cleaned_at = now`.
- **Step B — Pinecone Namespace Purge:**
  - Skip if `pinecone_cleaned_at IS NOT NULL`.
  - Call `index.delete(delete_all=True, namespace=f"sess_{session_id}")` (catch `NotFoundException` as success).
  - Verify via `describe_index_stats()` (with brief backoff polling up to e.g. 10s for eventual consistency) that vector count in `sess_{session_id}` is `0`.
  - Set `pinecone_cleaned_at = now`.
- **Retry Policy:** Exponential backoff with jitter (e.g., `2s`, `4s`, `8s`, `16s`) for transient AWS/Pinecone `429`/`5xx` errors inside a job, and up to `MAX_ATTEMPTS = 5` across worker runs before transitioning to `CLEANUP_FAILED` and emitting a high-severity alert.

### 9.3 Pseudocode: Cleanup Worker
```python
def execute_session_cleanup(session_id):
    session = db.claim_cleanup_lease(session_id, lease_seconds=300)
    if not session:
        return  # Already claimed or cleaned up

    try:
        if session.s3_cleaned_at is None:
            purge_s3_prefix_with_versions(ENV.S3_BUCKET, session.s3_prefix)
            verify_s3_prefix_empty(ENV.S3_BUCKET, session.s3_prefix)
            db.mark_s3_cleaned(session.session_id)

        if session.pinecone_cleaned_at is None:
            purge_pinecone_namespace(session.pinecone_namespace)
            verify_pinecone_namespace_empty(session.pinecone_namespace)
            db.mark_pinecone_cleaned(session.session_id)

        db.mark_session_cleaned_up(session.session_id)
        logger.info("session_cleanup_completed", session_id=str(session.session_id), user_id=session.user_id)

    except Exception as exc:
        logger.error("session_cleanup_failed", session_id=str(session.session_id), attempt=session.cleanup_attempts, error=str(exc))
        if session.cleanup_attempts >= ENV.MAX_CLEANUP_ATTEMPTS:
            db.mark_cleanup_failed(session.session_id, error=str(exc))
            alert_ops(session.session_id, exc)
        else:
            db.release_cleanup_lease(session.session_id, error=str(exc))


def purge_s3_prefix_with_versions(bucket, prefix):
    paginator = s3.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        objects = [
            {"Key": item["Key"], "VersionId": item["VersionId"]}
            for item in (page.get("Versions", []) + page.get("DeleteMarkers", []))
        ]
        for batch in chunked(objects, 1000):
            resp = retry_with_backoff(lambda: s3.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": False}))
            if resp.get("Errors"):
                raise PartialS3DeletionError(resp["Errors"])
```

---

## 10. Security and Error Handling

### 10.1 Security Controls

| Threat / Risk | Mandatory Mitigation |
| :--- | :--- |
| **Client-Forged / Manipulated `session_id`** `[MANDATORY]` | Server exclusively mints `session_id` on `POST /sessions`. Frontend-supplied `session_id` is treated purely as an untrusted lookup key and must pass DB lookup + `session.user_id == auth_user.id` + `status == ACTIVE` + `expires_at > now`. |
| **Cross-User Access (IDOR)** `[MANDATORY]` | Return `403 Forbidden` or uniform `404 Not Found` (recommended to prevent session UUID enumeration) when `session.user_id != auth_user.id`. Never accept `s3_key` or `pinecone_namespace` from the client. |
| **Upload Abuse / Zip Bombs** `[MANDATORY]` | Enforce per-file size limit, strict MIME/magic-byte allowlist, max files per session, and server-side filename sanitization. |
| **Stale Presigned URLs** `[MANDATORY]` | If presigned S3 URLs are returned, keep TTL <= `60s` and check session ownership before signing. Prefer streaming via FastAPI if strict instant revocation after *End Session* is required. |
| **Prompt Injection / Data Leakage in Logs** `[MANDATORY]` | Log `session_id`, `user_id`, `document_id`, counts, and latencies—never log raw document contents, embeddings, or JWTs. |
| **Cryptographic Session Binding** `[OPTIONAL]` | Issue an HMAC-signed or HttpOnly session token bound to `(session_id, user_id)` in addition to JWT validation. |

### 10.2 Standardized Error Responses

| HTTP Status | Error Code | Condition |
| :--- | :--- | :--- |
| `401 Unauthorized` | `AUTH_INVALID` | Missing or invalid bearer token. |
| `404 Not Found` | `SESSION_NOT_FOUND` | `session_id` does not exist or belongs to a different `user_id`. |
| `410 Gone` | `SESSION_EXPIRED` | Session expired (> 30m idle) or explicitly ended (`CLEANING_UP` / `CLEANED_UP`). |
| `413 Payload Too Large` | `FILE_TOO_LARGE` | File exceeds max size or session quota. |
| `415 Unsupported Media Type` | `UNSUPPORTED_FILE_TYPE` | Disallowed MIME type / magic bytes. |
| `502 / 503` | `UPSTREAM_STORAGE_ERROR` | Transient S3 or Pinecone outage after retries. |

---

## 11. Environment Variables and IAM Permissions

### 11.1 Environment Variables `[MANDATORY]`

| Variable | Example / Default | Description |
| :--- | :--- | :--- |
| `AWS_REGION` | `us-east-1` | Region of S3 bucket. |
| `S3_BUCKET_NAME` | `atlas-rag-sessions-prod` | Dedicated session document bucket. |
| `PINECONE_API_KEY` | `<secret>` | Pinecone project API key (via Secrets Manager). |
| `PINECONE_INDEX_NAME` | `atlas-rag-embeddings` | Target Pinecone index. |
| `SESSION_TTL_MINUTES` | `30` | Sliding inactivity expiration window. |
| `CLEANUP_INTERVAL_SECONDS` | `120` | Scheduled worker poll interval. |
| `CLEANUP_MAX_ATTEMPTS` | `5` | Retries before marking `CLEANUP_FAILED`. |
| `MAX_UPLOAD_SIZE_MB` | `25` | Max size per uploaded document. |
| `MAX_DOCS_PER_SESSION` | `20` | Per-session document limit. |
| `DATABASE_URL` | `postgresql+asyncpg://...` | Authoritative session metadata store. |

### 11.2 Least-Privilege AWS IAM Policy `[MANDATORY]`

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "SessionPrefixListAccess",
      "Effect": "Allow",
      "Action": [
        "s3:ListBucket",
        "s3:ListBucketVersions",
        "s3:ListBucketMultipartUploads"
      ],
      "Resource": "arn:aws:s3:::atlas-rag-sessions-prod",
      "Condition": {
        "StringLike": {
          "s3:prefix": ["sessions/*"]
        }
      }
    },
    {
      "Sid": "SessionObjectReadWriteDelete",
      "Effect": "Allow",
      "Action": [
        "s3:PutObject",
        "s3:GetObject",
        "s3:GetObjectVersion",
        "s3:DeleteObject",
        "s3:DeleteObjectVersion",
        "s3:AbortMultipartUpload"
      ],
      "Resource": "arn:aws:s3:::atlas-rag-sessions-prod/sessions/*"
    }
  ]
}
```
> *(If using SSE-KMS `[OPTIONAL]`, add `kms:GenerateDataKey`, `kms:Decrypt`, and `kms:DescribeKey` scoped to the bucket's KMS Key ARN.)*

---

## 12. Testing and Acceptance Criteria

### 12.1 Test Matrix

| Category | Test Cases |
| :--- | :--- |
| **Session Security & Isolation** `[MANDATORY]` | - User A creates session; User B attempts `GET`, `POST /documents`, `POST /query`, and `DELETE` on User A's `session_id` -> all return `404`/`403` and emit zero S3/Pinecone calls.<br>- Client supplies forged `session_id` on `POST /sessions` -> ignored; server generates new UUID.<br>- Client attempts path traversal filename (`../../etc/passwd`) -> sanitized under `sessions/{session_id}/documents/{document_id}/`. |
| **S3 & Pinecone Isolation** `[MANDATORY]` | - Upload identical document to Session 1 and Session 2 -> stored under distinct S3 prefixes and distinct Pinecone namespaces (`sess_{id1}`, `sess_{id2}`).<br>- Query Session 1 returns only Session 1 chunks; never matches Session 2 vectors. |
| **Cleanup & Versioning** `[MANDATORY]` | - Enable S3 bucket versioning, overwrite/delete objects, then trigger `DELETE /sessions/{id}` -> verify `list_object_versions` returns 0 `Versions` and 0 `DeleteMarkers`.<br>- Verify `describe_index_stats()` shows 0 vectors in `sess_{id}`. |
| **30-Minute Expiration** `[MANDATORY]` | - Idle session past `expires_at` rejects queries with `410 Gone` and is picked up by scheduled worker.<br>- Active query at `T+25m` extends `expires_at` to `T+55m`. |
| **Idempotency & Partial Failure** `[MANDATORY]` | - Mock Pinecone failure after S3 succeeds -> session enters retry (`s3_cleaned_at` preserved); second run skips S3 and completes Pinecone cleanup (`CLEANED_UP`).<br>- Calling `DELETE /sessions/{id}` twice succeeds cleanly without errors.<br>- Exhausting `CLEANUP_MAX_ATTEMPTS` marks `CLEANUP_FAILED` and emits error log/alert. |

### 12.2 Acceptance Criteria Checklist
- [ ] Every session has a backend-minted UUIDv4 bound to `user_id`, `status`, `created_at`, `last_activity_at`, and `expires_at` (`+30m`).
- [ ] Zero cross-user document or vector access possible via API, S3 prefix, or Pinecone namespace.
- [ ] `DELETE /sessions/{id}` and the background expiration worker both purge all S3 object versions/delete markers and delete the Pinecone namespace, verified empty before marking `CLEANED_UP`.
- [ ] Cleanup is idempotent under duplicate requests, concurrent workers, and partial S3/Pinecone failures.
- [ ] Structured logs capture session creation, ingestion, expiration, cleanup attempts, verification results, and failures without exposing sensitive content.
