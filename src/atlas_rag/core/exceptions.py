"""Centralized custom exception hierarchy for Atlas RAG."""

from typing import Any


class AtlasBaseError(Exception):
    """Base domain exception preserving error metadata and original cause."""

    default_error_code: str = "INTERNAL_ERROR"
    default_http_status: int = 500
    default_message: str = "An unexpected internal error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        error_code: str | None = None,
        http_status: int | None = None,
        cause: BaseException | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.safe_message = message or self.default_message
        self.error_code = error_code or self.default_error_code
        self.http_status = http_status or self.default_http_status
        self.cause = cause
        self.context: dict[str, Any] = context or {}
        super().__init__(self.safe_message)


class AuthenticationError(AtlasBaseError):
    """Raised when JWT credentials are missing, invalid, or expired."""

    default_error_code = "AUTH_INVALID"
    default_http_status = 401
    default_message = "Authentication credentials are missing or invalid."


class SessionError(AtlasBaseError):
    """Base exception for session validation and lifecycle errors."""

    default_error_code = "SESSION_ERROR"
    default_http_status = 400
    default_message = "Session operation failed."


class SessionNotFoundError(SessionError):
    """Raised when a session does not exist or does not belong to the caller."""

    default_error_code = "SESSION_NOT_FOUND"
    default_http_status = 404
    default_message = "Session was not found."


class SessionExpiredError(SessionError):
    """Raised when a session has expired or has already been terminated."""

    default_error_code = "SESSION_EXPIRED"
    default_http_status = 410
    default_message = "Session has expired or has been ended."


class SessionConflictError(SessionError):
    """Raised when a session state transition conflicts with concurrent operations."""

    default_error_code = "SESSION_CONFLICT"
    default_http_status = 409
    default_message = "Session state conflicts with the requested operation."


class DocumentValidationError(AtlasBaseError):
    """Base exception for invalid uploaded document inputs."""

    default_error_code = "DOCUMENT_INVALID"
    default_http_status = 400
    default_message = "Uploaded document failed validation."


class FileTooLargeError(DocumentValidationError):
    """Raised when an uploaded document exceeds configured size limits."""

    default_error_code = "FILE_TOO_LARGE"
    default_http_status = 413
    default_message = "Uploaded document exceeds the maximum allowed size."


class UnsupportedFileTypeError(DocumentValidationError):
    """Raised when an uploaded document has an unsupported MIME type or content."""

    default_error_code = "UNSUPPORTED_FILE_TYPE"
    default_http_status = 415
    default_message = "Uploaded document type is not supported."


class SessionQuotaExceededError(DocumentValidationError):
    """Raised when a session reaches its maximum document count."""

    default_error_code = "SESSION_QUOTA_EXCEEDED"
    default_http_status = 413
    default_message = "Session document quota has been exceeded."


class DocumentProcessingError(AtlasBaseError):
    """Raised when parsing or chunking a document fails."""

    default_error_code = "DOCUMENT_PROCESSING_FAILED"
    default_http_status = 422
    default_message = "Document could not be parsed or chunked."


class StorageError(AtlasBaseError):
    """Base exception for object storage operations."""

    default_error_code = "UPSTREAM_STORAGE_ERROR"
    default_http_status = 502
    default_message = "Object storage operation failed."


class S3StorageError(StorageError):
    """Raised when Amazon S3 operations fail after retries."""

    default_error_code = "S3_STORAGE_ERROR"
    default_http_status = 502
    default_message = "S3 document storage operation failed."


class S3ObjectNotFoundError(StorageError):
    """Raised when a requested document object does not exist in S3 or DB."""

    default_error_code = "DOCUMENT_NOT_FOUND"
    default_http_status = 404
    default_message = "Requested document was not found."


class VectorStoreError(AtlasBaseError):
    """Base exception for vector database and AI provider operations."""

    default_error_code = "VECTOR_STORE_ERROR"
    default_http_status = 502
    default_message = "Vector storage operation failed."


class PineconeStoreError(VectorStoreError):
    """Raised when Pinecone upsert, query, or delete operations fail."""

    default_error_code = "PINECONE_STORE_ERROR"
    default_http_status = 502
    default_message = "Pinecone vector operation failed."


class EmbeddingError(VectorStoreError):
    """Raised when embedding generation fails."""

    default_error_code = "EMBEDDING_ERROR"
    default_http_status = 502
    default_message = "Failed to generate embeddings."


class LLMGenerationError(VectorStoreError):
    """Raised when LLM response synthesis fails."""

    default_error_code = "LLM_GENERATION_ERROR"
    default_http_status = 502
    default_message = "Failed to generate LLM response."


class CleanupError(AtlasBaseError):
    """Raised when session resource cleanup or verification fails."""

    default_error_code = "CLEANUP_FAILED"
    default_http_status = 500
    default_message = "Session cleanup failed."


class PartialCleanupError(CleanupError):
    """Raised when one cleanup target succeeds and another fails."""

    default_error_code = "PARTIAL_CLEANUP_FAILED"
    default_http_status = 500
    default_message = "Session cleanup partially failed."

    def __init__(
        self,
        message: str | None = None,
        *,
        s3_cleaned: bool,
        pinecone_cleaned: bool,
        cause: BaseException | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        merged_context = {"s3_cleaned": s3_cleaned, "pinecone_cleaned": pinecone_cleaned}
        if context:
            merged_context.update(context)
        super().__init__(message, cause=cause, context=merged_context)
        self.s3_cleaned = s3_cleaned
        self.pinecone_cleaned = pinecone_cleaned
