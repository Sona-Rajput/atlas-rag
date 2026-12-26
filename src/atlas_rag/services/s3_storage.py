"""Session-isolated Amazon S3 document storage service."""

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import S3ObjectNotFoundError, S3StorageError
from atlas_rag.core.logging import get_logger
from atlas_rag.utils.chunking import chunked
from atlas_rag.utils.retry import retry_sync

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client
    from mypy_boto3_s3.type_defs import ObjectIdentifierTypeDef

logger = get_logger(__name__)

_TRANSIENT_S3_CODES = frozenset(
    {
        "InternalError",
        "RequestTimeout",
        "ServiceUnavailable",
        "SlowDown",
        "Throttling",
        "ThrottlingException",
        "500",
        "502",
        "503",
        "504",
    }
)


def _is_retryable_s3_error(exc: BaseException) -> bool:
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))
        return code in _TRANSIENT_S3_CODES or status in {429, 500, 502, 503, 504}
    return isinstance(exc, BotoCoreError)


class S3StorageService:
    """Handles session-scoped S3 uploads, reads, listings, and version-aware cleanup."""

    def __init__(self, settings: Settings, client: "S3Client | None" = None) -> None:
        self._settings = settings
        self._bucket = settings.s3_bucket_name
        self._client: S3Client = client or boto3.client(
            "s3",
            region_name=settings.aws_region,
            endpoint_url=settings.s3_endpoint_url,
        )

    @staticmethod
    def build_session_prefix(session_id: UUID) -> str:
        """Return canonical S3 prefix for a session."""
        return f"sessions/{session_id}/"

    @staticmethod
    def build_document_key(session_id: UUID, document_id: UUID, safe_filename: str) -> str:
        """Return canonical S3 key for a session document."""
        return f"sessions/{session_id}/documents/{document_id}/{safe_filename}"

    async def upload_document(
        self,
        *,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str],
    ) -> None:
        """Upload raw document bytes to the session-scoped S3 key."""

        def _put() -> None:
            retry_sync(
                lambda: self._client.put_object(
                    Bucket=self._bucket,
                    Key=key,
                    Body=data,
                    ContentType=content_type,
                    ServerSideEncryption="AES256",
                    Metadata=metadata,
                ),
                retry_on=(ClientError, BotoCoreError),
                should_retry=_is_retryable_s3_error,
            )

        try:
            await asyncio.to_thread(_put)
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(
                "Failed to upload document to S3.",
                cause=exc,
                context={"s3_key": key},
            ) from exc

    async def get_document_bytes(self, key: str) -> bytes:
        """Download document bytes from S3."""

        def _get() -> bytes:
            resp = retry_sync(
                lambda: self._client.get_object(Bucket=self._bucket, Key=key),
                retry_on=(ClientError, BotoCoreError),
                should_retry=_is_retryable_s3_error,
            )
            return resp["Body"].read()

        try:
            return await asyncio.to_thread(_get)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))
            if code in {"NoSuchKey", "404"} or status == 404:
                raise S3ObjectNotFoundError(cause=exc, context={"s3_key": key}) from exc
            raise S3StorageError(
                "Failed to retrieve document from S3.",
                cause=exc,
                context={"s3_key": key},
            ) from exc
        except BotoCoreError as exc:
            raise S3StorageError(
                "Failed to retrieve document from S3.",
                cause=exc,
                context={"s3_key": key},
            ) from exc

    async def generate_presigned_download_url(self, key: str, filename: str) -> str:
        """Generate a short-lived presigned GET URL after ownership verification."""

        def _sign() -> str:
            return self._client.generate_presigned_url(
                "get_object",
                Params={
                    "Bucket": self._bucket,
                    "Key": key,
                    "ResponseContentDisposition": f'attachment; filename="{filename}"',
                },
                ExpiresIn=self._settings.s3_presigned_url_ttl_seconds,
            )

        try:
            return await asyncio.to_thread(_sign)
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(
                "Failed to generate presigned download URL.",
                cause=exc,
                context={"s3_key": key},
            ) from exc

    async def list_session_keys(self, prefix: str) -> list[str]:
        """List all current object keys under a session prefix."""

        def _list() -> list[str]:
            keys: list[str] = []
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                for item in page.get("Contents", []):
                    if key := item.get("Key"):
                        keys.append(key)
            return keys

        try:
            return await asyncio.to_thread(_list)
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(
                "Failed to list session objects in S3.",
                cause=exc,
                context={"s3_prefix": prefix},
            ) from exc

    async def purge_session_prefix(self, prefix: str) -> int:
        """Idempotently delete all object versions, delete markers, and multipart uploads."""
        if not prefix.startswith("sessions/") or prefix == "sessions/":
            raise S3StorageError(
                "Refusing to purge non-session S3 prefix.",
                context={"s3_prefix": prefix},
            )

        def _purge() -> int:
            deleted_count = 0
            # Re-list from the start until empty so S3 pagination markers never skip
            # objects as batches of versions and delete markers are removed.
            while True:
                page = retry_sync(
                    lambda: self._client.list_object_versions(
                        Bucket=self._bucket,
                        Prefix=prefix,
                        MaxKeys=1000,
                    ),
                    retry_on=(ClientError, BotoCoreError),
                    should_retry=_is_retryable_s3_error,
                )
                targets: list[ObjectIdentifierTypeDef] = []
                for version in page.get("Versions", []):
                    key = version.get("Key")
                    version_id = version.get("VersionId")
                    if key is not None:
                        obj: ObjectIdentifierTypeDef = {"Key": key}
                        if version_id is not None:
                            obj["VersionId"] = version_id
                        targets.append(obj)
                for marker in page.get("DeleteMarkers", []):
                    key = marker.get("Key")
                    version_id = marker.get("VersionId")
                    if key is not None:
                        obj = {"Key": key}
                        if version_id is not None:
                            obj["VersionId"] = version_id
                        targets.append(obj)

                if not targets:
                    break

                for batch in chunked(targets, 1000):
                    batch_list = list(batch)
                    resp = retry_sync(
                        partial(
                            self._client.delete_objects,
                            Bucket=self._bucket,
                            Delete={"Objects": batch_list, "Quiet": False},
                        ),
                        retry_on=(ClientError, BotoCoreError),
                        should_retry=_is_retryable_s3_error,
                    )
                    errors = resp.get("Errors", [])
                    if errors:
                        raise S3StorageError(
                            "Partial S3 object deletion failure.",
                            context={"s3_prefix": prefix, "errors": errors[:5]},
                        )
                    deleted_count += len(resp.get("Deleted", []))

            # Abort any incomplete multipart uploads under the session prefix
            mp_paginator = self._client.get_paginator("list_multipart_uploads")
            for mp_page in mp_paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                for upload in mp_page.get("Uploads", []):
                    key = upload.get("Key")
                    upload_id = upload.get("UploadId")
                    if key and upload_id:
                        retry_sync(
                            partial(
                                self._client.abort_multipart_upload,
                                Bucket=self._bucket,
                                Key=key,
                                UploadId=upload_id,
                            ),
                            retry_on=(ClientError, BotoCoreError),
                            should_retry=_is_retryable_s3_error,
                        )

            # Verification pass: ensure zero versions or delete markers remain
            check = retry_sync(
                lambda: self._client.list_object_versions(
                    Bucket=self._bucket,
                    Prefix=prefix,
                    MaxKeys=1,
                ),
                retry_on=(ClientError, BotoCoreError),
                should_retry=_is_retryable_s3_error,
            )
            remaining = len(check.get("Versions", [])) + len(check.get("DeleteMarkers", []))
            if remaining > 0:
                raise S3StorageError(
                    "S3 cleanup verification failed; objects remain under prefix.",
                    context={"s3_prefix": prefix},
                )
            return deleted_count

        try:
            deleted = await asyncio.to_thread(_purge)
            logger.info(
                "s3_prefix_purged",
                extra={"s3_prefix": prefix, "deleted_versions": deleted},
            )
            return deleted
        except S3StorageError:
            raise
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(
                "Failed to purge S3 session prefix.",
                cause=exc,
                context={"s3_prefix": prefix},
            ) from exc


def create_s3_client(settings: Settings) -> Any:
    """Create a configured boto3 S3 client."""
    return boto3.client(
        "s3",
        region_name=settings.aws_region,
        endpoint_url=settings.s3_endpoint_url,
    )
