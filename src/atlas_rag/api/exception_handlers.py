"""Centralized FastAPI exception handlers mapping domain errors to HTTP JSON."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from atlas_rag.api.schemas.common import ErrorResponse
from atlas_rag.core.context import request_id_var
from atlas_rag.core.exceptions import AtlasBaseError
from atlas_rag.core.logging import get_logger

logger = get_logger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized exception handlers to the FastAPI application."""

    @app.exception_handler(AtlasBaseError)
    async def handle_atlas_error(request: Request, exc: AtlasBaseError) -> JSONResponse:
        log_extra = {
            "error_code": exc.error_code,
            "http_status": exc.http_status,
            "path": request.url.path,
            **exc.context,
        }
        if exc.http_status >= 500:
            logger.error(
                "domain_server_error",
                extra=log_extra,
                exc_info=(type(exc.cause), exc.cause, exc.cause.__traceback__)
                if exc.cause is not None
                else True,
            )
        else:
            logger.warning("domain_client_error", extra=log_extra)

        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.safe_message,
            request_id=request_id_var.get(),
        )
        return JSONResponse(status_code=exc.http_status, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        logger.warning(
            "request_validation_failed",
            extra={"path": request.url.path, "error_count": len(exc.errors())},
        )
        body = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            request_id=request_id_var.get(),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_server_error",
            extra={"path": request.url.path, "error_type": type(exc).__name__},
            exc_info=True,
        )
        body = ErrorResponse(
            error_code="INTERNAL_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id_var.get(),
        )
        return JSONResponse(status_code=500, content=body.model_dump())
