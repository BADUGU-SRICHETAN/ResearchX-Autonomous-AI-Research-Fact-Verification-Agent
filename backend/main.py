import asyncio
import logging
import re
import time
import uuid

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Depends,
)
from pydantic import BaseModel, Field, field_validator

from backend.config import (
    APP_NAME,
    RESEARCH_WORKFLOW_TIMEOUT_SECONDS,
)
from backend.services.logging_config import (
    configure_logging,
    request_id_context,
)
from backend.services.health_monitor import check_dependencies

from backend.services.rate_limiter import (
    enforce_research_rate_limit,
)
from backend.workflows.runner import run_research


# ==================================================
# LOGGING INITIALIZATION
# ==================================================

configure_logging()

logger = logging.getLogger(__name__)


# ==================================================
# APPLICATION INITIALIZATION
# ==================================================

app = FastAPI(
    title=APP_NAME,
    description="Autonomous Research and Fact Verification API",
    version="1.0.0",
)


# ==================================================
# REQUEST CORRELATION MIDDLEWARE
# ==================================================

REQUEST_ID_PATTERN = re.compile(
    r"^[a-zA-Z0-9._-]{1,128}$"
)


@app.middleware("http")
async def request_logging_middleware(
    request: Request,
    call_next,
):

    incoming_request_id = request.headers.get(
        "X-Request-ID",
        "",
    ).strip()

    if REQUEST_ID_PATTERN.fullmatch(incoming_request_id):

        request_id = incoming_request_id

    else:

        request_id = str(uuid.uuid4())

    context_token = request_id_context.set(
        request_id
    )

    started = time.perf_counter()

    try:

        response = await call_next(request)

        duration_ms = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        response.headers["X-Request-ID"] = request_id

        logger.info(
            "HTTP request completed",
            extra={
                "http_method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )

        return response

    except Exception:

        duration_ms = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        logger.exception(
            "HTTP request failed",
            extra={
                "http_method": request.method,
                "path": request.url.path,
                "duration_ms": duration_ms,
            },
        )

        raise

    finally:

        request_id_context.reset(
            context_token
        )


# ==================================================
# REQUEST MODEL
# ==================================================

class ResearchRequest(BaseModel):

    topic: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Research topic or question",
    )

    @field_validator("topic", mode="before")
    @classmethod
    def validate_topic(cls, value):

        if isinstance(value, str):
            value = value.strip()

        return value


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/")
async def root():

    return {
        "application": APP_NAME,
        "message": "Welcome to ResearchX API",
        "status": "running",
        "docs": "/docs",
    }


# ==================================================
# HEALTH ENDPOINT
# ==================================================

@app.get("/health")
async def health():

    try:

        return await check_dependencies()

    except Exception:

        logger.exception(
            "Unexpected error while checking application health."
        )

        raise HTTPException(
            status_code=503,
            detail="Health monitoring could not complete.",
        )


# ==================================================
# RESEARCH ENDPOINT
# ==================================================

@app.post(
    "/api/research",
    dependencies=[
        Depends(enforce_research_rate_limit)
    ],
)
async def research(request: ResearchRequest):

    logger.info(
        "Research workflow started"
    )

    timeout_context = asyncio.timeout(
        RESEARCH_WORKFLOW_TIMEOUT_SECONDS
    )

    try:

        async with timeout_context:

            result = await run_research(
                request.topic
            )

        logger.info(
            "Research workflow completed"
        )

        return result

    except TimeoutError as exc:

        if timeout_context.expired():

            logger.warning(
                "Research workflow exceeded its configured deadline."
            )

            raise HTTPException(
                status_code=504,
                detail="Research workflow timed out. Please try again.",
            ) from exc

        logger.exception(
            "Research workflow failed due to an operation timeout."
        )

        raise HTTPException(
            status_code=500,
            detail="Research workflow failed. Please try again later.",
        ) from exc

    except Exception:

        logger.exception(
            "Research workflow failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Research workflow failed. Please try again later.",
        )
