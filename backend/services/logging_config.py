import json
import logging
import os

from contextvars import ContextVar
from datetime import datetime, timezone


request_id_context = ContextVar(
    "researchx_request_id",
    default="-",
)


class RequestContextFilter(logging.Filter):

    def filter(self, record):

        record.request_id = request_id_context.get()

        return True


class JSONFormatter(logging.Formatter):

    def format(self, record):

        timestamp = datetime.fromtimestamp(
            record.created,
            tz=timezone.utc,
        ).isoformat(timespec="milliseconds")

        log_data = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(
                record,
                "request_id",
                request_id_context.get(),
            ),
        }

        optional_fields = [
            "http_method",
            "path",
            "status_code",
            "duration_ms",
        ]

        for field in optional_fields:

            if hasattr(record, field):
                log_data[field] = getattr(record, field)

        if record.exc_info:

            log_data["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(
            log_data,
            ensure_ascii=False,
            default=str,
        )


def configure_logging():

    root_logger = logging.getLogger()

    log_level = os.getenv(
        "LOG_LEVEL",
        "INFO",
    ).upper()

    root_logger.setLevel(
        getattr(logging, log_level, logging.INFO)
    )

    existing_handler = any(
        getattr(handler, "_researchx_handler", False)
        for handler in root_logger.handlers
    )

    if not existing_handler:

        handler = logging.StreamHandler()

        handler.setFormatter(JSONFormatter())

        handler.addFilter(
            RequestContextFilter()
        )

        handler._researchx_handler = True

        root_logger.addHandler(handler)
