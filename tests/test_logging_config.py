import json
import logging

from backend.services.logging_config import (
    JSONFormatter,
    RequestContextFilter,
    request_id_context,
)


def create_log_record(
    message="Test log message",
    level=logging.INFO,
):
    return logging.LogRecord(
        name="researchx.test",
        level=level,
        pathname="test_logging_config.py",
        lineno=10,
        msg=message,
        args=(),
        exc_info=None,
    )


def test_json_formatter_returns_valid_json():

    record = create_log_record()

    formatted = JSONFormatter().format(record)

    data = json.loads(formatted)

    assert data["message"] == "Test log message"
    assert data["level"] == "INFO"
    assert data["logger"] == "researchx.test"


def test_json_formatter_includes_timestamp():

    record = create_log_record()

    formatted = JSONFormatter().format(record)

    data = json.loads(formatted)

    assert "timestamp" in data
    assert data["timestamp"].endswith("+00:00")


def test_request_context_filter_adds_request_id():

    token = request_id_context.set(
        "researchx-test-12345"
    )

    try:

        record = create_log_record()

        result = RequestContextFilter().filter(record)

        assert result is True
        assert record.request_id == "researchx-test-12345"

    finally:

        request_id_context.reset(token)


def test_json_formatter_includes_http_metadata():

    record = create_log_record()

    record.http_method = "GET"
    record.path = "/health"
    record.status_code = 200
    record.duration_ms = 12.5

    formatted = JSONFormatter().format(record)

    data = json.loads(formatted)

    assert data["http_method"] == "GET"
    assert data["path"] == "/health"
    assert data["status_code"] == 200
    assert data["duration_ms"] == 12.5


def test_json_formatter_includes_exception_details():

    try:

        raise ValueError("Test exception")

    except ValueError:

        import sys

        exception_info = sys.exc_info()

    record = create_log_record(
        message="Operation failed",
        level=logging.ERROR,
    )

    record.exc_info = exception_info

    formatted = JSONFormatter().format(record)

    data = json.loads(formatted)

    assert data["level"] == "ERROR"
    assert "exception" in data
    assert "ValueError: Test exception" in data["exception"]


def test_json_formatter_uses_default_request_id():

    record = create_log_record()

    formatted = JSONFormatter().format(record)

    data = json.loads(formatted)

    assert data["request_id"] == "-"


def test_json_formatter_preserves_unicode():

    record = create_log_record(
        message="ResearchX — शोध और सत्यापन"
    )

    formatted = JSONFormatter().format(record)

    data = json.loads(formatted)

    assert data["message"] == "ResearchX — शोध और सत्यापन"
