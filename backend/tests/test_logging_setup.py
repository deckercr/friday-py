import io
import logging

from app.logging_setup import configure_logging


def _reset_app_logger():
    logger = logging.getLogger("app")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def test_app_info_lines_reach_the_log():
    # The recall timing line is INFO; without this it was silently dropped.
    _reset_app_logger()
    stream = io.StringIO()
    try:
        configure_logging(stream=stream)
        logging.getLogger("app.server").info("recall took 42 ms (4 core, 0 facts, 1 snippets)")
        logging.getLogger("app.memory.recall").warning("query embedding failed")
        logging.getLogger("app.memory.worker").debug("not shown")
    finally:
        _reset_app_logger()
    out = stream.getvalue()
    assert "INFO app.server: recall took 42 ms (4 core, 0 facts, 1 snippets)" in out
    assert "WARNING app.memory.recall: query embedding failed" in out
    assert "not shown" not in out


def test_configuring_twice_does_not_duplicate_lines():
    _reset_app_logger()
    stream = io.StringIO()
    try:
        configure_logging(stream=stream)
        configure_logging(stream=stream)
        logging.getLogger("app.server").info("once")
    finally:
        _reset_app_logger()
    assert stream.getvalue().count("once") == 1
