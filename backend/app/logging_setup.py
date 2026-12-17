"""Send the backend's own log lines (the `app.*` loggers) to stderr, which
systemd records in the journal. Uvicorn configures only its own loggers, so
without this every INFO line from the app - such as the per-turn
"recall took ..." timing - was silently dropped."""
import logging
import sys

_FORMAT = "%(levelname)s %(name)s: %(message)s"


def configure_logging(level: int = logging.INFO, stream=None) -> None:
    logger = logging.getLogger("app")
    logger.setLevel(level)
    # Uvicorn's handlers live on its own loggers; the app logger gets its own
    # handler and stops propagating so nothing is printed twice.
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_friday_app_handler", False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler._friday_app_handler = True
    logger.addHandler(handler)
