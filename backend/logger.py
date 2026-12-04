
import logging
from pathlib import Path


# --------------------------------------------------
# 1. LOG DIRECTORY
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_DIRECTORY = PROJECT_ROOT / "logs"

LOG_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)

LOG_FILE = LOG_DIRECTORY / "codepulse.log"


# --------------------------------------------------
# 2. LOGGING CONFIGURATION
# --------------------------------------------------

def setup_logger():

    logger = logging.getLogger("codepulse")

    # Prevent duplicate handlers.
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler.
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8"
    )

    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Console handler.
    console_handler = logging.StreamHandler()

    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# --------------------------------------------------
# 3. CREATE APPLICATION LOGGER
# --------------------------------------------------

logger = setup_logger()
