
from backend.logger import logger, LOG_FILE


def test_logger():

    logger.info("CodePulse AI logging test started.")

    logger.warning("This is a sample warning.")

    logger.error("This is a sample error.")

    assert LOG_FILE.exists()

    print("\nLogging test completed successfully.")

    print("Log file location:", LOG_FILE)


if __name__ == "__main__":
    test_logger()
