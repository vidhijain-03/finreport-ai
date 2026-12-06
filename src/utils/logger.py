import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler


class LoggerHelper:

    def __init__(self, config):

        self.config = config["logging"]

        self.project_root = Path(__file__).resolve().parents[2]

        self.log_directory = (
            self.project_root / self.config["directory"]
        )

        self.log_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.log_file = (
            self.log_directory / self.config["filename"]
        )

    def get_logger(self):

        logger = logging.getLogger(self.config["name"])

        logger.setLevel(self.config["level"])

        logger.propagate = False

        # Prevent duplicate handlers
        if logger.handlers:
            return logger

        formatter = logging.Formatter(
            fmt=self.config["format"],
            datefmt=self.config["date_format"]
        )

        # Save logs to file
        file_handler = RotatingFileHandler(
            filename=self.log_file,
            maxBytes=self.config["max_bytes"],
            backupCount=self.config["backup_count"],
            encoding="utf-8"
        )

        file_handler.setFormatter(formatter)

        # Display logs in terminal
        console_handler = logging.StreamHandler()

        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        return logger