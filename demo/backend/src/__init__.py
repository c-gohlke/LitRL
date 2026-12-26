import logging


class EndpointFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage().find("/connect_four/bot_progress") == -1


# The frontend polls the bot's progress for as long as it thinks; those requests stay out of the access log.
logging.getLogger("uvicorn.access").addFilter(EndpointFilter())
