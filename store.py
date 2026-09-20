from datetime import datetime, timedelta, timezone
from typing import Optional


def stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S+0800")


def publish(path: str, retries: int = 3) -> Optional[str]:
    return None


def publish_all(paths: list[str]) -> list[Optional[str]]:
    return [publish(path) for path in paths]
