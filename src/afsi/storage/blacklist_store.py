from __future__ import annotations

from typing import Dict, List

from afsi.models.schemas import BlacklistRecord


_url_blacklist: Dict[str, BlacklistRecord] = {}
_app_blacklist: Dict[str, BlacklistRecord] = {}


def add_blacklist_record(record: BlacklistRecord) -> None:
    if record.entity_type == "url":
        _url_blacklist[record.entity_id] = record
    elif record.entity_type == "app":
        _app_blacklist[record.entity_id] = record


def get_blacklist(entity_type: str) -> List[BlacklistRecord]:
    if entity_type == "url":
        return list(_url_blacklist.values())
    if entity_type == "app":
        return list(_app_blacklist.values())
    return []
