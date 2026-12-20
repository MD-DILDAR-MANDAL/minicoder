"""Permission modes controlling how tool calls are approved."""

from enum import StrEnum


class PermissionMode(StrEnum):
    PLAN = "plan"
    ASK = "ask"
    AUTO_EDIT = "auto-edit"
    YOLO = "yolo"
