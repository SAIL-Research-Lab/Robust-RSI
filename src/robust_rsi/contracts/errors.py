"""Shared error categories at execution boundaries."""

from enum import StrEnum


class ErrorCode(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"
    UNAVAILABLE = "UNAVAILABLE"
    SUBMIT_UNKNOWN = "SUBMIT_UNKNOWN"
    CANDIDATE_FAILED = "CANDIDATE_FAILED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    EVIDENCE_FAILED = "EVIDENCE_FAILED"
    CANCELLED = "CANCELLED"


class RunError(Exception):
    def __init__(self, code: ErrorCode, stage: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
