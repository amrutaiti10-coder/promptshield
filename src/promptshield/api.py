"""uvicorn promptshield.api:app --reload"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .guard import OutputGuard, PromptGuard

app = FastAPI(title="PromptShield", version="1.0.0", description="Detect prompt injection and system-prompt leakage.")
guard = PromptGuard()


class ScanIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


class OutputIn(BaseModel):
    system_prompt: str
    response: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/scan")
def scan(body: ScanIn):
    return guard.scan(body.text).to_dict()


@app.post("/scan-output")
def scan_output(body: OutputIn):
    return OutputGuard(body.system_prompt).check(body.response)
