"""Local fixture for the vLLM HTTP contract. Scores are synthetic."""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="Jev mock completions")
MOCK_MODEL = "jev-mock"


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    prompt: list[Annotated[int, Field(ge=0, strict=True)]] = Field(min_length=1)
    prompt_logprobs: int = Field(ge=1, le=62, strict=True)
    max_tokens: Literal[1]
    n: Literal[1] = 1
    stream: Literal[False] = False
    add_special_tokens: Literal[False] = False
    return_token_ids: bool = False


def _mock_row(position: int, actual_id: int, k: int) -> dict:
    # Qwen fixture: ID 32 is A and 33 is B. Leave other legal choices outside K
    # so the same request exercises both score extraction and floor substitution.
    top_ids = [32 + position % 2, *range(1000, 1000 + k - 1)]
    row = {
        str(token_id): {"rank": rank, "logprob": -float(rank), "decoded_token": None}
        for rank, token_id in enumerate(top_ids, start=1)
    }
    row.setdefault(str(actual_id), {"rank": k + 100, "logprob": -float(k + 100), "decoded_token": None})
    return row


@app.post("/v1/completions")
def complete(request: CompletionRequest):
    if request.model != MOCK_MODEL:
        raise HTTPException(status_code=404, detail=f"this fixture serves only {MOCK_MODEL}")
    ids = request.prompt
    rows = [None, *(_mock_row(m, ids[m], request.prompt_logprobs) for m in range(1, len(ids)))]
    choice = {
        "index": 0,
        "text": ".",
        "finish_reason": "length",
        "logprobs": None,
        "prompt_logprobs": rows,
    }
    if request.return_token_ids:
        choice.update(prompt_token_ids=ids, token_ids=[13])
    return {
        "id": "cmpl-jev-local-fixture",
        "object": "text_completion",
        "model": MOCK_MODEL,
        "choices": [choice],
        "usage": {"prompt_tokens": len(ids), "completion_tokens": 1, "total_tokens": len(ids) + 1},
    }
