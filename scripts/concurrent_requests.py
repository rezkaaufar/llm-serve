import asyncio
import os
from typing import Any, Dict, List

import httpx


BASE_URL = os.getenv("LLM_URL", "http://localhost:8080/v1/generate")
REQUEST_COUNT = int(os.getenv("REQUEST_COUNT", "5"))


def build_payload(i: int) -> Dict[str, Any]:
    return {
        "model": "demo",
        "prompt": f"Hello from request {i}",
        "max_tokens": 64,
        "temperature": 0.5,
    }


async def send_one(client: httpx.AsyncClient, i: int) -> Dict[str, Any]:
    payload = build_payload(i)
    response = await client.post(BASE_URL, json=payload, timeout=10.0)
    response.raise_for_status()
    return response.json()


async def main() -> None:
    tasks: List[asyncio.Task[Dict[str, Any]]] = [None] * REQUEST_COUNT  # type: ignore
    async with httpx.AsyncClient() as client:
        async with asyncio.TaskGroup() as tg:
            for i in range(REQUEST_COUNT):
                tasks[i] = tg.create_task(send_one(client, i))

    for i, task in enumerate(tasks):
        if task is None:
            print(f"[{i}] ERROR: task not started")
            continue
        if task.exception():
            print(f"[{i}] ERROR: {task.exception()}")
        else:
            print(f"[{i}] OK: {task.result()}")


if __name__ == "__main__":
    asyncio.run(main())
