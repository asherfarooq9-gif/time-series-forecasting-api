import asyncio

from forecast_api.http import RequestLimits


def run_request(chunks: list[bytes], *, timeout: float = 1.0, pause: float = 0):
    sent = []
    read = []
    chunks_iter = iter(enumerate(chunks))
    scope = {
        "type": "http",
        "method": "POST",
        "root_path": "/forecast-service",
        "path": "/forecast-service/v1/forecast",
    }

    async def send(message):
        sent.append(message)

    async def receive():
        await asyncio.sleep(pause)
        index, body = next(chunks_iter)
        return {"type": "http.request", "body": body, "more_body": index < len(chunks) - 1}

    async def downstream(_scope, read_body, send_response):
        read.append((await read_body())["body"])
        await send_response({"type": "http.response.start", "status": 200})
        await send_response({"type": "http.response.body", "body": b"ok"})

    middleware = RequestLimits(downstream, max_bytes=4, body_timeout=timeout)
    asyncio.run(middleware(scope, receive, send))
    return sent, read


def test_chunked_body_exactly_at_limit_is_replayed() -> None:
    sent, read = run_request([b"ab", b"cd"])
    assert sent[0]["status"] == 200
    assert read == [b"abcd"]


def test_oversized_chunked_body_fails_before_application() -> None:
    sent, read = run_request([b"ab", b"cde"])
    assert sent[0]["status"] == 413
    assert read == []


def test_timed_out_body_fails_before_application() -> None:
    sent, read = run_request([b"abcd"], timeout=0.01, pause=0.1)
    assert sent[0]["status"] == 408
    assert read == []
