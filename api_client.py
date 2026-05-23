import asyncio
import math
import re
import time

import httpx

BEDROCK_URL = "https://bedrock-mantle.us-east-1.api.aws/v1/chat/completions"


def extract_boxed(content):
    if not content:
        return None
    idx = content.rfind(r"\boxed{")
    if idx == -1:
        return None
    depth, i, start = 0, idx + len(r"\boxed{") - 1, idx + len(r"\boxed{")
    while i < len(content):
        if content[i] == "{":
            depth += 1
        elif content[i] == "}":
            depth -= 1
            if depth == 0:
                return content[start:i]
        i += 1
    return None


def extract_confidence(content):
    m = re.search(r"\*{0,2}Confidence\*{0,2}:\*{0,2}\s*(\d+)%?", content or "")
    return int(m.group(1)) if m else None


def extract_logprob_stats(choice):
    lp_data = (choice.get("logprobs") or {}).get("content") or []
    if not lp_data:
        return None
    logprobs = [t["logprob"] for t in lp_data]
    mean_lp = sum(logprobs) / len(logprobs)
    min_tok = min(lp_data, key=lambda t: t["logprob"])
    entropies = []
    for t in lp_data:
        top = t.get("top_logprobs") or []
        if top:
            probs = [math.exp(x["logprob"]) for x in top]
            p_rest = max(0.0, 1.0 - sum(probs))
            h = -sum(p * math.log(p + 1e-12) for p in probs)
            if p_rest > 0:
                h += -(p_rest * math.log(p_rest + 1e-12))
            entropies.append(h)
    return {
        "mean_logprob": mean_lp,
        "perplexity": math.exp(min(-mean_lp, 700)),
        "mean_token_entropy": sum(entropies) / len(entropies) if entropies else None,
        "min_logprob": min_tok["logprob"],
        "min_logprob_token": min_tok["token"],
    }


def build_debate_message(sr):
    reasoning = sr.get("reasoning_content") or ""
    content = sr.get("content") or ""
    if reasoning:
        return f"[Reasoning]\n{reasoning}\n\n[Final answer]\n{content}"
    return content


def _parse(data, api_time_ms):
    usage = data.get("usage", {})
    choice = data["choices"][0]
    content = choice["message"].get("content") or ""
    reasoning_content = choice["message"].get("reasoning") or ""
    return {
        "finish_reason": choice.get("finish_reason"),
        "api_time_ms": api_time_ms,
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": usage.get("reasoning_tokens", 0),
        "seed": choice.get("seed"),
        "content": content,
        "reasoning_content": reasoning_content,
        "boxed_answer": extract_boxed(content),
        "confidence": extract_confidence(content),
        "logprob_stats": extract_logprob_stats(choice),
    }


class BedrockClient:
    def __init__(self, api_key, concurrent_requests=20, timeout=600.0):
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._timeout = timeout
        self._sem = asyncio.Semaphore(concurrent_requests)
        self._http = None

    async def __aenter__(self):
        self._http = httpx.AsyncClient(headers=self._headers, timeout=self._timeout)
        await self._http.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self._http.__aexit__(*exc)
        self._http = None

    async def chat(self, model, messages, *, temperature, top_p, top_k, max_tokens,
                   seed=None, reasoning_effort=None, max_retries=10):
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "logprobs": True,
            "top_logprobs": 5,
        }
        if seed is not None:
            payload["seed"] = seed
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        t0 = time.time()
        for attempt in range(max_retries):
            try:
                async with self._sem:
                    resp = await self._http.post(BEDROCK_URL, json=payload)
            except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.PoolTimeout,
                    httpx.RemoteProtocolError) as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Transport error after {max_retries} attempts: {type(e).__name__}: {e}"
                    )
                await asyncio.sleep(min(2 ** attempt, 60))
                continue
            if resp.status_code in (429, 500, 502, 503, 529):
                await asyncio.sleep(min(2 ** attempt, 60))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"API error {resp.status_code}: {resp.text}")
            return _parse(resp.json(), (time.time() - t0) * 1000)
        raise RuntimeError(f"API unavailable after {max_retries} retries")
