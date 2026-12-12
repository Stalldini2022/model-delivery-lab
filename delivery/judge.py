"""Single-answer LLM-as-judge scoring (1-10), the same method as the llm-cost-optimizer project."""
import os
import re
import time

JUDGE_PROMPT = """Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "Rating: [[5]]".

[Question]
{question}

[The Start of Assistant's Answer]
{answer}
[The End of Assistant's Answer]"""

_RATING = re.compile(r"Rating:\s*\[\[(\d+(?:\.\d+)?)\]\]")


def parse_rating(text):
    m = _RATING.search(text or "")
    if not m:
        return None
    v = float(m.group(1))
    return v if 1 <= v <= 10 else None


def _retry_after(exc):
    """Seconds the server asked us to wait, if it said (Retry-After header), else None."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def _is_rate_limit(exc):
    return getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError"


class Judge:
    def __init__(self, model, base_url, max_tokens=500, rpm=18, sleep=time.sleep, clock=time.monotonic, api_key=None):
        # api_key is only for local drills against a fake server; the real key comes from the environment.
        key = api_key or (os.environ.get("OPENROUTER_API_KEY") or "").strip().strip('"')  # cmd keeps quotes, spaces
        if not key:
            raise SystemExit("Set OPENROUTER_API_KEY in this window to use the judge, or run with --skip-judge.")
        from openai import OpenAI
        # max_retries=0: this class does its own pacing and backoff, so the SDK must not retry 429s on top.
        self.client = OpenAI(base_url=base_url, api_key=key, max_retries=0)
        self.model, self.max_tokens = model, max_tokens
        self.interval = 60.0 / rpm if rpm else 0.0
        self.sleep, self.clock = sleep, clock
        self._last = None

    def _pace(self):
        """Space calls at least 60/rpm seconds apart (OpenRouter limits new accounts to 20 a minute)."""
        if self._last is not None:
            wait = self.interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def score(self, question, answer, retries=5, max_rate_waits=20):
        """One score, or None. Rate-limit waits don't use up the retry budget; other errors do."""
        msg = [{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer=answer)}]
        errors = rate_waits = 0
        while True:
            self._pace()
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msg, temperature=0,
                                                        max_tokens=self.max_tokens)
                return parse_rating(r.choices[0].message.content)
            except Exception as e:
                if _is_rate_limit(e) and rate_waits < max_rate_waits:
                    wait = _retry_after(e) or min(60.0, 10.0 * 2 ** min(rate_waits, 3))
                    rate_waits += 1
                    print(f"    rate limited, waiting {wait:.0f}s")
                    self.sleep(wait)
                    continue
                errors += 1
                if errors == 1:
                    print(f"    judge error (retrying): {type(e).__name__}: {str(e)[:200]}")
                if errors >= retries:
                    print(f"    judge failed: {type(e).__name__}")
                    return None
                self.sleep(2 ** errors)
