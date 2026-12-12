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


class Judge:
    def __init__(self, model, base_url, max_tokens=500):
        key = (os.environ.get("OPENROUTER_API_KEY") or "").strip().strip('"')  # cmd keeps quotes and trailing spaces
        if not key:
            raise SystemExit("Set OPENROUTER_API_KEY in this window to use the judge, or run with --skip-judge.")
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=key)
        self.model, self.max_tokens = model, max_tokens

    def score(self, question, answer, retries=5):
        msg = [{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer=answer)}]
        for attempt in range(retries):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msg, temperature=0,
                                                        max_tokens=self.max_tokens)
                return parse_rating(r.choices[0].message.content)
            except Exception as e:  # rate limits and transient errors: back off
                if attempt == 0:
                    print(f"    judge error (retrying): {type(e).__name__}: {str(e)[:200]}")
                if attempt == retries - 1:
                    print(f"    judge failed: {type(e).__name__}")
                    return None
                time.sleep(2 ** attempt)
