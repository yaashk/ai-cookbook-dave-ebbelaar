"""
Memory + Token Tracking: Monitor token consumption per API call.

Every response object contains a `usage` field with:
  - input_tokens:  tokens consumed by your prompt + history
  - output_tokens: tokens produced by the LLM
  - total_tokens:  sum of both

Tracking this lets you detect when the conversation is growing
too large and decide to summarize before hitting the context limit.

Context limits (as of 2025):
  gpt-4o-mini  : 128k tokens
  gpt-4o       : 128k tokens
  claude-sonnet: 200k tokens
"""

from openai import OpenAI

client = OpenAI()

# ── Token tracker ─────────────────────────────────────────────────────────────

class TokenTracker:
    CONTEXT_LIMIT = 128_000        # gpt-4o-mini max context window
    SUMMARIZE_THRESHOLD = 0.7      # warn / summarize at 70% of limit

    def __init__(self):
        self.total_input = 0
        self.total_output = 0
        self.call_count = 0

    def record(self, usage) -> dict:
        """Record usage from a response and return a summary dict."""
        self.call_count += 1
        self.total_input += usage.input_tokens
        self.total_output += usage.output_tokens

        used_pct = (usage.input_tokens / self.CONTEXT_LIMIT) * 100
        return {
            "call":          self.call_count,
            "input_tokens":  usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "context_%":     round(used_pct, 1),
            "needs_summary": usage.input_tokens > self.CONTEXT_LIMIT * self.SUMMARIZE_THRESHOLD,
        }

    def totals(self) -> dict:
        return {
            "calls":          self.call_count,
            "total_input":    self.total_input,
            "total_output":   self.total_output,
            "total_tokens":   self.total_input + self.total_output,
        }


# ── Chat loop with token monitoring ───────────────────────────────────────────

def chat(history: list[dict], user_message: str, tracker: TokenTracker):
    """Send a message, track token usage, and warn if context is getting large."""
    history.append({"role": "user", "content": user_message})

    response = client.responses.create(
        model="gpt-4o-mini",
        input=history,
    )

    assistant_reply = response.output_text
    history.append({"role": "assistant", "content": assistant_reply})

    # ── Token info is always available on response.usage ──────────────────────
    stats = tracker.record(response.usage)

    print(f"\n[User] {user_message}")
    print(f"[Assistant] {assistant_reply}")
    print(
        f"[Tokens] call #{stats['call']} | "
        f"input: {stats['input_tokens']} | "
        f"output: {stats['output_tokens']} | "
        f"context used: {stats['context_%']}%"
    )

    if stats["needs_summary"]:
        print("[WARNING] Context window is >70% full — consider summarising the conversation.")

    return assistant_reply


def summarize_history(history: list[dict]) -> list[dict]:
    """
    Compress a long conversation into a single summary message.
    Call this when token usage gets too high.
    Returns a new, shorter history that preserves meaning.
    """
    conversation_text = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in history
    )

    response = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {
                "role": "system",
                "content": (
                    "Summarise the following conversation concisely. "
                    "Preserve all key facts and decisions so the assistant can continue coherently."
                ),
            },
            {"role": "user", "content": conversation_text},
        ],
    )

    summary = response.output_text
    print(f"\n[Summarised] {len(history)} messages → 1 summary message")

    # Replace the full history with just the summary
    return [{"role": "assistant", "content": f"[Summary of previous conversation]: {summary}"}]


# ── Demo ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    history = []
    tracker = TokenTracker()

    # Simulate a multi-turn conversation
    turns = [
        "Tell me a joke about Python.",
        "Now explain why that joke is funny.",
        "What programming language should a beginner learn first?",
        "What was the first thing I asked you?",
    ]

    for user_msg in turns:
        chat(history, user_msg, tracker)

    # Check totals across all calls
    print("\n── Session totals ──────────────────────────────────────────")
    for key, val in tracker.totals().items():
        print(f"  {key}: {val}")

    # Show how summarization resets your context footprint
    print("\n── After summarization ─────────────────────────────────────")
    history = summarize_history(history)
    print(f"  history length: {len(history)} message(s)")
    print(f"  content preview: {history[0]['content'][:120]}...")
