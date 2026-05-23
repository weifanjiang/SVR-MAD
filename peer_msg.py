from api_client import build_debate_message
from prompt_template import (
    PEER_CONTEXT_HEADER_FULL_STRONG,
    PEER_CONTEXT_HEADER_MATH_BELIEF,
    PEER_CONTEXT_HEADER_MATH_FULL,
    PEER_CONTEXT_HEADER_MATH_FULL_STRONG,
    PEER_CONTEXT_HEADER_MC_FULL,
)

HEADERS = {
    "math_full": PEER_CONTEXT_HEADER_MATH_FULL,
    "math_full_strong": PEER_CONTEXT_HEADER_MATH_FULL_STRONG,
    "mc_full": PEER_CONTEXT_HEADER_MC_FULL,
    "mc_full_strong": PEER_CONTEXT_HEADER_FULL_STRONG,
}


def pick_header(task, variant=None):
    if variant:
        return HEADERS[variant]
    return HEADERS["math_full" if task == "math" else "mc_full"]


def peer_message(self_round, include_reasoning=False):
    """One peer's contribution. With include_reasoning, prepends hidden CoT."""
    if include_reasoning:
        return build_debate_message(self_round)
    return self_round.get("content") or ""


def build_peer_block(items, header):
    """items = [(agent_id, message_string), ...]. Returns a single user-message string."""
    blocks = "".join(f"\n=== Agent {j} ===\n{m}" for j, m in items)
    return header.format(peer_content=blocks)


def build_belief_block(items):
    """Answer-only peer block (GroupDebate inter-group phase).
    items = [(agent_id, boxed_answer_or_None), ...]."""
    blocks = "".join(
        f"\n=== Agent {j} ===\n\\boxed{{{a or '(no answer)'}}}"
        for j, a in items
    )
    return PEER_CONTEXT_HEADER_MATH_BELIEF + blocks
