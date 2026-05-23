QUERY_TEMPLATE_MATH = """
You are an expert mathematician. Solve the following problem step by step, showing your complete reasoning.

Problem: {Question}

Your response must end with:
\\boxed{{<your final answer>}}
Confidence: <0-100%>
""".strip()


QUERY_TEMPLATE_MC = """
You are an expert problem solver. The following is a multiple-choice question. Read it carefully, reason step by step, then choose the single best answer.

Question: {Question}

Your response must end with:
\\boxed{{<letter of your chosen answer, e.g. A>}}
Confidence: <0-100%>
""".strip()


# Peer-context headers. Each takes a {peer_content} placeholder filled
# with "=== Agent J ===\n<message>" blocks.

PEER_CONTEXT_HEADER_MATH_FULL = "These are the solutions to the problem from other agents:\n{peer_content}\nUsing their solutions as additional information, provide your answer to the problem. Your response must end with your final answer in \\boxed{{<answer>}} followed by Confidence: <0-100%>."

PEER_CONTEXT_HEADER_MC_FULL = "These are the answers and reasoning from other agents:\n{peer_content}\nUsing their answers as additional information, choose the single best answer. Your response must end with the letter of your chosen answer in \\boxed{{<letter>}} followed by Confidence: <0-100%>."

# Strong (anti-sycophancy) variants: encourage the agent to defend
# its prior answer unless a peer identifies a genuine error.
PEER_CONTEXT_HEADER_MATH_FULL_STRONG = "These are the solutions to the problem from other agents:\n{peer_content}\nCritically evaluate their reasoning. If your prior reasoning is mathematically sound, defend it. Only revise your answer if a peer's argument identifies a genuine error in yours. Your response must end with your final answer in \\boxed{{<answer>}} followed by Confidence: <0-100%>."

PEER_CONTEXT_HEADER_FULL_STRONG = "These are the answers and reasoning from other agents:\n{peer_content}\nCritically evaluate their reasoning. If your prior reasoning is sound, defend it. Only revise your answer if a peer's argument identifies a genuine error in yours. Your response must end with your final answer in \\boxed{{<answer>}} followed by Confidence: <0-100%>."

# Answer-only header (no {peer_content} placeholder; agent blocks are appended
# after this string). Used by GroupDebate's inter-group phase.
PEER_CONTEXT_HEADER_MATH_BELIEF = "[Peer Update] Your peers solved the same problem independently. Only their final answers are shown below, not their reasoning. Consider whether their answers agree with yours. Then provide your updated solution, ending with \\boxed{<answer>} and Confidence: <0-100%>."
