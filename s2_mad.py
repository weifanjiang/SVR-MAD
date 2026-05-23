"""S2-MAD: per round, each agent receives only peers in differing
answer clusters (one representative per cluster). Agents with no
differing peers skip the LLM call and carry state forward."""

import argparse
import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from api_client import BedrockClient
from credentials import get_api_key
from data_loader import load_predebate
from debate_io import already_done, debate_run_dir, read_predebate_config, write_debate_result
from math_canonicalizer import MathCanonicalizer, canon
from peer_msg import build_peer_block, peer_message, pick_header
from prompt_template import QUERY_TEMPLATE_MATH, QUERY_TEMPLATE_MC

TEMPLATES = {"math": QUERY_TEMPLATE_MATH, "mc": QUERY_TEMPLATE_MC}

log = logging.getLogger("s2mad")


def parse_args():
    p = argparse.ArgumentParser(description="S2-MAD: cluster-filtered debate (no runtime early-stop).")
    p.add_argument("--predebate-dir", required=True, dest="predebate_dir")
    p.add_argument("--d", type=int, default=2, help="Number of debate rounds (default 2).")
    p.add_argument("--include-reasoning", action="store_true", dest="include_reasoning",
                   help="Peer messages use build_debate_message (reasoning + content).")
    p.add_argument("--only-non-unanimous", action="store_true", dest="only_non_unanimous",
                   help="Skip queries where all round-0 boxed answers agree.")
    p.add_argument("--convert-math-answers", action="store_true", dest="convert_math_answers",
                   help="Math only: cluster boxed_answers by math equivalence so peer "
                        "filtering and stored parsed_math_answer use canonical strings.")
    p.add_argument("--peer-header",
                   choices=["math_full", "math_full_strong", "mc_full", "mc_full_strong"],
                   default=None,
                   help="Override the peer-header variant (auto-detected from task otherwise).")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None, dest="top_p")
    p.add_argument("--top-k", type=int, default=None, dest="top_k")
    p.add_argument("--max-tokens", type=int, default=None, dest="max_tokens")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                   default=None, dest="reasoning_effort")
    p.add_argument("--seed-base", type=int, default=None, dest="seed_base",
                   help="Per-call seed = seed_base + agent_i*100 + round; omit for unseeded.")
    p.add_argument("--concurrent-queries", type=int, default=3, dest="concurrent_queries")
    p.add_argument("--concurrent-requests", type=int, default=20, dest="concurrent_requests")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-dir", default=None, dest="output_dir")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def setup_logging(out_dir, verbose):
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "s2mad_run.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.handlers = [sh, fh]


def resolve_config(args, pre):
    pick = lambda override, fallback: override if override is not None else fallback
    return {
        "model": pre["model"],
        "model_api_id": pre["model_api_id"],
        "task": pre["task"],
        "dataset": pre["dataset"],
        "n": pre["n"],
        "temperature": pick(args.temperature, pre["temperature"]),
        "top_p": pick(args.top_p, pre["top_p"]),
        "top_k": pick(args.top_k, pre["top_k"]),
        "max_tokens": pick(args.max_tokens, pre["max_tokens"]),
        "reasoning_effort": pick(args.reasoning_effort, pre.get("reasoning_effort")),
    }


def differing_peers(receiver_idx, n, answers):
    """Peers whose answer differs from receiver's, one representative per cluster.
    Lowest agent_id wins within each cluster."""
    accepted = []
    my_ans = answers[receiver_idx]
    for j in range(n):
        if j == receiver_idx:
            continue
        if answers[j] == my_ans:
            continue
        if any(answers[k] == answers[j] for k in accepted):
            continue
        accepted.append(j)
    return accepted


def carryover(snap):
    """Frozen snapshot used when an agent skips a round; zero token counts."""
    return {**snap, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "skipped_debate": True}


async def run_one_question(client, query, predebate, cfg, args, header):
    n = cfg["n"]
    template = TEMPLATES[cfg["task"]]
    base_msg = template.format(Question=query["question"])
    self_rounds = [ag["self_round"] for ag in predebate["agents"][:n]]

    convos = [
        [
            {"role": "user", "content": base_msg},
            {"role": "assistant", "content": self_rounds[i].get("content") or ""},
        ]
        for i in range(n)
    ]
    current = list(self_rounds)
    gt = query["answer"]
    do_convert = args.convert_math_answers and cfg["task"] == "math"
    if do_convert:
        canonicalizer = MathCanonicalizer(gt, seed=[sr.get("boxed_answer") for sr in self_rounds])
        parsed_gt = canon(gt)
    else:
        canonicalizer = None
        parsed_gt = gt

    # Comparison key for cluster differing-peer filter; reads live from
    # canonicalizer.mapping so cluster re-mappings propagate immediately.
    def answer_key(snap_like):
        ans = snap_like.get("boxed_answer")
        if do_convert and ans is not None:
            return canonicalizer.mapping.get(ans, ans)
        return ans

    current_answers = [answer_key(sr) for sr in self_rounds]

    rounds_per_agent = [[] for _ in range(n)]
    total_in = 0
    total_out = 0

    for r in range(1, args.d + 1):
        peers_per_receiver = [differing_peers(i, n, current_answers) for i in range(n)]
        peer_blocks = [None] * n
        for i in range(n):
            if peers_per_receiver[i]:
                items = [
                    (j, peer_message(current[j], include_reasoning=args.include_reasoning))
                    for j in peers_per_receiver[i]
                ]
                peer_blocks[i] = build_peer_block(items, header)

        async def call_for_agent(i):
            seed = None if args.seed_base is None else args.seed_base + i * 100 + r
            return await client.chat(
                model=cfg["model_api_id"],
                messages=convos[i] + [{"role": "user", "content": peer_blocks[i]}],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"],
                max_tokens=cfg["max_tokens"],
                seed=seed,
                reasoning_effort=cfg["reasoning_effort"],
            )

        active = [i for i in range(n) if peer_blocks[i] is not None]
        snaps_by_i = {}
        if active:
            results = await asyncio.gather(*[call_for_agent(i) for i in active])
            for i, snap in zip(active, results):
                snaps_by_i[i] = snap

        for i in range(n):
            if i in snaps_by_i:
                snap = snaps_by_i[i]
                if do_convert:
                    snap["parsed_math_answer"] = canonicalizer.add(snap.get("boxed_answer"))
                rounds_per_agent[i].append({
                    "round_idx": r,
                    "peers_received_from": peers_per_receiver[i],
                    "skipped_debate": False,
                    "post_debate_snapshot": snap,
                })
                convos[i] = convos[i] + [
                    {"role": "user", "content": peer_blocks[i]},
                    {"role": "assistant", "content": snap.get("content") or ""},
                ]
                current[i] = snap
                current_answers[i] = answer_key(snap)
                total_in += snap.get("input_tokens", 0)
                total_out += snap.get("output_tokens", 0)
            else:
                rounds_per_agent[i].append({
                    "round_idx": r,
                    "peers_received_from": [],
                    "skipped_debate": True,
                    "post_debate_snapshot": carryover(current[i]),
                })

    # Re-stamp parsed_math_answer from the final canonicalizer mapping.
    if do_convert:
        for rs in rounds_per_agent:
            for rec in rs:
                snap = rec["post_debate_snapshot"]
                ans = snap.get("boxed_answer")
                if ans is not None:
                    snap["parsed_math_answer"] = canonicalizer.mapping.get(ans)

    return {
        "query_id": query["id"],
        "question": query["question"],
        "ground_truth_answer": gt,
        "parsed_ground_truth_answer": parsed_gt,
        "extra": query["extra"],
        "algorithm": "s2mad",
        "predebate_dir": args.predebate_dir,
        "config": {
            **cfg,
            "d": args.d,
            "include_reasoning": args.include_reasoning,
            "only_non_unanimous": args.only_non_unanimous,
            "peer_header_variant": args.peer_header,
            "seed_base": args.seed_base,
            "convert_math_answers": args.convert_math_answers,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "agents": [{"agent_id": i, "rounds": rounds_per_agent[i]} for i in range(n)],
    }


async def main():
    args = parse_args()
    pre_cfg = read_predebate_config(args.predebate_dir)
    cfg = resolve_config(args, pre_cfg)

    out_dir = (
        Path(args.output_dir) if args.output_dir
        else debate_run_dir(args.predebate_dir, "s2mad", cfg["n"], args.d)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir, args.verbose)
    log.info("Output dir: %s", out_dir)
    log.info("Resolved config: %s", cfg)

    items = load_predebate(args.predebate_dir, only_non_unanimous=args.only_non_unanimous)
    if args.limit:
        items = items[: args.limit]
    done = already_done(out_dir)
    pending = [it for it in items if it[0]["id"] not in done]
    log.info("Total: %d  Done: %d  Pending: %d", len(items), len(done), len(pending))
    if not pending:
        log.info("Nothing to do; all queries already processed.")
        return

    header_variant = args.peer_header or ("math_full" if cfg["task"] == "math" else "mc_full")
    header = pick_header(cfg["task"], header_variant)
    log.info("Peer header variant: %s", header_variant)

    api_key = get_api_key()
    outer_sem = asyncio.Semaphore(args.concurrent_queries)
    async with BedrockClient(api_key, concurrent_requests=args.concurrent_requests) as client:
        pbar = tqdm(total=len(pending), unit="q")

        async def run(item):
            query, predebate = item
            async with outer_sem:
                try:
                    result = await run_one_question(client, query, predebate, cfg, args, header)
                    write_debate_result(out_dir, query["id"], result)
                    pbar.set_postfix(
                        tok=f"{result['total_input_tokens']}in/{result['total_output_tokens']}out"
                    )
                    log.debug("done %s", query["id"])
                except Exception as e:
                    pbar.write(f"ERROR [{query['id']}]: {type(e).__name__}: {e}")
                    log.exception("Failed on %s", query["id"])
                finally:
                    pbar.update(1)

        await asyncio.gather(*[run(item) for item in pending])
        pbar.close()
    log.info("Run complete.")


if __name__ == "__main__":
    asyncio.run(main())
