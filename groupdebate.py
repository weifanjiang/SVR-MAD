"""GroupDebate: partition agents into groups. Per round, each agent runs
an intra phase (full debate messages with in-group peers) followed by an
inter phase (\\boxed{answer} only from out-of-group peers)."""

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
from peer_msg import build_belief_block, build_peer_block, peer_message, pick_header
from prompt_template import QUERY_TEMPLATE_MATH, QUERY_TEMPLATE_MC

TEMPLATES = {"math": QUERY_TEMPLATE_MATH, "mc": QUERY_TEMPLATE_MC}

log = logging.getLogger("groupdebate")


def parse_groups(spec, n):
    sizes = [int(x) for x in spec.split(",") if x.strip()]
    if sum(sizes) != n:
        raise ValueError(f"group sizes {sizes} sum to {sum(sizes)}, expected n={n}")
    groups, start = [], 0
    for sz in sizes:
        groups.append(list(range(start, start + sz)))
        start += sz
    return groups


def parse_args():
    p = argparse.ArgumentParser(description="GroupDebate: intra-group full + inter-group answer-only.")
    p.add_argument("--predebate-dir", required=True, dest="predebate_dir")
    p.add_argument("--d", type=int, default=2, help="Number of debate rounds (default 2).")
    p.add_argument("--groups", default="3,3",
                   help="Comma-separated group sizes. Must sum to n. Default '3,3'.")
    p.add_argument("--include-reasoning", action="store_true", dest="include_reasoning",
                   help="Peer messages (intra-group only) use build_debate_message.")
    p.add_argument("--only-non-unanimous", action="store_true", dest="only_non_unanimous",
                   help="Skip queries where all round-0 boxed answers agree.")
    p.add_argument("--convert-math-answers", action="store_true", dest="convert_math_answers",
                   help="Math only: emit parsed_math_answer on every snapshot via a "
                        "per-question cluster mapping.")
    p.add_argument("--peer-header",
                   choices=["math_full", "math_full_strong", "mc_full", "mc_full_strong"],
                   default=None,
                   help="Override the intra-group peer-header variant. Inter-group always uses "
                        "the answer-only belief header.")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None, dest="top_p")
    p.add_argument("--top-k", type=int, default=None, dest="top_k")
    p.add_argument("--max-tokens", type=int, default=None, dest="max_tokens")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                   default=None, dest="reasoning_effort")
    p.add_argument("--seed-base", type=int, default=None, dest="seed_base",
                   help="Per-call seed = seed_base + agent_i*200 + round*2 + phase; "
                        "omit for unseeded.")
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
    fh = logging.FileHandler(out_dir / "groupdebate_run.log")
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


async def run_one_question(client, query, predebate, cfg, args, intra_header, groups):
    n = cfg["n"]
    agent_group = {a: gi for gi, g in enumerate(groups) for a in g}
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
    parsed_gt = canon(gt) if do_convert else gt
    if do_convert:
        canonicalizer = MathCanonicalizer(gt, seed=[sr.get("boxed_answer") for sr in self_rounds])
    else:
        canonicalizer = None

    rounds_per_agent = [[] for _ in range(n)]
    total_in = 0
    total_out = 0

    for r in range(1, args.d + 1):
        # --- intra-group phase ---
        intra_peers = [[j for j in groups[agent_group[i]] if j != i] for i in range(n)]
        intra_blocks = [None] * n
        for i in range(n):
            if intra_peers[i]:
                items = [
                    (j, peer_message(current[j], include_reasoning=args.include_reasoning))
                    for j in intra_peers[i]
                ]
                intra_blocks[i] = build_peer_block(items, intra_header)

        async def intra_call(i):
            seed = None if args.seed_base is None else args.seed_base + i * 200 + r * 2
            return await client.chat(
                model=cfg["model_api_id"],
                messages=convos[i] + [{"role": "user", "content": intra_blocks[i]}],
                temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                max_tokens=cfg["max_tokens"], seed=seed,
                reasoning_effort=cfg["reasoning_effort"],
            )

        active_intra = [i for i in range(n) if intra_blocks[i] is not None]
        intra_snaps = {}
        if active_intra:
            results = await asyncio.gather(*[intra_call(i) for i in active_intra])
            for i, snap in zip(active_intra, results):
                if do_convert:
                    snap["parsed_math_answer"] = canonicalizer.add(snap.get("boxed_answer"))
                intra_snaps[i] = snap
                total_in += snap.get("input_tokens", 0)
                total_out += snap.get("output_tokens", 0)

        # --- inter-group phase ---
        latest = [intra_snaps.get(i, current[i]) for i in range(n)]
        inter_peers = [[j for j in range(n) if agent_group[j] != agent_group[i]]
                       for i in range(n)]
        inter_blocks = [None] * n
        for i in range(n):
            if inter_peers[i]:
                items = [(j, latest[j].get("boxed_answer")) for j in inter_peers[i]]
                inter_blocks[i] = build_belief_block(items)

        def inter_msgs(i):
            msgs = list(convos[i])
            if i in intra_snaps:
                msgs += [
                    {"role": "user", "content": intra_blocks[i]},
                    {"role": "assistant", "content": intra_snaps[i].get("content") or ""},
                ]
            msgs += [{"role": "user", "content": inter_blocks[i]}]
            return msgs

        async def inter_call(i):
            seed = None if args.seed_base is None else args.seed_base + i * 200 + r * 2 + 1
            return await client.chat(
                model=cfg["model_api_id"],
                messages=inter_msgs(i),
                temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                max_tokens=cfg["max_tokens"], seed=seed,
                reasoning_effort=cfg["reasoning_effort"],
            )

        active_inter = [i for i in range(n) if inter_blocks[i] is not None]
        inter_snaps = {}
        if active_inter:
            results = await asyncio.gather(*[inter_call(i) for i in active_inter])
            for i, snap in zip(active_inter, results):
                if do_convert:
                    snap["parsed_math_answer"] = canonicalizer.add(snap.get("boxed_answer"))
                inter_snaps[i] = snap
                total_in += snap.get("input_tokens", 0)
                total_out += snap.get("output_tokens", 0)

        # Record round; accumulate convos; update current.
        for i in range(n):
            rounds_per_agent[i].append({
                "round_idx": r,
                "intra_group_peers": intra_peers[i],
                "intra_group_snapshot": intra_snaps.get(i),
                "inter_group_peers": inter_peers[i],
                "post_debate_snapshot": inter_snaps.get(i),
            })
            if i in intra_snaps:
                convos[i] = convos[i] + [
                    {"role": "user", "content": intra_blocks[i]},
                    {"role": "assistant", "content": intra_snaps[i].get("content") or ""},
                ]
            if i in inter_snaps:
                convos[i] = convos[i] + [
                    {"role": "user", "content": inter_blocks[i]},
                    {"role": "assistant", "content": inter_snaps[i].get("content") or ""},
                ]
            # Next round's peer source = the latest snapshot we produced this round.
            if i in inter_snaps:
                current[i] = inter_snaps[i]
            elif i in intra_snaps:
                current[i] = intra_snaps[i]

    # Re-stamp parsed_math_answer from the final canonicalizer mapping.
    if do_convert:
        for rs in rounds_per_agent:
            for rec in rs:
                for key in ("intra_group_snapshot", "post_debate_snapshot"):
                    snap = rec.get(key)
                    if snap is None:
                        continue
                    ans = snap.get("boxed_answer")
                    if ans is not None:
                        snap["parsed_math_answer"] = canonicalizer.mapping.get(ans)

    return {
        "query_id": query["id"],
        "question": query["question"],
        "ground_truth_answer": gt,
        "parsed_ground_truth_answer": parsed_gt,
        "extra": query["extra"],
        "algorithm": "groupdebate",
        "predebate_dir": args.predebate_dir,
        "config": {
            **cfg,
            "d": args.d,
            "groups": groups,
            "include_reasoning": args.include_reasoning,
            "only_non_unanimous": args.only_non_unanimous,
            "peer_header_variant": args.peer_header,
            "seed_base": args.seed_base,
            "convert_math_answers": args.convert_math_answers,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "agents": [
            {"agent_id": i, "group_idx": agent_group[i], "rounds": rounds_per_agent[i]}
            for i in range(n)
        ],
    }


async def main():
    args = parse_args()
    pre_cfg = read_predebate_config(args.predebate_dir)
    cfg = resolve_config(args, pre_cfg)
    groups = parse_groups(args.groups, cfg["n"])

    out_dir = (
        Path(args.output_dir) if args.output_dir
        else debate_run_dir(args.predebate_dir, "groupdebate", cfg["n"], args.d)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir, args.verbose)
    log.info("Output dir: %s", out_dir)
    log.info("Resolved config: %s", cfg)
    log.info("Groups: %s", groups)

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
    intra_header = pick_header(cfg["task"], header_variant)
    log.info("Intra-group peer header: %s (inter-group always uses belief/answer-only)", header_variant)

    api_key = get_api_key()
    outer_sem = asyncio.Semaphore(args.concurrent_queries)
    async with BedrockClient(api_key, concurrent_requests=args.concurrent_requests) as client:
        pbar = tqdm(total=len(pending), unit="q")

        async def run(item):
            query, predebate = item
            async with outer_sem:
                try:
                    result = await run_one_question(client, query, predebate, cfg, args,
                                                    intra_header, groups)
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
