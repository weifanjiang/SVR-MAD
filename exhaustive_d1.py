"""Exhaustive d=1 substrate: for every (receiver, peer) pair, fire one
single-peer probe and record the post-debate snapshot.
--reuse-debate-outcome <dir>: pull matching probes from a prior run."""

import argparse
import asyncio
import json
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

log = logging.getLogger("exhaustive_d1")


def parse_args():
    p = argparse.ArgumentParser(description="Exhaustive d=1 probes: every (receiver, peer) pair.")
    p.add_argument("--predebate-dir", required=True, dest="predebate_dir")
    p.add_argument("--include-reasoning", action="store_true", dest="include_reasoning",
                   help="Peer messages use build_debate_message (reasoning + content).")
    p.add_argument("--only-non-unanimous", action="store_true", dest="only_non_unanimous",
                   help="Skip queries where all round-0 boxed answers agree.")
    p.add_argument("--convert-math-answers", action="store_true", dest="convert_math_answers",
                   help="Math only: maintain a per-question cluster mapping so each probe "
                        "snapshot carries parsed_math_answer.")
    p.add_argument("--peer-header",
                   choices=list(["math_full", "math_full_strong", "mc_full", "mc_full_strong"]),
                   default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None, dest="top_p")
    p.add_argument("--top-k", type=int, default=None, dest="top_k")
    p.add_argument("--max-tokens", type=int, default=None, dest="max_tokens")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                   default=None, dest="reasoning_effort")
    p.add_argument("--seed-base", type=int, default=None, dest="seed_base",
                   help="Per-call seed = seed_base + receiver*100 + peer; omit for unseeded.")
    p.add_argument("--reuse-debate-outcome", default=None, dest="reuse_debate_outcome",
                   help="Optional run directory to reuse single-peer post-debate snapshots "
                        "from. Adaptively reads rounds[].peers_received_from (length 1), "
                        "probes[], or debates[] paths (depth 1). Matched (qid, receiver, "
                        "peer) probes skip the LLM call.")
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
    fh = logging.FileHandler(out_dir / "exhaustive_d1_run.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.handlers = [sh, fh]


def build_reuse_lookup(reuse_dir):
    """Returns {(query_id, receiver, peer): post_debate_snapshot} for every
    single-peer interaction found in `reuse_dir`. Handles three schemas:
    rounds[r].peers_received_from (only when length == 1), probes[] (already
    single-peer), and debates[] with depth == 1 (exhaustive_mr style).
    Sources with no single-peer entries return an empty lookup."""
    lookup = {}
    src = Path(reuse_dir)
    if not src.exists():
        log.warning("reuse-debate-outcome dir %s does not exist", src)
        return lookup
    files = sorted(src.glob("*.json"))
    skipped_multi = 0
    for f in files:
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        qid = d.get("query_id")
        if qid is None:
            continue
        for ag in d.get("agents", []):
            i = ag.get("agent_id")
            if i is None:
                continue
            for r in ag.get("rounds", []) or []:
                peers = r.get("peers_received_from") or []
                snap = r.get("post_debate_snapshot")
                if snap is None:
                    continue
                if len(peers) == 1:
                    lookup[(qid, i, peers[0])] = snap
                elif len(peers) > 1:
                    skipped_multi += 1
            for pr in ag.get("probes", []) or []:
                j = pr.get("peer_id")
                snap = pr.get("post_debate_snapshot")
                if j is not None and snap is not None:
                    lookup[(qid, i, j)] = snap
            for e in ag.get("debates", []) or []:
                if e.get("depth") != 1:
                    continue
                path = e.get("path", [])
                snap = e.get("post_debate_snapshot")
                if isinstance(path, list) and len(path) == 1 and snap is not None:
                    lookup[(qid, i, path[0])] = snap
    log.info("reuse lookup: %d single-peer probes loaded from %s "
             "(skipped %d multi-peer rounds)", len(lookup), src, skipped_multi)
    return lookup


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


async def run_one_question(client, query, predebate, cfg, args, header, reuse_lookup):
    n = cfg["n"]
    template = TEMPLATES[cfg["task"]]
    base_msg = template.format(Question=query["question"])
    self_rounds = [ag["self_round"] for ag in predebate["agents"][:n]]

    gt = query["answer"]
    do_convert = args.convert_math_answers and cfg["task"] == "math"
    parsed_gt = canon(gt) if do_convert else gt
    canonicalizer = (
        MathCanonicalizer(gt, seed=[sr.get("boxed_answer") for sr in self_rounds])
        if do_convert else None
    )

    async def fire_probe(receiver, peer):
        if reuse_lookup is not None:
            snap = reuse_lookup.get((query["id"], receiver, peer))
            if snap is not None:
                if do_convert and snap.get("boxed_answer") is not None:
                    snap["parsed_math_answer"] = canonicalizer.add(snap.get("boxed_answer"))
                return snap
        peer_block = build_peer_block(
            [(peer, peer_message(self_rounds[peer], include_reasoning=args.include_reasoning))],
            header,
        )
        msgs = [
            {"role": "user", "content": base_msg},
            {"role": "assistant", "content": self_rounds[receiver].get("content") or ""},
            {"role": "user", "content": peer_block},
        ]
        seed = None if args.seed_base is None else args.seed_base + receiver * 100 + peer
        snap = await client.chat(
            model=cfg["model_api_id"],
            messages=msgs,
            temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
            max_tokens=cfg["max_tokens"], seed=seed,
            reasoning_effort=cfg["reasoning_effort"],
        )
        if do_convert:
            snap["parsed_math_answer"] = canonicalizer.add(snap.get("boxed_answer"))
        return snap

    pairs = [(A, p) for A in range(n) for p in range(n) if p != A]
    snaps = await asyncio.gather(*[fire_probe(A, p) for A, p in pairs])
    snap_by_pair = dict(zip(pairs, snaps))

    # Re-stamp every probe's parsed_math_answer from the canonicalizer's final
    # mapping (cluster canonicals may have shifted as later probes added members).
    if do_convert:
        for snap in snaps:
            ans = snap.get("boxed_answer")
            if ans is not None:
                snap["parsed_math_answer"] = canonicalizer.mapping.get(ans)

    total_in = sum(s.get("input_tokens", 0) for s in snaps)
    total_out = sum(s.get("output_tokens", 0) for s in snaps)

    agents = []
    for i in range(n):
        probes = [
            {"peer_id": p, "post_debate_snapshot": snap_by_pair[(i, p)]}
            for p in range(n) if p != i
        ]
        agents.append({"agent_id": i, "probes": probes})

    return {
        "query_id": query["id"],
        "question": query["question"],
        "ground_truth_answer": gt,
        "parsed_ground_truth_answer": parsed_gt,
        "extra": query["extra"],
        "algorithm": "exhaustive_d1",
        "predebate_dir": args.predebate_dir,
        "config": {
            **cfg,
            "include_reasoning": args.include_reasoning,
            "only_non_unanimous": args.only_non_unanimous,
            "peer_header_variant": args.peer_header,
            "seed_base": args.seed_base,
            "convert_math_answers": args.convert_math_answers,
            "reuse_debate_outcome": args.reuse_debate_outcome,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "agents": agents,
    }


async def main():
    args = parse_args()
    pre_cfg = read_predebate_config(args.predebate_dir)
    cfg = resolve_config(args, pre_cfg)

    out_dir = (
        Path(args.output_dir) if args.output_dir
        else debate_run_dir(args.predebate_dir, "exhaustive_d1", cfg["n"], 1)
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

    reuse_lookup = build_reuse_lookup(args.reuse_debate_outcome) \
        if args.reuse_debate_outcome else None

    api_key = get_api_key()
    outer_sem = asyncio.Semaphore(args.concurrent_queries)
    async with BedrockClient(api_key, concurrent_requests=args.concurrent_requests) as client:
        pbar = tqdm(total=len(pending), unit="q")

        async def run(item):
            query, predebate = item
            async with outer_sem:
                try:
                    result = await run_one_question(
                        client, query, predebate, cfg, args, header, reuse_lookup)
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
