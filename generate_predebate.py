import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from api_client import BedrockClient, build_debate_message
from credentials import get_api_key
from data_loader import DATASETS, already_done, load_queries, run_dir
from math_canonicalizer import canon, cluster_answers
from prompt_template import QUERY_TEMPLATE_MATH, QUERY_TEMPLATE_MC

MODELS = {
    "gpt-oss-120b": "openai.gpt-oss-120b",
    "deepseek-v3.1": "deepseek.v3.1",
    "qwen3-235b": "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen3-32b": "qwen.qwen3-32b-v1:0",
}

TEMPLATES = {"math": QUERY_TEMPLATE_MATH, "mc": QUERY_TEMPLATE_MC}

log = logging.getLogger("predebate")


def parse_args():
    p = argparse.ArgumentParser(description="Generate pre-debate (round-0) responses for SVR-MAD.")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--n", type=int, default=6, help="Number of independent agents per question.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0, dest="top_p")
    p.add_argument("--top-k", type=int, default=40, dest="top_k")
    p.add_argument("--max-tokens", type=int, default=16384, dest="max_tokens")
    p.add_argument("--seed-base", type=int, default=None, dest="seed_base",
                   help="Agent i gets seed=seed_base+i; omit for unseeded sampling.")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                   default=None, dest="reasoning_effort")
    p.add_argument("--concat-reasoning", action="store_true", dest="concat_reasoning",
                   help="Also emit self_round.debate_message = reasoning + content concatenated.")
    p.add_argument("--convert-math-answers", action="store_true", dest="convert_math_answers",
                   help="Math only: cluster boxed_answers by math equivalence and emit "
                        "self_round.parsed_math_answer (canon(gold) for the gold-equivalent "
                        "cluster, lex-min canon otherwise). Required for math; no-op for MC.")
    p.add_argument("--concurrent-queries", type=int, default=3, dest="concurrent_queries")
    p.add_argument("--concurrent-requests", type=int, default=20, dest="concurrent_requests")
    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N queries (smoke testing).")
    p.add_argument("--output-dir", default=None, dest="output_dir",
                   help="Override the default runs/{dataset}/{model}/predebate_n{N}/ path.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def setup_logging(out_dir, verbose):
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "predebate_run.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.handlers = [sh, fh]


async def generate_one(client, query, args, model_api_id, template, task):
    msgs = [
        [{"role": "user", "content": template.format(Question=query["question"])}]
        for _ in range(args.n)
    ]
    seeds = [None if args.seed_base is None else args.seed_base + i for i in range(args.n)]
    self_rounds = await asyncio.gather(*[
        client.chat(
            model=model_api_id,
            messages=msgs[i],
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            seed=seeds[i],
            reasoning_effort=args.reasoning_effort,
        )
        for i in range(args.n)
    ])

    # Math + --convert-math-answers: add `parsed_math_answer` alongside the
    # raw `boxed_answer`. The parsed form comes from `cluster_answers`:
    # boxed_answers equivalent (via sympy / fraction / set / etc.) to gold
    # collapse to `canon(gold)`; remaining clusters collapse to the
    # lex-min `canon(member)` over their cluster. Downstream debate code
    # uses this for equality / cross filtering / commit checks. MC and
    # math-without-the-flag store only `boxed_answer`.
    do_convert = args.convert_math_answers and task == "math"
    parsed_gt = canon(query["answer"]) if do_convert else query["answer"]
    if do_convert:
        raws = [sr.get("boxed_answer") for sr in self_rounds]
        mapping, _ = cluster_answers(raws, query["answer"])
        for sr in self_rounds:
            ans = sr.get("boxed_answer")
            sr["parsed_math_answer"] = mapping.get(ans) if ans is not None else None

    agents = []
    for i, sr in enumerate(self_rounds):
        if args.concat_reasoning:
            sr = {**sr, "debate_message": build_debate_message(sr)}
        agents.append({"agent_id": i, "self_round": sr})
    return {
        "query_id": query["id"],
        "question": query["question"],
        "ground_truth_answer": query["answer"],
        "parsed_ground_truth_answer": parsed_gt,
        "extra": query["extra"],
        "config": {
            "model": args.model,
            "model_api_id": model_api_id,
            "dataset": args.dataset,
            "task": task,
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "seed_base": args.seed_base,
            "reasoning_effort": args.reasoning_effort,
            "concat_reasoning": args.concat_reasoning,
            "convert_math_answers": args.convert_math_answers,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input_tokens": sum(sr["input_tokens"] for sr in self_rounds),
        "total_output_tokens": sum(sr["output_tokens"] for sr in self_rounds),
        "agents": agents,
    }


def write_atomic(out_dir, qid, payload):
    tmp = out_dir / f"{qid}.json.tmp"
    final = out_dir / f"{qid}.json"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, final)


async def main():
    args = parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else run_dir(args.dataset, args.model, args.n)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir, args.verbose)
    log.info("Output dir: %s", out_dir)

    task = DATASETS[args.dataset]["task"]
    template = TEMPLATES[task]
    model_api_id = MODELS[args.model]
    api_key = get_api_key()

    queries = load_queries(args.dataset, limit=args.limit)
    done = already_done(out_dir)
    pending = [q for q in queries if q["id"] not in done]
    log.info("Total: %d  Done: %d  Pending: %d", len(queries), len(done), len(pending))
    if not pending:
        log.info("Nothing to do; all queries already processed.")
        return

    outer_sem = asyncio.Semaphore(args.concurrent_queries)
    async with BedrockClient(api_key, concurrent_requests=args.concurrent_requests) as client:
        pbar = tqdm(total=len(pending), unit="q")

        async def run(q):
            async with outer_sem:
                try:
                    result = await generate_one(client, q, args, model_api_id, template, task)
                    write_atomic(out_dir, q["id"], result)
                    pbar.set_postfix(
                        tok=f"{result['total_input_tokens']}in/{result['total_output_tokens']}out"
                    )
                    log.debug("done %s", q["id"])
                except Exception as e:
                    pbar.write(f"ERROR [{q['id']}]: {type(e).__name__}: {e}")
                    log.exception("Failed on %s", q["id"])
                finally:
                    pbar.update(1)

        await asyncio.gather(*[run(q) for q in pending])
        pbar.close()
    log.info("Run complete.")


if __name__ == "__main__":
    asyncio.run(main())
