# SVR-MAD

Code implementation for paper **SVR-MAD: A Bayesian-Inspired Framework for Posterior-Guided Multi-Agent Debate**.

## Setup

Our implementation uses AWS-Bedrock. Make an `api-keys.json` under repository root as:
```
{
  "AWS_BEDROCK_API": "<paste your Bedrock Mantle token here>"
}
```

## Datasets

Source datasets are under `data/`:

- **IMO-AnswerBench** (~400 problems): download <https://github.com/google-deepmind/superhuman/blob/main/imobench/answerbench_v2.csv> and place it at `data/imobench/answerbench_v2.csv`.
- **HLE** (~424 text-only multiple-choice non-math problems): gated on HuggingFace. Accept terms at <https://huggingface.co/datasets/cais/hle>, then:
  ```bash
  cd data && python download_hle.py
  ```
  This writes `data/hle/text_mc_nomath.csv`.

All debate runners accept `--only-non-unanimous` to skip questions whose round-0 answers already agree across the N agents.

---

## 1. Generate run JSONs

Please contact the authors for existing run logs. To regenerate from scratch (require Bedrock API calls), follow below steps in order:

### Pre-debate (round 0)

```bash
python generate_predebate.py --model gpt-oss-120b  --dataset imobench --n 6 --seed-base 0
python generate_predebate.py --model gpt-oss-120b  --dataset hle      --n 6 --seed-base 0 --concat-reasoning
python generate_predebate.py --model deepseek-v3.1 --dataset imobench --n 6 --seed-base 0 --reasoning-effort medium
python generate_predebate.py --model deepseek-v3.1 --dataset hle      --n 6 --seed-base 0 --reasoning-effort medium --concat-reasoning
```

### Baselines (SID, S2-MAD, GroupDebate)

```bash
# gpt-oss x IMO
for algo in sid_a2a s2_mad; do
    python $algo.py --predebate-dir runs/imobench/gpt-oss-120b/predebate_n6 --d 2 --convert-math-answers
done
python groupdebate.py --predebate-dir runs/imobench/gpt-oss-120b/predebate_n6 --d 2 --groups 3,3 --convert-math-answers

# gpt-oss x HLE
for algo in sid_a2a s2_mad; do
    python $algo.py --predebate-dir runs/hle/gpt-oss-120b/predebate_n6 --d 2 --include-reasoning
done
python groupdebate.py --predebate-dir runs/hle/gpt-oss-120b/predebate_n6 --d 2 --groups 3,3 --include-reasoning

# DeepSeek x IMO
for algo in sid_a2a s2_mad; do
    python $algo.py --predebate-dir runs/imobench/deepseek-v3.1/predebate_n6 --d 2 --peer-header math_full_strong --convert-math-answers
done
python groupdebate.py --predebate-dir runs/imobench/deepseek-v3.1/predebate_n6 --d 2 --groups 3,3 --peer-header math_full_strong --convert-math-answers

# DeepSeek x HLE
for algo in sid_a2a s2_mad; do
    python $algo.py --predebate-dir runs/hle/deepseek-v3.1/predebate_n6 --d 2 --include-reasoning --peer-header mc_full_strong
done
python groupdebate.py --predebate-dir runs/hle/deepseek-v3.1/predebate_n6 --d 2 --groups 3,3 --include-reasoning --peer-header mc_full_strong
```

### SVR-MAD

```bash
# gpt-oss x IMO
python svr_mad.py --predebate-dir runs/imobench/gpt-oss-120b/predebate_n6 \
    --P 2 --prior-signal perplexity \
    --tiebreak layered_mv --convert-math-answers

# gpt-oss x HLE
python svr_mad.py --predebate-dir runs/hle/gpt-oss-120b/predebate_n6 \
    --P 2 --prior-signal perplexity \
    --tiebreak layered_mv --include-reasoning

# DeepSeek x IMO
python svr_mad.py --predebate-dir runs/imobench/deepseek-v3.1/predebate_n6 \
    --P 3 --prior-signal min_logprob \
    --peer-header math_full_strong --tiebreak layered_mv --convert-math-answers

# DeepSeek x HLE
python svr_mad.py --predebate-dir runs/hle/deepseek-v3.1/predebate_n6 \
    --P 3 --prior-signal min_logprob \
    --peer-header mc_full_strong --tiebreak layered_mv --include-reasoning
```

### Exhaustive d=1 substrate (needed by motivation + ablation figures)

```bash
python exhaustive_d1.py --predebate-dir runs/imobench/gpt-oss-120b/predebate_n6 --convert-math-answers
python exhaustive_d1.py --predebate-dir runs/hle/gpt-oss-120b/predebate_n6      --include-reasoning
python exhaustive_d1.py --predebate-dir runs/imobench/deepseek-v3.1/predebate_n6 \
    --peer-header math_full_strong --convert-math-answers
python exhaustive_d1.py --predebate-dir runs/hle/deepseek-v3.1/predebate_n6 \
    --peer-header mc_full_strong --include-reasoning
```

`--reuse-debate-outcome <svr_mad_run_dir>` reuses each receiver-peer probe SVR-MAD already fired, so only the remaining (i, j) pairs incur LLM calls.

### Additional evaluations

**Alternative GroupDebate configuration (2,2,2):**

```bash
python groupdebate.py --predebate-dir runs/imobench/gpt-oss-120b/predebate_n6 --d 2 --groups 2,2,2 \
    --output-dir runs/imobench/gpt-oss-120b/groupdebate_n6d2_g222 --convert-math-answers

python groupdebate.py --predebate-dir runs/hle/gpt-oss-120b/predebate_n6 --d 2 --groups 2,2,2 \
    --output-dir runs/hle/gpt-oss-120b/groupdebate_n6d2_g222 --include-reasoning

python groupdebate.py --predebate-dir runs/imobench/deepseek-v3.1/predebate_n6 --d 2 --groups 2,2,2 \
    --output-dir runs/imobench/deepseek-v3.1/groupdebate_n6d2_g222 \
    --peer-header math_full_strong --convert-math-answers

python groupdebate.py --predebate-dir runs/hle/deepseek-v3.1/predebate_n6 --d 2 --groups 2,2,2 \
    --output-dir runs/hle/deepseek-v3.1/groupdebate_n6d2_g222 \
    --peer-header mc_full_strong --include-reasoning
```

**Preliminary evaluation on Qwen3 backbones:** These cover IMO-AnswerBench with 4 agents per question.

```bash
python generate_predebate.py --model qwen3-235b --dataset imobench --n 4 --convert-math-answers
python generate_predebate.py --model qwen3-32b  --dataset imobench --n 4 --max-tokens 8192 --convert-math-answers

python svr_mad.py --predebate-dir runs/imobench/qwen3-235b/predebate_n4 \
    --P 3 --prior-signal min_logprob \
    --tiebreak layered_mv --convert-math-answers

python svr_mad.py --predebate-dir runs/imobench/qwen3-32b/predebate_n4 \
    --P 3 --prior-signal min_logprob \
    --tiebreak layered_mv --convert-math-answers
```

---

## 2. Headline evaluation

```bash
python evaluate_runs.py
```

Expected output:

```
LLM             Method                IMO NComm   IMO Tok   IMO Acc   HLE NComm   HLE Tok   HLE Acc
------------------------------------------------------------------------------------------------------

GPT-OSS-120B    Self Consistency           0.00     45.41    36.70%        0.00     14.12    13.86%
GPT-OSS-120B    GroupDebate               19.37    164.14    41.75%       18.40    111.01    20.22%
GPT-OSS-120B    SID-ET (sk 60/70)         17.47     85.51    38.72%       12.81     39.57    17.23%
GPT-OSS-120B    S2-MAD                    22.75    131.44    42.09%       14.04     67.74    20.97%
GPT-OSS-120B    SVR-MAD                    5.64     82.05    42.76%        7.31     39.07    21.35%

DeepSeek-V3.1   Self Consistency           0.00     20.22    31.77%        0.00      9.77    14.13%
DeepSeek-V3.1   GroupDebate               19.81    234.56    40.13%       19.58    108.72    14.86%
DeepSeek-V3.1   SID-ET (sk 50/60)         19.97    103.04    33.78%       16.63     33.74    14.13%
DeepSeek-V3.1   S2-MAD                    20.85    154.66    36.79%       18.70     71.69    16.67%
DeepSeek-V3.1   SVR-MAD                    8.93     91.66    41.47%        5.28     30.33    16.67%
```

---

## 3. Additional analysis

**Motivation figure:**

```bash
python plot_motivation.py        # figures/motivation.{pdf,png}
```
![motivation](figures/motivation.png)

**Accuracy on hard problems:**

```bash
python plot_tail_acc.py          # figures/tail-acc.{pdf,png}
```
![tail-acc](figures/tail-acc.png)

**SVR signal ablation:**

```bash
python ablations.py  # figures/ablation.{pdf,png}
```
![ablation](figures/ablation.png)

**GroupDebate additional configurations:**

```bash
python3 evaluate_grouping.py
```

Expected output:

```
GPT-OSS-120B / IMO   n=297
  GroupDebate (3,3)     NComm= 19.37  Tok(K)= 164.14  Acc= 41.75%
  GroupDebate (2,2,2)   NComm= 17.05  Tok(K)= 150.66  Acc= 40.40%
  SVR-MAD               NComm=  5.64  Tok(K)=  82.05  Acc= 42.76%

GPT-OSS-120B / HLE   n=267
  GroupDebate (3,3)     NComm= 18.40  Tok(K)= 111.01  Acc= 20.22%
  GroupDebate (2,2,2)   NComm= 16.00  Tok(K)=  76.56  Acc= 19.10%
  SVR-MAD               NComm=  7.31  Tok(K)=  39.07  Acc= 21.35%

DeepSeek-V3.1 / IMO   n=299
  GroupDebate (3,3)     NComm= 19.81  Tok(K)= 234.56  Acc= 40.13%
  GroupDebate (2,2,2)   NComm= 17.38  Tok(K)= 178.44  Acc= 37.12%
  SVR-MAD               NComm=  8.93  Tok(K)=  91.66  Acc= 41.47%

DeepSeek-V3.1 / HLE   n=276
  GroupDebate (3,3)     NComm= 19.58  Tok(K)= 108.72  Acc= 14.86%
  GroupDebate (2,2,2)   NComm= 18.87  Tok(K)= 100.40  Acc= 14.49%
  SVR-MAD               NComm=  5.28  Tok(K)=  30.33  Acc= 16.67%
```

**Preliminary evaluation for Qwen3 family:**

```bash
python3 evaluate_qwen3.py
```

Expected output:

```
Qwen3-235B / IMO   n=197
  Self Consistency   NComm=  0.00  Tok(K)=  39.67  Acc= 28.93%
  SVR-MAD            NComm=  6.64  Tok(K)= 187.40  Acc= 34.52%

Qwen3-32B / IMO   n=365
  Self Consistency   NComm=  0.00  Tok(K)=  10.63  Acc= 16.99%
  SVR-MAD            NComm=  6.04  Tok(K)=  48.85  Acc= 15.34%
```

**Statistical significance of evaluation results:**

```bash
python3 significance.py
```

Expected output:

```
GPT-OSS-120B / IMO   n=297  (SID-ET skip 60%)
  vs Self Consistency  dacc=+6.06  CI95=[ +2.02,+10.10]  b= 28 c= 10  p=0.005098
  vs GroupDebate       dacc=+1.01  CI95=[ -2.69, +4.38]  b= 16 c= 13  p=0.7111
  vs SID-ET            dacc=+4.04  CI95=[ +0.00, +8.08]  b= 25 c= 13  p=0.07295
  vs S2-MAD            dacc=+0.67  CI95=[ -3.03, +4.38]  b= 17 c= 15  p=0.8601

GPT-OSS-120B / HLE   n=267  (SID-ET skip 70%)
  vs Self Consistency  dacc=+7.49  CI95=[ +3.37,+11.99]  b= 28 c=  8  p=0.001193
  vs GroupDebate       dacc=+1.12  CI95=[ -2.62, +4.87]  b= 14 c= 11  p=0.69
  vs SID-ET            dacc=+4.12  CI95=[ +0.00, +8.24]  b= 22 c= 11  p=0.08014
  vs S2-MAD            dacc=+0.37  CI95=[ -3.75, +4.49]  b= 15 c= 14  p=1

DeepSeek-V3.1 / IMO   n=299  (SID-ET skip 50%)
  vs Self Consistency  dacc=+9.70  CI95=[ +5.35,+14.05]  b= 37 c=  8  p=1.537e-05
  vs GroupDebate       dacc=+1.34  CI95=[ -2.34, +5.02]  b= 18 c= 14  p=0.5966
  vs SID-ET            dacc=+7.69  CI95=[ +3.68,+12.04]  b= 33 c= 10  p=0.0006061
  vs S2-MAD            dacc=+4.68  CI95=[ +0.67, +9.03]  b= 28 c= 14  p=0.04356

DeepSeek-V3.1 / HLE   n=276  (SID-ET skip 60%)
  vs Self Consistency  dacc=+2.54  CI95=[ -1.09, +6.16]  b= 18 c= 11  p=0.2649
  vs GroupDebate       dacc=+1.81  CI95=[ -1.45, +5.43]  b= 14 c=  9  p=0.4049
  vs SID-ET            dacc=+2.54  CI95=[ -1.09, +6.16]  b= 18 c= 11  p=0.2649
  vs S2-MAD            dacc=+0.00  CI95=[ -3.99, +3.99]  b= 16 c= 16  p=1

POOLED   n=1139
  vs Self Consistency  dacc=+6.50  CI95=[ +4.48, +8.52]  b=111 c= 37  p=8.747e-10
  vs GroupDebate       dacc=+1.32  CI95=[ -0.44, +3.07]  b= 62 c= 47  p=0.1797
  vs SID-ET            dacc=+4.65  CI95=[ +2.63, +6.67]  b= 98 c= 45  p=1.102e-05
  vs S2-MAD            dacc=+1.49  CI95=[ -0.44, +3.51]  b= 76 c= 59  p=0.1683
```

**Sensitivity to prior signal choices**

```
python3 prior_sensitivity.py
```

Expected output:

```
GPT-OSS-120B  / IMO  n=297   smallest McNemar p=0.227   dNComm=5.7%   dTok=4.3%
GPT-OSS-120B  / HLE  n=267   smallest McNemar p=0.453   dNComm=1.6%   dTok=3.5%
DeepSeek-V3.1 / IMO  n=299   smallest McNemar p=0.065   dNComm=5.3%   dTok=8.7%
DeepSeek-V3.1 / HLE  n=276   smallest McNemar p=1.000   dNComm=8.1%   dTok=9.6%
```

**Greedy bias:**

```
python3 greedy_bias.py
```

Expected output:

```
GPT-OSS-120B  / IMO  receivers= 892   mean(greedy - full) -0.048   greedy <= full 82.6%   accept_agrees 93.8%
GPT-OSS-120B  / HLE  receivers=1091   mean(greedy - full) -0.005   greedy <= full 87.4%   accept_agrees 97.1%
DeepSeek-V3.1 / IMO  receivers= 982   mean(greedy - full) +0.009   greedy <= full 77.2%   accept_agrees 95.7%
DeepSeek-V3.1 / HLE  receivers= 616   mean(greedy - full) +0.002   greedy <= full 86.4%   accept_agrees 94.0%
```

**Validating SVR assumption: correct agents more likely to retain answers upon challenge**

```
python3 svr_validation.py
```

Expected output:

```
GPT-OSS-120B  / IMO  receivers=1758   P(correct|SVR=1) 70.3% (n= 465)   P(correct|SVR<1) 14.5% (n=1293)   ratio 4.8x
DeepSeek-V3.1 / IMO  receivers=1783   P(correct|SVR=1) 57.1% (n= 431)   P(correct|SVR<1) 15.4% (n=1352)   ratio 3.7x
```

**Scaling the number of agents:**

```
python3 agent_scaling.py
```

Expected output:

```
N  all-to-all   GPT-OSS/IMO   GPT-OSS/HLE  DeepSeek/IMO  DeepSeek/HLE
3           6          2.57          2.75          2.85          2.00
4          12          3.76          4.45          5.85          3.64
5          20          4.79          6.12          7.26          4.62
6          30          5.64          7.31          8.93          5.28
```

**Sensitivity of sender selection metric:**

```
python3 peer_sensitivity.py
```

Expected output:

```
GPT-OSS-120B  / IMO  n=297   dacc=-0.34 pp  win=1 loss=2  p=1.000   dNComm=-0.1%  dTok=-0.3%
GPT-OSS-120B  / HLE  n=267   dacc=+0.00 pp  win=1 loss=1  p=1.000   dNComm=+0.3%  dTok=+0.4%
DeepSeek-V3.1 / IMO  n=299   dacc=+0.00 pp  win=1 loss=1  p=1.000   dNComm=+0.0%  dTok=+0.0%
DeepSeek-V3.1 / HLE  n=276   dacc=+0.36 pp  win=1 loss=0  p=1.000   dNComm=+0.0%  dTok=-0.2%
```
