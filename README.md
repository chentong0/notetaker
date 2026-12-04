# NoteTaker

Code for **[Learning to Learn Experiential Knowledge](https://arxiv.org/abs/2612.06319)**.

Language models struggle to get better over a stream of tasks by learning from experience. Memory
harnesses help, but models tend to record task-specific details instead of the rules and procedures
that carry over to later tasks. NoteTaker instead *learns* the memory update policy. A frozen task
model reads a persistent notebook before each task, and a trained **notebook model** rewrites the
whole notebook after it. The notebook model is trained in two stages: SFT on a teacher's notebook
rewrites, then RL on short task streams, where each update is credited only with the rewards of the
later tasks it can influence.

![NoteTaker overview](assets/teaser.png)

## Layout

```text
notetaker/notebook.py      notebook-model prompt (paper C.2), output parsing, 16,384-byte budget
notetaker/llm.py           OpenAI-compatible chat client (task model, teacher, evaluation)
notetaker/envs/            one file per environment, each with its own task-agent loop
    alfworld.py            text ALFWorld, one admissible command per turn, 50 turns
    minigrid.py            BabyAI text interface with macro actions, 20 turns
    appworld.py            Python REPL against app APIs over AppWorld's env server, 20 turns
notetaker/stream.py        run streams with any notebook model (teacher data collection, evaluation)
sft/build_corpus.py        teacher records -> Slime chat corpus (reasoning + notebook as the target)
sft/train.sh               Slime SFT (train_async.py, sft_loss, loss on the assistant turn only)
rl/rollout.py              Slime generate hook: one trajectory of K updates -> K samples
rl/reward.py               Slime reward hook: per-group causal advantages instead of GRPO's baseline
rl/advantage.py            leave-one-out residual -> suffix sum over later updates -> group z-score
rl/train.sh                Slime RL (train.py, GRPO estimator + the two hooks, PPO-clip, no KL)
scripts/common.sh          Slime/Megatron paths, shared Megatron flags, Ray job submission
scripts/convert.sh         HuggingFace <-> Megatron torch_dist checkpoints
configs/qwen3.5-9b.sh      Megatron architecture flags for Qwen3.5-9B (Slime ships the 4B ones)
patches/                   one fix Slime needs for its SFT mode
streams/<env>.json         the paper's frozen evaluation streams (one file per benchmark)
tests/test_notetaker.py      CPU checks (advantage, parsing, both Slime hooks, corpus, MiniGrid)
```

## Setup

Training runs on [Slime](https://github.com/THUDM/slime), which calls this repo's rollout and reward hooks.
It needs a Slime install (with its Megatron-LM and SGLang) on a node with 8 GPUs; follow
Slime's own setup. Slime's SFT mode needs one fix that isn't upstream:

```bash
cd $SLIME && git apply /path/to/notetaker/patches/slime-sft-debug-train-only.patch
export SLIME=/path/to/slime MEGATRON=/path/to/Megatron-LM
```

Then install this repo's dependencies into the same Python environment. The rollout hook runs the
environments inside Slime's rollout process.

```bash
pip install -r requirements.txt
```

Environment-specific pieces:

- **MiniGrid**: included in `requirements.txt` (the pinned Minigrid commit provides every
  environment id used here, including the `-v1` ones).
- **ALFWorld**: `pip install alfworld` then `alfworld-download`, and `export ALFWORLD_DATA=...`.
  Train uses task types 1-3 and test uses the unseen types 4-6, each drawn from every source folder.
- **AppWorld**: install it in **its own virtualenv** (its dependencies clash with training), run
  `appworld install` and `appworld download data`, then start one environment server per parallel
  episode and point this code at them:

  ```bash
  export APPWORLD_ROOT=/path/to/appworld
  APPWORLD_PYTHON=/path/to/appworld/.venv/bin/python bash scripts/appworld_servers.sh 8 8000
  export APPWORLD_SERVERS=http://localhost:8000,...,http://localhost:8007   # the script prints this
  ```

  Each process hands its servers out one episode at a time, so concurrent processes (e.g. one per
  split) need disjoint `APPWORLD_SERVERS` lists.

Serve the frozen task model on GPUs that training doesn't use (another node, during RL). It runs greedy, with
thinking off and 4,096 tokens per response, except on ALFWorld, which thinks with 1,024 tokens per turn. The
reasoning parser keeps that thinking out of the reply the environment reads.

```bash
CUDA_VISIBLE_DEVICES=7 vllm serve Qwen/Qwen3.5-9B --port 8001 --served-model-name task --reasoning-parser qwen3
```

## 1. Collect teacher data

The teacher plays the notebook model on training streams (50 streams x 40 tasks, starting from an
empty notebook). Every update becomes one SFT example.

```bash
python -m notetaker.stream --env minigrid --split train --streams 50 --tasks 40 \
    --task-url http://localhost:8001/v1 --task-model task \
    --notebook-url https://<teacher-api>/v1 --notebook-model <teacher> --notebook-thinking none \
    --out data/minigrid_teacher.jsonl
```

Run it once per environment (`--env alfworld`, `--env appworld`).

## 2. SFT cold start

```bash
python -m sft.build_corpus data/minigrid_teacher.jsonl --out data/sft-minigrid.jsonl
bash scripts/convert.sh to-megatron /models/Qwen3.5-9B ckpt/base-mcore
HF=/models/Qwen3.5-9B REF=ckpt/base-mcore DATA=data/sft-minigrid.jsonl SAVE=ckpt/sft-mcore \
    bash sft/train.sh
bash scripts/convert.sh to-hf ckpt/sft-mcore /models/Qwen3.5-9B ckpt/sft-hf
```

The corpus builder skips teacher replies that hit the length limit or leave an empty notebook. The
settings follow the paper: global batch 8, 2 epochs, per-token loss on the assistant turn, Adam
(0.9, 0.95), weight decay 0, 10% warmup and cosine decay from 1e-5 to 1e-6 (`SIZE=4b`: 2e-5 to
2e-6), TP 4.

## 3. RL

```bash
HF=ckpt/sft-hf REF=ckpt/sft-mcore SAVE=ckpt/rl-mcore ENV_NAME=minigrid \
    TASK_URL=http://taskhost:8001/v1 TASK_MODEL=task bash rl/train.sh
bash scripts/convert.sh to-hf ckpt/rl-mcore /models/Qwen3.5-9B ckpt/rl-hf
```

Slime's SGLang engines and the Megatron actor share the node's 8 GPUs. Each rollout, Slime asks the
generate hook (`rl/rollout.py`) for `ROLLOUT_BATCH` groups of `G` trajectories. A group's
trajectories share K+1 tasks drawn from Slime's `group_index`. Each trajectory starts from an empty
notebook, and every update is rewarded by the success of the task that reads its notebook. The reward
hook (`rl/reward.py`) replaces Slime's GRPO normalisation with the causal advantages of
`rl/advantage.py`. Slime then takes PPO-clip steps (eps 0.2) with a per-token loss and no KL: lr 1e-6
constant, Adam (0.9, 0.95), grad-norm clip 1.0, temperature 1.0, up to 32,768 new tokens.
`REWARD=pass_rate` uses AppWorld's partial credit instead of strict success.

The defaults are the paper's scale: 32 groups x 16 trajectories x K = 8, so 4,096 samples and 8
optimizer steps of 512 per rollout. Ablations: `CREDIT=next` or `CREDIT=trajectory` (Table 5), `K=4|16`. `SEED` and `ROLLOUT_SEED` fix the training seed and the task
draws; sampling itself is not bit-exact across runs.

## Evaluate

Serve a trained checkpoint and run test streams with it as the notebook model:

```bash
vllm serve ckpt/rl-hf --port 8002 --served-model-name notetaker --reasoning-parser qwen3
python -m notetaker.stream --env minigrid --split test --streams 10 --tasks 40 \
    --task-url http://localhost:8001/v1 --task-model task \
    --notebook-url http://localhost:8002/v1 --notebook-model notetaker \
    --out results/minigrid_test.jsonl
```

Evaluation reads the paper's frozen 40-task streams from `streams/<env>.json` (splits `train`/`test`;
AppWorld `train`/`test_normal`/`test_challenge`): 50 per split for AppWorld and MiniGrid; for ALFWorld 10
Train and 17 Test (every Test scene with 40 tasks). Tables 1-2 use the first 10 per split (`--streams 10`,
the default); Table 3 uses all 50 AppWorld streams. `--sampled` draws new streams instead: one MiniGrid
family or one ALFWorld FloorPlan scene per stream (40-task ALFWorld Train streams chain five 8-task
same-scene blocks, since only one Train scene has 40 tasks). Other conditions:
`--notebook-model none` (No memory), `--feedback binary` (Table 6), `--freeze-after 8` (Table 7).

## Tests

```bash
python -m unittest tests/test_notetaker.py
```

## Citation

```bibtex
@article{chen2026learning,
  title   = {Learning to Learn Experiential Knowledge},
  author  = {Chen, Tong and Xiao, Teng and Cao, Mohan and Jin, Chuanyang and Brahman, Faeze and
             Asai, Akari and Hajishirzi, Hannaneh and Zettlemoyer, Luke},
  journal = {arXiv preprint arXiv:2612.06319},
  year    = {2026}
}
```
