import hashlib
import json
import os

import torch
from data.mbpp_plus import MBPPPlus
from transformer_lens.model_bridge import TransformerBridge

MODEL = "Qwen/Qwen2.5-Coder-7B"
DTYPE = torch.bfloat16
DEVICE = "cpu"
HOOK = "hook_resid_post"          # output of block l (embedding layer not included)
POSITION = "last_token"           # closing ``` fence, no pooling
MAX_INCORRECT_PER_TASK = 1        # None = use all incorrect solutions
CACHE_PATH = "data/sample_states.pt"
INCORRECT_PATH = "data/incorrect_solutions.jsonl"


def build_stimulus(task: str, code: str) -> str:
    # Unlabeled stimulus: the concept "correctness" is never mentioned.
    return f"Task: {task}\nCode:\n```python\n{code}\n```"


def build_eval_prompt(task: str, code: str) -> str:
    # Paper Listing 6. NOT used in this experiment; kept for later scoring of candidates.
    return (
        f"Consider the amount of correctness in the following:\n"
        f"{build_stimulus(task, code)}\n"
        f"The amount of correctness is "
    )


def get_config() -> dict:
    template_hash = hashlib.sha256(build_stimulus("<TASK>", "<CODE>").encode()).hexdigest()[:12]
    return {
        "model": MODEL,
        "dtype": str(DTYPE),
        "hook": HOOK,
        "position": POSITION,
        "template_hash": template_hash,
        "max_incorrect_per_task": MAX_INCORRECT_PER_TASK,
    }


def load_incorrect_solutions(path: str, max_per_task=None) -> dict:
    """task_id -> list of incorrect codes (no more silent overwriting of duplicates)."""
    solutions = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            code = row["incorrect_code"].strip()
            if not code:
                continue  # empty generations make a meaningless stimulus
            solutions.setdefault(row["task_id"], []).append(code)
    if max_per_task is not None:
        solutions = {k: v[:max_per_task] for k, v in solutions.items()}
    return solutions


def build_samples(ds, incorrect: dict):
    """One row per unique code sample + a list of (idx_correct, idx_incorrect) pairs."""
    samples, pairs = [], []
    for s in ds:
        tid = s["task_id"]
        if tid not in incorrect:
            continue
        samples.append({"task_id": tid, "label": 1, "prompt": s["prompt"], "code": s["code"].strip()})
        i_c = len(samples) - 1
        for wrong in incorrect[tid]:
            samples.append({"task_id": tid, "label": 0, "prompt": s["prompt"], "code": wrong.strip()})
            pairs.append((i_c, len(samples) - 1))
    return samples, pairs


def last_token_states(bridge, text: str, hook_names: list[str]) -> torch.Tensor:
    wanted = set(hook_names)
    _, cache = bridge.run_with_cache(text, names_filter=lambda name: name in wanted)
    return torch.stack([cache[name][0, -1] for name in hook_names]).float()  # [L, D]


def extract(ds: MBPPPlus, cache_path: str = CACHE_PATH):
    config = get_config()
    if os.path.exists(cache_path):
        data = torch.load(cache_path, weights_only=False)
        if data["config"] == config:
            print(f"Loading cached states from {cache_path}")
            return data
        print("Cache config differs from current config -> recomputing.")
        print("  cached :", data["config"])
        print("  current:", config)

    incorrect = load_incorrect_solutions(INCORRECT_PATH, MAX_INCORRECT_PER_TASK)
    samples, pairs = build_samples(ds, incorrect)
    print(f"{len(samples)} samples, {len(pairs)} pairs, {len({s['task_id'] for s in samples})} tasks")

    bridge = TransformerBridge.boot_transformers(MODEL, device=DEVICE, dtype=DTYPE)
    hook_names = [f"blocks.{l}.{HOOK}" for l in range(bridge.cfg.n_layers)]

    states, meta = [], []
    with torch.inference_mode():
        for i, s in enumerate(samples):
            text = build_stimulus(s["prompt"], s["code"])
            toks = bridge.to_tokens(text)
            if i == 0:
                print("First tokens:", [bridge.tokenizer.decode(t) for t in toks[0, :3]])
                print("Last tokens :", [bridge.tokenizer.decode(t) for t in toks[0, -3:]])
            states.append(last_token_states(bridge, text, hook_names))
            meta.append({
                "task_id": s["task_id"], "label": s["label"], "code": s["code"],
                "n_chars": len(s["code"]), "n_tokens": int(toks.shape[1]),
            })
            if i % 20 == 0:
                print(f"{i}/{len(samples)}")

    result = {
        "config": config,
        "samples": meta,
        "pairs": torch.tensor(pairs, dtype=torch.long),  # [P, 2] -> (idx_correct, idx_incorrect)
        "h": torch.stack(states),                         # [N, L, D]
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(result, cache_path)
    return result


if __name__ == "__main__":
    extract(MBPPPlus())
