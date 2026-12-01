from data.mbpp_plus import MBPPPlus
import torch
from transformer_lens.model_bridge import TransformerBridge
import os, json, random


MODEL = "Qwen/Qwen2.5-Coder-7B"
SEED = 0
FIT_FRACTION = 0.5  # rest is used for layer selection (validation)


def build_stimulus(task: str, code: str) -> str:
    # Unlabeled stimulus (paper Listings 4/5): the concept "correctness" is never mentioned.
    # The last token is the closing ``` fence.
    return f"Task: {task}\nCode:\n```python\n{code}\n```"


def build_eval_prompt(task: str, code: str) -> str:
    # Evaluation template (paper Listing 6). Use this later when scoring new candidates.
    return (
        f"Consider the amount of correctness in the following:\n"
        f"{build_stimulus(task, code)}\n"
        f"The amount of correctness is "
    )


def load_incorrect_solutions(path: str) -> dict:
    solutions = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            solutions[row["task_id"]] = row
    return solutions


def last_token_states(bridge, text: str, hook_names: list[str]) -> torch.Tensor:
    """Hidden state (residual stream) at the last token for every layer -> [n_layers, d_model]."""
    wanted = set(hook_names)
    _, cache = bridge.run_with_cache(text, names_filter=lambda name: name in wanted)
    return torch.stack([cache[name][0, -1] for name in hook_names]).float()


def collect_pairs(ds: MBPPPlus, incorrect: dict, cache_path: str = "data/pair_states.pt"):
    """For each task with an incorrect solution: states of (correct, incorrect) stimulus."""
    if os.path.exists(cache_path):
        print(f"Loading cached states from {cache_path}")
        return torch.load(cache_path)

    bridge = TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.bfloat16)
    hook_names = [f"blocks.{l}.hook_resid_post" for l in range(bridge.cfg.n_layers)]

    task_ids, h_correct, h_wrong = [], [], []
    with torch.inference_mode():
        for sample in ds:
            tid = sample["task_id"]
            if tid not in incorrect:
                continue
            correct_code = sample["code"].strip()
            wrong_code = incorrect[tid]["incorrect_code"]
            if not wrong_code.strip():
                continue  # empty generations make a meaningless stimulus

            h_correct.append(last_token_states(bridge, build_stimulus(sample["prompt"], correct_code), hook_names))
            h_wrong.append(last_token_states(bridge, build_stimulus(sample["prompt"], wrong_code), hook_names))
            task_ids.append(tid)
            print(f"{tid}: collected")

    result = {
        "task_ids": task_ids,
        "h_correct": torch.stack(h_correct),  # [N, n_layers, d_model]
        "h_wrong": torch.stack(h_wrong),      # [N, n_layers, d_model]
    }
    torch.save(result, cache_path)
    return result


def fit_directions(h_c: torch.Tensor, h_w: torch.Tensor, seed: int = SEED) -> torch.Tensor:
    """One unit vector per layer: first principal component of the centered difference vectors."""
    n, n_layers, d_model = h_c.shape

    # Randomly flip the order within each pair (as in the original RepE). If every diff were
    # (correct - wrong), centering would subtract exactly the signal we are looking for.
    g = torch.Generator().manual_seed(seed)
    wrong_first = torch.rand(n, generator=g) < 0.5
    mask = wrong_first[:, None, None]
    diff = torch.where(mask, h_w, h_c) - torch.where(mask, h_c, h_w)  # [N, L, D]
    labels = ~wrong_first  # True if the first element of the pair is the correct one

    directions = torch.zeros(n_layers, d_model)
    for layer in range(n_layers):
        d = diff[:, layer]
        centered = d - d.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        v = vh[0]
        # Sign: make "correct" project positively for the majority of pairs
        acc = ((d @ v > 0) == labels).float().mean()
        directions[layer] = v if acc >= 0.5 else -v
    return directions


def pair_accuracy(h_c: torch.Tensor, h_w: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Per layer: fraction of pairs where the correct code scores higher than the wrong one."""
    score_c = torch.einsum("nld,ld->nl", h_c, directions)
    score_w = torch.einsum("nld,ld->nl", h_w, directions)
    return (score_c > score_w).float().mean(dim=0)  # [L]


def extract_correctness_direction(ds: MBPPPlus, incorrect_path: str, out_path: str):
    incorrect = load_incorrect_solutions(incorrect_path)
    data = collect_pairs(ds, incorrect)
    h_c, h_w = data["h_correct"], data["h_wrong"]

    # Fit / validation split over tasks
    idx = list(range(len(data["task_ids"])))
    random.Random(SEED).shuffle(idx)
    n_fit = int(len(idx) * FIT_FRACTION)
    fit_idx, val_idx = idx[:n_fit], idx[n_fit:]

    directions = fit_directions(h_c[fit_idx], h_w[fit_idx])
    val_acc = pair_accuracy(h_c[val_idx], h_w[val_idx], directions)
    best_layer = int(val_acc.argmax())

    for layer, acc in enumerate(val_acc.tolist()):
        print(f"layer {layer:2d}: val acc = {acc:.3f}")
    print(f"Best layer: {best_layer} (val acc = {val_acc[best_layer]:.3f})")

    torch.save({
        "model": MODEL,
        "directions": directions,  # [n_layers, d_model], unit vectors
        "val_acc": val_acc,
        "best_layer": best_layer,
        "fit_task_ids": [data["task_ids"][i] for i in fit_idx],
        "val_task_ids": [data["task_ids"][i] for i in val_idx],
    }, out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    extract_correctness_direction(
        MBPPPlus(),
        "data/incorrect_solutions.jsonl",
        "data/correctness_direction.pt",
    )
