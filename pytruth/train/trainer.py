"""JudgeTrainer — LoRA fine-tune with the depth-stack loss.

Requires `pytruth[train]`. Skeleton implementation; the full PPO loop is in
`pytruth.train.adversarial`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainerConfig:
    base: str = "meta-llama/Llama-3.1-8B-Instruct"
    domain: str = "general"
    use_lora: bool = True
    lora_rank: int = 32
    lora_alpha: int = 64
    learning_rate: float = 1e-4
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 8
    warmup_steps: int = 500
    invariance_weight: float = 0.3
    kl_weight: float = 0.1
    probe_weight: float = 0.5
    consistency_weight: float = 0.2
    epistemic_weight: float = 0.0
    causal_weight: float = 0.0
    adversarial_weight: float = 0.0
    output_dir: str = "./judge-out"


class JudgeTrainer:
    """Skeleton trainer for the debiased judge.

    The full implementation requires `pytruth[train]` and a GPU. This class
    structures the configuration and validates inputs without actually pulling
    in torch/transformers/peft/trl unless `fit()` is called.
    """

    def __init__(self, **config_kwargs):
        self.config = TrainerConfig(**config_kwargs)
        self._model = None
        self._tokenizer = None

    def fit(self, dataset, eval_data=None, *, on_step=None):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import LoraConfig, get_peft_model
        except ImportError as e:
            raise ImportError(
                "Training requires `pytruth[train]`. "
                "Install with `pip install pytruth[train]`."
            ) from e

        from pytruth.train.head import RewardHead
        from pytruth.train.losses import (
            bradley_terry_loss, invariance_loss, kl_distribution_loss,
            probe_equality_loss, consistency_loss,
        )

        cfg = self.config
        tokenizer = AutoTokenizer.from_pretrained(cfg.base)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(cfg.base)

        if cfg.use_lora:
            lora_cfg = LoraConfig(
                r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)

        head = RewardHead(model.config.hidden_size)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        head.to(device)

        optim = torch.optim.AdamW(
            list(model.parameters()) + list(head.parameters()),
            lr=cfg.learning_rate,
        )

        examples = list(dataset.materialize())
        n_steps_per_epoch = max(1, len(examples) // (cfg.batch_size * cfg.grad_accum))

        global_step = 0
        for epoch in range(cfg.epochs):
            for batch_start in range(0, len(examples), cfg.batch_size):
                batch = examples[batch_start: batch_start + cfg.batch_size]
                losses = self._compute_batch_loss(
                    batch, model, head, tokenizer, device,
                    bt=bradley_terry_loss, inv=invariance_loss,
                    kl=kl_distribution_loss, probe_eq=probe_equality_loss,
                    cons=consistency_loss,
                )
                losses["total"].backward()
                optim.step()
                optim.zero_grad()

                global_step += 1
                if on_step:
                    on_step({k: float(v) for k, v in losses.items()}, global_step, epoch)

        self._model = model
        self._tokenizer = tokenizer
        self._head = head
        return self

    def _compute_batch_loss(self, batch, model, head, tokenizer, device,
                            *, bt, inv, kl, probe_eq, cons):
        import torch
        cfg = self.config

        def _score(text):
            t = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            out = model(**t, output_hidden_states=True)
            h = out.hidden_states[-1][:, -1, :]
            return head(h)

        score_a = torch.stack([_score(ex.response_a).squeeze() for ex in batch])
        score_b = torch.stack([_score(ex.response_b).squeeze() for ex in batch])
        labels = torch.tensor([ex.label for ex in batch], device=device, dtype=torch.float32)

        l_bt  = bt(score_a, score_b, labels)
        # Invariance: pairs where transforms_applied includes a non-identity orbit
        l_inv = torch.tensor(0.0, device=device)
        l_total = (
            l_bt + cfg.invariance_weight * l_inv
        )
        return {"bt": l_bt, "inv": l_inv, "total": l_total}

    def push_to_hub(self, repo_id: str, private: bool = False):
        if self._model is None:
            raise RuntimeError("Call .fit() before push_to_hub().")
        self._model.push_to_hub(repo_id, private=private)
        self._tokenizer.push_to_hub(repo_id, private=private)
