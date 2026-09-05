import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm


@dataclass
class ReinforcePPConfig:
    mode: str = "rec"  # rec or user
    epochs: int = 1
    lr: float = 1e-5
    beta: float = 0.01
    clip_eps: float = 0.2
    grad_clip: float = 1.0
    seed: int = 2026
    max_samples: int = 0
    max_seq_len: int = 1024
    train_strategy: str = "single"  # single or group
    group_user_batch: int = 4
    group_relative_norm: bool = True

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None

    # token-level focus
    rec_reason_weight: float = 1.0
    rec_item_weight: float = 0.3
    rec_anchor_weight: float = 1.2
    rec_format_kl: float = 1.0
    user_decision_weight: float = 1.0
    user_reason_weight: float = 0.2
    user_reason_kl: float = 2.0

    # self-distillation
    self_distill_mode: str = "none"  # none | scheme1 | scheme2 | scheme3
    self_distill_coef: float = 0.2
    self_distill_temperature: float = 1.0
    self_distill_dynamic_scale: float = 0.8
    self_distill_weight_clip_min: float = 0.5
    self_distill_weight_clip_max: float = 2.0
    self_distill_sdpo_scale: float = 1.0
    self_distill_feedback_max_chars: int = 1200
    self_distill_teacher_update_mode: str = "frozen"  # frozen | ema
    self_distill_teacher_ema_decay: float = 0.995


class ReinforcePPLoRATrainer:
    """
    REINFORCE++ style LoRA trainer for single-model causal LM.
    - data format: jsonl records with keys:
      system_prompt, user_prompt, output, reward
    - REINFORCE++ objective:
      At = r(o) - beta * cumulative_kl_t
      J = E[min(rho * Ahat, clip(rho) * Ahat)]
    """

    def __init__(
        self,
        model_path: str,
        output_dir: str,
        config: ReinforcePPConfig,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.output_dir = output_dir
        self.cfg = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._seed_everything(self.cfg.seed)
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.sd_mode = self._normalize_sd_mode(getattr(self.cfg, "self_distill_mode", "none"))
        self.cfg.self_distill_mode = self.sd_mode
        self._warned_missing_teacher = False
        self.teacher_update_mode = self._normalize_teacher_update_mode(
            getattr(self.cfg, "self_distill_teacher_update_mode", "frozen")
        )
        self.cfg.self_distill_teacher_update_mode = self.teacher_update_mode
        self.teacher_ema_decay = float(getattr(self.cfg, "self_distill_teacher_ema_decay", 0.995))
        self._teacher_shadow = {}

    @staticmethod
    def _seed_everything(seed: int):
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _normalize_sd_mode(mode: str) -> str:
        raw = str(mode or "none").strip().lower()
        alias = {
            "none": "none",
            "off": "none",
            "0": "none",
            "scheme1": "scheme1",
            "1": "scheme1",
            "s1": "scheme1",
            "loss": "scheme1",
            "aux_loss": "scheme1",
            "scheme2": "scheme2",
            "2": "scheme2",
            "s2": "scheme2",
            "weight": "scheme2",
            "dynamic_weight": "scheme2",
            "scheme3": "scheme3",
            "3": "scheme3",
            "s3": "scheme3",
            "sdpo": "scheme3",
        }
        return alias.get(raw, "none")

    @staticmethod
    def _normalize_teacher_update_mode(mode: str) -> str:
        raw = str(mode or "frozen").strip().lower()
        if raw in ("ema", "moving", "moving_average"):
            return "ema"
        return "frozen"

    @staticmethod
    def _patch_accelerate_compat():
        """
        Compatibility shim for older accelerate versions that do not expose
        accelerate.utils.memory.clear_device_cache, which can break peft import.
        """
        try:
            import accelerate.utils.memory as accel_memory
            if not hasattr(accel_memory, "clear_device_cache"):
                def _clear_device_cache(*args, **kwargs):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                accel_memory.clear_device_cache = _clear_device_cache
                print("[REINFORCE++][Compat] Patched missing accelerate.utils.memory.clear_device_cache")
        except Exception:
            # Keep silent; regular import error handling below will report details.
            pass

    def _load_model(self):
        self._patch_accelerate_compat()
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import LoraConfig, get_peft_model
        except Exception as e:
            raise RuntimeError(f"Missing dependencies for RL LoRA training: {e}")

        if self.device == "cuda":
            major = torch.cuda.get_device_capability()[0]
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        base_model.to(self.device)

        target_modules = self.cfg.target_modules or [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
        lora_cfg = LoraConfig(
            r=self.cfg.lora_r,
            lora_alpha=self.cfg.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.model.train()

        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=self.cfg.lr)

    def _build_prompt_text(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": str(system_prompt) + " /no_think"},
            {"role": "user", "content": str(user_prompt)},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            # compatibility for tokenizers without enable_thinking
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _truncate_feedback_text(self, text: str) -> str:
        max_chars = max(128, int(getattr(self.cfg, "self_distill_feedback_max_chars", 1200)))
        raw = str(text or "").strip()
        if len(raw) <= max_chars:
            return raw
        return raw[:max_chars] + " ...[truncated]"

    def _serialize_privileged_info(self, priv_info) -> str:
        if priv_info is None:
            return ""
        if isinstance(priv_info, str):
            return self._truncate_feedback_text(priv_info)
        try:
            return self._truncate_feedback_text(json.dumps(priv_info, ensure_ascii=False, sort_keys=True))
        except Exception:
            return self._truncate_feedback_text(str(priv_info))

    def _build_teacher_prompt_text(self, system_prompt: str, user_prompt: str, rec: Dict) -> str:
        demonstration = self._serialize_privileged_info(rec.get("demonstration"))
        if not demonstration:
            return self._build_prompt_text(system_prompt, user_prompt)

        # Keep task semantics aligned with student mode:
        # teacher uses the same system/user task instruction, only with extra demonstration context.
        teacher_system_prompt = str(system_prompt).strip()
        teacher_block = ["[Demonstration]"]
        teacher_block.append("demonstration: " + demonstration)
        teacher_block.append(
            "Instruction: use the demonstration/reference as additional context."
        )
        teacher_block.append(
            "Instruction: after the demonstration block, continue with the same task and output format as the original prompt."
        )

        teacher_user_prompt = str(user_prompt).strip() + "\n\n" + "\n".join(teacher_block)
        return self._build_prompt_text(teacher_system_prompt, teacher_user_prompt)

    @staticmethod
    def _load_jsonl(path: str) -> List[Dict]:
        data = []
        if not path or not os.path.exists(path):
            return data
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data.append(json.loads(line))
                except Exception:
                    continue
        return data

    def _tokenize_no_special(self, text: str) -> Dict:
        try:
            return self.tokenizer(
                text,
                add_special_tokens=False,
                return_attention_mask=False,
                return_offsets_mapping=True,
            )
        except Exception:
            tok = self.tokenizer(
                text,
                add_special_tokens=False,
                return_attention_mask=False,
            )
            tok["offset_mapping"] = []
            return tok

    def _build_output_weights(
        self,
        output_text: str,
        output_tok: Dict,
    ) -> Tuple[List[float], List[float]]:
        """
        Returns:
        - policy weights for each output token
        - reason_mask (generic stability mask for optional KL regularization)
        """
        offsets = output_tok.get("offset_mapping", [])
        n = len(offsets)
        if n == 0:
            return [], []

        text = str(output_text)
        text_lower = text.lower()

        # default: uniform training
        policy_weights = [1.0] * n
        reason_mask = [0.0] * n

        if self.cfg.mode == "rec":
            reason_pos = text_lower.find("reason:")
            item_pos = text_lower.find("item:")
            reason_end = reason_pos + len("reason:") if reason_pos >= 0 else -1
            item_end = item_pos + len("item:") if item_pos >= 0 else -1
            anchor_w = float(max(1.0, getattr(self.cfg, "rec_anchor_weight", 1.2)))
            for i, (st, _) in enumerate(offsets):
                if item_pos >= 0 and st >= item_pos:
                    policy_weights[i] = float(self.cfg.rec_item_weight)
                else:
                    policy_weights[i] = float(self.cfg.rec_reason_weight)
                # Keep structural labels stable (Reason:/Item:) to reduce format drift.
                in_reason_anchor = reason_pos >= 0 and st >= reason_pos and st < reason_end
                in_item_anchor = item_pos >= 0 and st >= item_pos and st < item_end
                if in_reason_anchor or in_item_anchor:
                    policy_weights[i] = policy_weights[i] * anchor_w
                    reason_mask[i] = 1.0
            return policy_weights, reason_mask

        # user mode: emphasize Decision, weak RL + strong KL on Reason
        decision_pos = text_lower.find("decision:")
        decision_end = len(text)
        if decision_pos >= 0:
            nl = text.find("\n", decision_pos)
            if nl >= 0:
                decision_end = nl

        for i, (st, _) in enumerate(offsets):
            is_decision = decision_pos >= 0 and (st >= decision_pos and st < decision_end)
            if is_decision:
                policy_weights[i] = float(self.cfg.user_decision_weight)
                reason_mask[i] = 0.0
            else:
                policy_weights[i] = float(self.cfg.user_reason_weight)
                reason_mask[i] = 1.0
        return policy_weights, reason_mask

    def _prepare_record(self, rec: Dict) -> Optional[Dict]:
        system_prompt = str(rec.get("system_prompt", ""))
        user_prompt = str(rec.get("user_prompt", ""))
        output_text = str(rec.get("output", ""))
        if not system_prompt or not user_prompt or not output_text:
            return None

        reward = float(rec.get("reward", 0.0))
        prompt_text = self._build_prompt_text(system_prompt, user_prompt)

        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        output_ids = self.tokenizer(output_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        if output_ids.numel() == 0:
            return None
        max_seq_len = max(32, int(getattr(self.cfg, "max_seq_len", 1024)))
        # keep full output tokens; truncate only the prompt if too long
        max_prompt_len = max(1, max_seq_len - int(output_ids.numel()))
        if prompt_ids.numel() > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]
        full_ids = torch.cat([prompt_ids, output_ids], dim=0)
        if full_ids.numel() <= prompt_ids.numel():
            return None

        teacher_full_ids = None
        teacher_start_idx = None
        if self.sd_mode != "none":
            raw_demo = rec.get("demonstration", None)
            has_teacher_ctx = False
            if isinstance(raw_demo, dict):
                has_teacher_ctx = len(raw_demo) > 0
            elif isinstance(raw_demo, str):
                has_teacher_ctx = bool(raw_demo.strip())
            elif raw_demo is not None:
                has_teacher_ctx = True

            if has_teacher_ctx:
                teacher_prompt_text = self._build_teacher_prompt_text(system_prompt, user_prompt, rec)
                teacher_prompt_ids = self.tokenizer(
                    teacher_prompt_text, add_special_tokens=False, return_tensors="pt"
                )["input_ids"][0]
                if teacher_prompt_ids.numel() > max_prompt_len:
                    teacher_prompt_ids = teacher_prompt_ids[-max_prompt_len:]
                teacher_ids = torch.cat([teacher_prompt_ids, output_ids], dim=0)
                if teacher_ids.numel() > teacher_prompt_ids.numel():
                    teacher_full_ids = teacher_ids.unsqueeze(0)
                    teacher_start_idx = int(teacher_prompt_ids.numel() - 1)

        output_tok = self._tokenize_no_special(output_text)
        weights, reason_mask = self._build_output_weights(output_text, output_tok)

        output_len = int(output_ids.numel())
        if output_len <= 0:
            return None

        # If tokenization mismatch happens at boundary, fallback to uniform vectors.
        if len(weights) != output_len:
            if self.cfg.mode == "rec":
                weights = [float(self.cfg.rec_reason_weight)] * output_len
                reason_mask = [0.0] * output_len
            else:
                weights = [float(self.cfg.user_reason_weight)] * output_len
                reason_mask = [1.0] * output_len

        return {
            "input_ids": full_ids.unsqueeze(0),     # [1, L]
            "start_idx": int(prompt_ids.numel() - 1),  # in logprob tensor of shape [1, L-1]
            "teacher_input_ids": teacher_full_ids,  # [1, L_t]
            "teacher_start_idx": teacher_start_idx,
            "reward": reward,
            "user_id": str(rec.get("user_id", "")),
            "weights": torch.tensor(weights, dtype=torch.float32),
            "reason_mask": torch.tensor(reason_mask, dtype=torch.float32),
        }

    @staticmethod
    def _token_logps(model, input_ids: torch.Tensor) -> torch.Tensor:
        # returns log p(x_t | x_<t) for tokens t=1..L-1, shape [B, L-1]
        out = model(input_ids=input_ids)
        logits = out.logits[:, :-1, :]
        target = input_ids[:, 1:]
        return F.log_softmax(logits, dim=-1).gather(2, target.unsqueeze(-1)).squeeze(-1)

    def _ref_token_logps(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if hasattr(self.model, "disable_adapter"):
                with self.model.disable_adapter():
                    return self._token_logps(self.model, input_ids)
            return self._token_logps(self.model, input_ids)

    def _teacher_token_logps(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Teacher path:
        # - frozen: teacher params fixed at train start snapshot
        # - ema: teacher params updated by EMA from student
        # Fallback to base-disable-adapter if no teacher snapshot is available.
        with torch.no_grad():
            if len(self._teacher_shadow) > 0:
                backup = {}
                for name, p in self.model.named_parameters():
                    if not p.requires_grad:
                        continue
                    t = self._teacher_shadow.get(name, None)
                    if t is None:
                        continue
                    backup[name] = p.data.clone()
                    p.data.copy_(t)
                try:
                    return self._token_logps(self.model, input_ids)
                finally:
                    for name, p in self.model.named_parameters():
                        if not p.requires_grad:
                            continue
                        b = backup.get(name, None)
                        if b is not None:
                            p.data.copy_(b)

            if hasattr(self.model, "disable_adapter"):
                with self.model.disable_adapter():
                    return self._token_logps(self.model, input_ids)
            return self._token_logps(self.model, input_ids)

    def _init_teacher_state(self):
        if self.sd_mode == "none":
            self._teacher_shadow = {}
            return
        self._teacher_shadow = {}
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    self._teacher_shadow[name] = p.data.detach().clone()

    def _update_teacher_after_step(self):
        if self.sd_mode == "none" or len(self._teacher_shadow) == 0:
            return
        if self.teacher_update_mode != "ema":
            return
        decay = float(max(0.0, min(0.999999, self.teacher_ema_decay)))
        keep = decay
        new_w = 1.0 - decay
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                t = self._teacher_shadow.get(name, None)
                if t is None:
                    continue
                t.mul_(keep).add_(p.data, alpha=new_w)

    def _compute_sample_loss(self, sample: Dict, reward_value: Optional[float] = None) -> Optional[torch.Tensor]:
        input_ids = sample["input_ids"].to(self.device)
        start_idx = int(sample["start_idx"])
        reward = float(sample["reward"] if reward_value is None else reward_value)
        sd_temp = max(1e-4, float(getattr(self.cfg, "self_distill_temperature", 1.0)))
        dyn_scale = max(0.0, float(getattr(self.cfg, "self_distill_dynamic_scale", 0.8)))

        with torch.no_grad():
            old_logps = self._token_logps(self.model, input_ids)
        ref_logps = self._ref_token_logps(input_ids)
        cur_logps = self._token_logps(self.model, input_ids)

        old = old_logps[0, start_idx:]
        ref = ref_logps[0, start_idx:]
        cur = cur_logps[0, start_idx:]
        teacher = None
        teacher_input_ids = sample.get("teacher_input_ids", None)
        teacher_start_idx = sample.get("teacher_start_idx", None)
        if self.sd_mode != "none" and teacher_input_ids is not None and teacher_start_idx is not None:
            teacher_logps = self._teacher_token_logps(teacher_input_ids.to(self.device))
            teacher = teacher_logps[0, int(teacher_start_idx):]

        if old.numel() == 0:
            return None

        # align lengths
        tlen = min(old.numel(), ref.numel(), cur.numel(), sample["weights"].numel())
        if teacher is not None:
            tlen = min(tlen, teacher.numel())
        old = old[:tlen]
        ref = ref[:tlen]
        cur = cur[:tlen]
        if teacher is not None:
            teacher = teacher[:tlen]
        weights = sample["weights"][:tlen].to(self.device)
        reason_mask = sample["reason_mask"][:tlen].to(self.device)
        if tlen <= 0:
            return None

        # Default path: preserve current RL objective.
        eff_weights = weights

        if self.sd_mode == "scheme3" and teacher is not None:
            # scheme3 now follows scheme2 objective form, but removes RL scalar reward:
            # use only SD token-level advantage from teacher-student logp gap.
            adv = (teacher.detach() - cur.detach()) / sd_temp
            adv = torch.clamp(adv, -1.0, 1.0)
            adv = float(dyn_scale) * adv
            ratio = torch.exp(cur - old.detach())
            clipped_ratio = torch.clamp(ratio, 1.0 - float(self.cfg.clip_eps), 1.0 + float(self.cfg.clip_eps))
            obj = torch.min(ratio * adv, clipped_ratio * adv)
            policy_loss = -(eff_weights * obj).sum() / (eff_weights.sum() + 1e-8)
            loss = policy_loss
        else:
            if self.sd_mode == "scheme3" and teacher is None and not self._warned_missing_teacher:
                print("[REINFORCE++][SD] scheme3 selected but teacher feedback is missing; fallback to RL objective.")
                self._warned_missing_teacher = True

            # REINFORCE++ advantage (baseline logic retained).
            kl_token = cur - ref
            cum_kl = torch.flip(torch.cumsum(torch.flip(kl_token, dims=[0]), dim=0), dims=[0])
            adv = reward - float(self.cfg.beta) * cum_kl
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-5)
            if self.sd_mode in ("scheme1", "scheme2") and teacher is not None:
                # Extra advantage for scheme2:
                # A_sd(t) = log( pi_teacher(y_t|.) / pi_student(y_t|.) )
                #         = teacher_logp - student_logp
                # No normalization; only clip to [-1, 1].
                adv_sd = (teacher.detach() - cur.detach()) / sd_temp
                adv_sd = torch.clamp(adv_sd, -1.0, 1.0)
                adv_sd = float(dyn_scale) * adv_sd
                if self.sd_mode == "scheme2":
                    adv = adv + adv_sd
                else:
                    # scheme1: multiply RL and SD, but keep negative when not both positive.
                    # This avoids the "both negative -> positive" issue of vanilla multiplication.
                    adv_mul = adv * adv_sd
                    both_pos = (adv > 0) & (adv_sd > 0)
                    adv = torch.where(both_pos, torch.abs(adv_mul), -torch.abs(adv_mul))

            ratio = torch.exp(cur - old.detach())
            clipped_ratio = torch.clamp(ratio, 1.0 - float(self.cfg.clip_eps), 1.0 + float(self.cfg.clip_eps))
            obj = torch.min(ratio * adv, clipped_ratio * adv)
            policy_loss = -(eff_weights * obj).sum() / (eff_weights.sum() + 1e-8)
            loss = policy_loss

        if self.cfg.mode == "rec" and float(getattr(self.cfg, "rec_format_kl", 0.0)) > 0:
            # Keep format anchor tokens close to reference model.
            fmt_kl = ((cur - ref) ** 2) * reason_mask
            fmt_kl = fmt_kl.sum() / (reason_mask.sum() + 1e-8)
            loss = loss + float(self.cfg.rec_format_kl) * fmt_kl
        if self.cfg.mode == "user" and float(self.cfg.user_reason_kl) > 0:
            # Strong KL on Reason tokens to keep language style stable.
            reason_kl = ((cur - ref) ** 2) * reason_mask
            reason_kl = reason_kl.sum() / (reason_mask.sum() + 1e-8)
            loss = loss + float(self.cfg.user_reason_kl) * reason_kl
        return loss

    def train_from_jsonl(self, jsonl_path: str) -> Dict:
        data = self._load_jsonl(jsonl_path)
        if self.cfg.max_samples and self.cfg.max_samples > 0:
            data = data[: self.cfg.max_samples]

        if len(data) == 0:
            return {"ok": False, "msg": f"empty dataset: {jsonl_path}"}

        print(f"[REINFORCE++][SD] mode={self.sd_mode}")
        self._load_model()
        self._init_teacher_state()
        if self.sd_mode != "none":
            print(
                f"[REINFORCE++][SD] teacher_update_mode={self.teacher_update_mode} "
                f"(ema_decay={self.teacher_ema_decay:.6f})"
            )
        os.makedirs(self.output_dir, exist_ok=True)

        prepared = [self._prepare_record(x) for x in data]
        prepared = [x for x in prepared if x is not None]
        if len(prepared) == 0:
            return {"ok": False, "msg": "no valid samples after preprocessing"}

        step = 0
        train_strategy = str(getattr(self.cfg, "train_strategy", "single")).strip().lower()
        for epoch in range(1, int(self.cfg.epochs) + 1):
            epoch_losses = []
            if train_strategy == "group":
                user_to_samples = {}
                for s in prepared:
                    uid = str(s.get("user_id", ""))
                    if uid not in user_to_samples:
                        user_to_samples[uid] = []
                    user_to_samples[uid].append(s)
                users = list(user_to_samples.keys())
                if len(users) == 0:
                    return {"ok": False, "msg": "no valid user groups for group strategy"}
                random.shuffle(users)

                group_user_batch = max(1, int(getattr(self.cfg, "group_user_batch", 4)))
                group_steps = int(math.ceil(len(users) / float(group_user_batch)))
                pbar = tqdm(range(group_steps), desc=f"REINFORCE++ LoRA [{self.cfg.mode}] epoch {epoch} [group]", leave=False)

                for gi in pbar:
                    step += 1
                    st = gi * group_user_batch
                    ed = min(len(users), st + group_user_batch)
                    group_users = users[st:ed]
                    if not group_users:
                        continue

                    group_samples = [random.choice(user_to_samples[u]) for u in group_users]
                    group_rewards = [float(s["reward"]) for s in group_samples]
                    mean_r = sum(group_rewards) / max(1, len(group_rewards))
                    rel_rewards = [r - mean_r for r in group_rewards]

                    if bool(getattr(self.cfg, "group_relative_norm", True)):
                        var = sum((x ** 2) for x in rel_rewards) / max(1, len(rel_rewards))
                        std = math.sqrt(var + 1e-8)
                        rel_rewards = [x / std for x in rel_rewards]

                    losses = []
                    for s, rr in zip(group_samples, rel_rewards):
                        loss_i = self._compute_sample_loss(s, reward_value=rr)
                        if loss_i is not None:
                            losses.append(loss_i)
                    if len(losses) == 0:
                        continue

                    loss = torch.stack(losses).mean()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.grad_clip))
                    self.optimizer.step()
                    self._update_teacher_after_step()

                    epoch_losses.append(float(loss.detach().cpu()))
                    pbar.set_postfix(loss=f"{sum(epoch_losses)/len(epoch_losses):.4f}")
            else:
                random.shuffle(prepared)
                pbar = tqdm(prepared, desc=f"REINFORCE++ LoRA [{self.cfg.mode}] epoch {epoch} [single]", leave=False)
                for sample in pbar:
                    step += 1
                    loss = self._compute_sample_loss(sample)
                    if loss is None:
                        continue

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.grad_clip))
                    self.optimizer.step()
                    self._update_teacher_after_step()

                    epoch_losses.append(float(loss.detach().cpu()))
                    if len(epoch_losses) > 0:
                        pbar.set_postfix(loss=f"{sum(epoch_losses)/len(epoch_losses):.4f}")

        # save LoRA adapter
        self.model.save_pretrained(self.output_dir)
        with open(os.path.join(self.output_dir, "rl_config.json"), "w", encoding="utf-8") as f:
            json.dump(self.cfg.__dict__, f, ensure_ascii=False, indent=2)

        return {
            "ok": True,
            "msg": f"saved adapter to {self.output_dir}",
            "num_samples": len(prepared),
            "steps": step,
            "sd_mode": self.sd_mode,
        }
