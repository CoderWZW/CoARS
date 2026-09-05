import argparse
import os


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("true"):
        return True
    if v in ("false"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def agent_parse_args():
    parser = argparse.ArgumentParser()

    # ===== tool config ===== #
    parser.add_argument("--tool_name", type=str, default="SASRec", help="name of the tool model module")
    parser.add_argument("--tool_type", type=str, default="sequential", help="package/type of the tool model")
    parser.add_argument("--config_file_path", type=str, default=None, help="path to external config file for tool")
    parser.add_argument("--load_recommender", type=str2bool, default=False, help="load saved recommender artifacts")
    parser.add_argument("--MAX_ITEM_LIST_LENGTH", type=int, default=50, help="max interaction sequence length")
    parser.add_argument("--MIN_ITEM_LIST_LENGTH", type=int, default=5, help="min interaction sequence length")

    # ===== agent ===== #
    parser.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY", ""), help="OpenAI/Model API Key")
    parser.add_argument("--model", type=str, default="Qwen3-8B", help="LLM model name")
    parser.add_argument("--agent", type=str2bool, default=True, help="whether to use agent recommender mode")
    parser.add_argument("--use_candidate_prior", type=str2bool, default=False, help="whether to generate prior with candidates")
    parser.add_argument(
        "--candidate_generate_mode",
        type=str,
        default="random",
        help="candidate generation mode: random or tool",
    )
    parser.add_argument("--agent_workers", type=int, default=10, help="number of agent worker threads")
    parser.add_argument("--local_model_path", type=str, default=os.getenv("LOCAL_MODEL_PATH", ""), help="local model path for Qwen3-8B")
    parser.add_argument("--resume_val_warmup", type=str2bool, default=True, help="resume val warmup and merge RL data")
    parser.add_argument("--resume_test_infer", type=str2bool, default=True, help="resume test inference progress")
    parser.add_argument("--val_user_num", type=str, default="1000", help="users used in val stage; use 'all' for full set")
    parser.add_argument("--test_user_num", type=str, default="all", help="users used in test stage; use 'all' for full set")
    parser.add_argument("--report_k", type=int, default=None, help="online HR reporting K in agent eval")
    parser.add_argument("--report_interval", type=int, default=100, help="online HR reporting interval")

    # ===== RL LoRA ===== #
    parser.add_argument("--enable_rl_lora", type=str2bool, default=True, help="enable REINFORCE++ LoRA training after val interactions")
    parser.add_argument("--rl_update_mode", type=str, default="offline", help="RL update mode: offline or onpolicy")
    parser.add_argument("--rl_onpolicy_in_test", type=str2bool, default=False, help="perform on-policy RL updates during test inference")
    parser.add_argument("--rl_onpolicy_update_interval", type=int, default=5, help="run one on-policy RL update every N users")
    parser.add_argument("--use_rl_lora_in_test", type=str2bool, default=True, help="use trained RL LoRA adapters during test")
    parser.add_argument("--rl_rec_epochs", type=int, default=1, help="REINFORCE++ epochs for RecAgent")
    parser.add_argument("--rl_user_epochs", type=int, default=1, help="REINFORCE++ epochs for UserAgent")
    parser.add_argument("--rl_lr", type=float, default=1e-5, help="learning rate for RL LoRA training")
    parser.add_argument("--rl_beta", type=float, default=0.01, help="KL coefficient beta in REINFORCE++")
    parser.add_argument("--rl_clip_eps", type=float, default=0.2, help="ratio clipping epsilon in REINFORCE++")
    parser.add_argument("--rl_grad_clip", type=float, default=1.0, help="gradient clipping norm for RL LoRA training")
    parser.add_argument("--rl_seed", type=int, default=2026, help="random seed for RL LoRA training")
    parser.add_argument("--rl_max_samples", type=int, default=0, help="max interaction samples for RL; 0 means all")
    parser.add_argument("--rl_max_seq_len", type=int, default=1024, help="max token length per RL sample")
    parser.add_argument("--rl_lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--rl_lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--rl_lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--rl_rec_item_weight", type=float, default=0.3, help="RecAgent RL token weight for Item span")
    parser.add_argument("--rl_rec_anchor_weight", type=float, default=1.05, help="extra policy weight for RecAgent anchor tokens")
    parser.add_argument("--rl_rec_format_kl", type=float, default=0.5, help="RecAgent KL coefficient on format anchor tokens")
    parser.add_argument("--rl_user_reason_weight", type=float, default=0.2, help="UserAgent weak RL weight on Reason tokens")
    parser.add_argument("--rl_user_reason_kl", type=float, default=2.0, help="UserAgent strong KL coefficient on Reason tokens")
    parser.add_argument("--rl_train_strategy", type=str, default="single", help="RL training strategy: single or group")
    parser.add_argument("--rl_group_user_batch", type=int, default=1, help="users sampled per group step when rl_train_strategy=group")
    parser.add_argument("--rl_group_relative_norm", type=str2bool, default=True, help="z-normalize relative rewards inside each user group")
    parser.add_argument("--rl_adapter_rec_name", type=str, default="rec_rl_adapter", help="adapter name for RecAgent")
    parser.add_argument("--rl_adapter_user_name", type=str, default="user_rl_adapter", help="adapter name for UserAgent")
    parser.add_argument("--rl_action_strength_click", type=float, default=1.0, help="acceptance intensity a for action=click")
    parser.add_argument("--rl_action_strength_star", type=float, default=0.7, help="acceptance intensity a for action=star")
    parser.add_argument("--rl_action_strength_skip", type=float, default=0.45, help="acceptance intensity a for action=skip")
    parser.add_argument("--rl_action_strength_dislike", type=float, default=0.15, help="acceptance intensity a for action=dislike")
    parser.add_argument("--rl_reward_decay_lambda", type=float, default=0.9, help="exponential decay strength for rec reward before first hit")
    parser.add_argument("--rl_reward_decay_max", type=float, default=2.5, help="upper bound of rec reward decay multiplier D")

    # ===== self-distillation ===== #
    parser.add_argument(
        "--rl_self_distill_mode",
        type=str,
        default="none",
        help="self-distillation mode: none, scheme1, scheme2, scheme3 (aliases: 1/2/3, loss/weight/sdpo)"
    )
    parser.add_argument(
        "--rl_sd_loss_coef",
        type=float,
        default=0.2,
        help="scheme1: coefficient for auxiliary distillation loss"
    )
    parser.add_argument(
        "--rl_sd_temperature",
        type=float,
        default=1.0,
        help="temperature for teacher-student logp gap scaling"
    )
    parser.add_argument(
        "--rl_sd_dynamic_scale",
        type=float,
        default=0.8,
        help="scheme2: disagreement strength for dynamic sample/token weighting"
    )
    parser.add_argument(
        "--rl_sd_weight_clip_min",
        type=float,
        default=0.5,
        help="scheme2: minimum dynamic weight after normalization"
    )
    parser.add_argument(
        "--rl_sd_weight_clip_max",
        type=float,
        default=2.0,
        help="scheme2: maximum dynamic weight after normalization"
    )
    parser.add_argument(
        "--rl_sdpo_pref_scale",
        type=float,
        default=1.0,
        help="scheme3: scale for SDPO-style teacher preference objective"
    )
    parser.add_argument(
        "--rl_sd_feedback_max_chars",
        type=int,
        default=1200,
        help="max chars of feedback/privileged info appended to teacher prompt"
    )
    parser.add_argument(
        "--rl_sd_teacher_update_mode",
        type=str,
        default="frozen",
        help="teacher update mode for self-distillation: frozen or ema"
    )
    parser.add_argument(
        "--rl_sd_teacher_ema_decay",
        type=float,
        default=0.995,
        help="EMA decay for teacher update when rl_sd_teacher_update_mode=ema"
    )

    return parser.parse_known_args()[0]
