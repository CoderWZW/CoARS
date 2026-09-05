# recommender/agent/RecoWorld.py
import os
import sys
import json
import time
import glob
import math
import re
import gc
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

BOT = None
BOT_LOCK = threading.Lock()
BOT_INIT_LOCK = threading.Lock()


# ==========================================

# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
RecoWorld_sub_package_paths = [
    os.path.join(current_dir, 'RecoWorld'),
    os.path.join(current_dir, 'RecoWorld'),
]

for pkg_path in RecoWorld_sub_package_paths:
    if os.path.exists(pkg_path) and pkg_path not in sys.path:
        sys.path.insert(0, pkg_path)
        break

try:
    from utils.agent import RecAgent, UserModelAgent, llm_request
    from utils.regular_function import split_rec_reponse, split_user_response
    from utils.local_request import QwenLocal
    from dataset.afl_dataset import AFLDataset
    print("[RecoWorld] Dependencies loaded successfully from RecoWorld sub-package.")
except ImportError as e:
    print(f"[RecoWorld] CRITICAL ERROR: Could not import dependencies: {e}")
    RecAgent = None
    UserModelAgent = None
    llm_request = None
    ML1MDataset = None


class RecoWorld:
    """
    RecoWorld = SASRec(RecBole) prior + LLM Agent reranking.
    """

    def __init__(self, args, data):
        print("Recommender: RecoWorld (SASRec + Agent Reranking)")
        self.args = args
        self.data = data
        self.use_candidate_prior =args.use_candidate_prior

        self.tool_model = None    # SASRec wrapper (RecBole)
        self.model = None         # RecBole model


        self.item_num = int(self.data.item_num)
        self.state_size = 50
        self.cached_user_embs = {}
        self.final_item_embs = None
        self.agent_results = {}
        self._item_user_index = None
        self._user_hist_index = None
        self._item_user_index_lock = threading.Lock()
        self._memory_locks_guard = threading.Lock()
        self._memory_locks = {}
        self._rl_buffer_lock = threading.Lock()
        self._interaction_records = []
        self._rec_rl_records = []
        self._user_rl_records = []
        self._progress_lock = threading.Lock()
        self._onpolicy_update_attempts = 0
        self._onpolicy_update_success = 0
        self._onpolicy_update_fail = 0
        self._test_onpolicy_update_attempts = 0
        self._test_onpolicy_update_success = 0
        self._test_onpolicy_update_fail = 0

        self._active_rec_adapter_name = None
        self._active_user_adapter_name = None
        self._active_rec_adapter_path = None
        self._active_user_adapter_path = None

        # TopK
        if hasattr(self.args, 'topK'):
            self.max_N = max([int(n) for n in str(self.args.topK).split(',')])
        else:
            self.max_N = 10
            
        self.worker_init(self.args)

    @staticmethod
    def worker_init(args):
        global BOT

        with BOT_INIT_LOCK:
            if BOT is not None:
                return

            if "Qwen3-8B" in str(getattr(args, "model", "")):
                print(f"[worker {os.getpid()}] loading local Qwen model ...")
                BOT = QwenLocal(model_path=args.local_model_path)
                BOT.set_generation_config(max_new_tokens=512, do_sample=False)
            else:
                BOT = None

    # =========================================================================

    # =========================================================================

    def _to_internal_id(self, raw_id, is_user=True):
        mapping = self.data.user if is_user else self.data.item
        if raw_id is None:
            return None
        val = mapping.get(str(raw_id))
        return int(val) if val is not None else None

    def _to_raw_id(self, internal_id, is_user=True):
        mapping = self.data.id2user if is_user else self.data.id2item
        if internal_id is None:
            return None
        val = mapping.get(int(internal_id))
        return str(val) if val is not None else None

    def _get_item_display_name(self, internal_item_id):
        if internal_item_id is None:
            return "Unknown"

        name = None
        if hasattr(self.data, 'get_item_meta'):
            try:
                meta = self.data.get_item_meta(internal_item_id, fields=None)
                if isinstance(meta, dict):
                    if 'title' in meta and meta['title']:
                        name = str(meta['title'])
            except Exception:
                name = None

        if not name:
            name = self._to_raw_id(internal_item_id, is_user=False) or "Unknown"

        name = str(name)
        return name.split(', The')[0].strip() if '| ' in name else name

    def _format_item_sequence_names(self, seq_int, max_show=10):
        if not seq_int:
            return ""
        names = []
        for iid in list(seq_int)[-max_show:]:
            try:
                iid_int = int(iid)
            except Exception:
                continue
            names.append(self.id2name_cache.get(iid_int, self._get_item_display_name(iid_int)))
        return ", ".join(names)

    def _resolve_stage_user_limit(self, stage: str):
        key = "val_user_num" if str(stage) == "val" else "test_user_num"
        raw = getattr(self.args, key, "all")
        if raw is None:
            return None
        s = str(raw).strip().lower()
        if s in ("", "all", "full", "none", "-1", "0"):
            return None
        try:
            n = int(float(s))
            return n if n > 0 else None
        except Exception:
            return None

    def _apply_stage_user_limit(self, users, stage: str):
        users = list(dict.fromkeys([str(u) for u in (users or [])]))
        limit = self._resolve_stage_user_limit(stage)
        if limit is None:
            print(f"[RecoWorld][UserLimit] stage={stage} using all users: {len(users)}")
            return users
        limited = users[:limit]
        print(f"[RecoWorld][UserLimit] stage={stage} limited users: {len(limited)}/{len(users)} (limit={limit})")
        return limited

    # =========================================================================

    # =========================================================================

    def train(self, save_dir=None,root_dir=None, **kwargs):
        if self.tool_model is None:
            raise ValueError("Error: tool_model (SASRec wrapper) not injected from ARLib.")
        if not hasattr(self.tool_model, "recbole_model") or self.tool_model.recbole_model is None:
            raise ValueError("Error: tool_model not loaded. Please ensure tool_model.load(...) called.")
        self._print_rl_mode_hint(stage="train")

        self.model = self.tool_model.recbole_model
        self.tool_model.arlib_dataset = self.data

        try:
            self.state_size = int(self.tool_model.recbole_config['MAX_ITEM_LIST_LENGTH'])
        except Exception:
            self.state_size = getattr(self, "state_size", 50)

        self.precompute_embeddings_recbole()

        # test candidates -> prior_csv/SASRec.csv
        candidates_map = self._load_candidate_json(save_dir=root_dir)
        self._generate_prior_score_csv(
            candidates_map,
            output_dir=save_dir,
            use_candidates=self.use_candidate_prior
        )

        # val prior -> prior_csv/SASRec_val.csv
        # candidates_val.json is optional; SASRec_val.csv should be generated if missing.
        val_csv_path = os.path.join(save_dir, "prior_csv", "SASRec_val.csv") if save_dir else None
        if val_csv_path and os.path.exists(val_csv_path):
            print(f"Found existing val prior CSV: {val_csv_path}, skip regeneration.")
        else:
            candidates_val_map = self._load_candidate_json(save_dir=root_dir, suffix="_val")
            use_candidates_val = bool(self.use_candidate_prior and candidates_val_map)
            if self.use_candidate_prior and not candidates_val_map:
                print("Warning: candidates_val.json missing/empty, fallback to full-sort for SASRec_val.csv.")

            self._generate_prior_score_csv(
                candidates_val_map,
                output_dir=save_dir,
                use_candidates=use_candidates_val,
                suffix="_val"
            )


        self._reset_rl_buffers()
        self._onpolicy_update_attempts = 0
        self._onpolicy_update_success = 0
        self._onpolicy_update_fail = 0
        onpolicy_mode = str(getattr(self.args, "rl_update_mode", "offline")).strip().lower() == "onpolicy"
        if onpolicy_mode:
            print("[RecoWorld][RL] rl_update_mode=onpolicy: run incremental LoRA update after each val user.")
            print(f"[RecoWorld][RL] onpolicy update interval={max(1, int(getattr(self.args, 'rl_onpolicy_update_interval', 1)))} users")
        self._warmup_agent_memory_on_val(
            save_dir=save_dir,
            root_dir=root_dir,
            collect_rl=True,
            online_rl=onpolicy_mode
        )
        self._dump_interaction_buffers(save_dir=save_dir, stage="val")
        if onpolicy_mode:
            final_report = {
                "stage": "val",
                "enabled": bool(getattr(self.args, "enable_rl_lora", False)),
                "status": "online_done",
                "reason": "onpolicy updates executed after each user",
                "onpolicy_update_attempts": int(self._onpolicy_update_attempts),
                "onpolicy_update_success": int(self._onpolicy_update_success),
                "onpolicy_update_fail": int(self._onpolicy_update_fail),
                "rec_result": None,
                "user_result": None,
                "rec_adapter_dir": os.path.join(save_dir, "rl_adapters", "rec") if save_dir else None,
                "user_adapter_dir": os.path.join(save_dir, "rl_adapters", "user") if save_dir else None,
                "rec_adapter_name": str(getattr(self.args, "rl_adapter_rec_name", "rec_rl_adapter")),
                "user_adapter_name": str(getattr(self.args, "rl_adapter_user_name", "user_rl_adapter")),
            }
            self._write_rl_train_report(save_dir, "val", final_report)
        else:
            self._train_rl_adapters_with_interaction_data(save_dir=save_dir, stage="val")
        self._print_memory_summary(save_dir)
        if save_dir:
            print(f"[RecoWorld] Artifacts saved under: {save_dir}")
            print(f"[RecoWorld] Prior CSV(test): {os.path.join(save_dir, 'prior_csv', 'SASRec.csv')}")
            print(f"[RecoWorld] Prior CSV(val): {os.path.join(save_dir, 'prior_csv', 'SASRec_val.csv')}")
            print(f"[RecoWorld] RL data dir: {os.path.join(save_dir, 'rl_data')}")
            print(f"[RecoWorld] RL adapters dir: {os.path.join(save_dir, 'rl_adapters')}")

    def _load_candidate_json(self, save_dir, suffix: str = ""):
        file_name = f"candidates{suffix}.json"
        candidate_path = os.path.join(save_dir, file_name) if save_dir else None
        if candidate_path and os.path.exists(candidate_path):
            print(f"Loading candidates from {candidate_path}")
            with open(candidate_path, 'r', encoding="utf-8") as f:
                return json.load(f)

        print(f"Warning: {file_name} not found in {save_dir}")
        return {}

    def _generate_prior_score_csv(
        self,
        candidates_map,
        output_dir=None,
        use_candidates: bool = False,
        topk: int = 20,
        filter_seen: bool = True,
        suffix: str = "",
    ):
        print(f"Generating Prior CSV with use_candidates={use_candidates}...!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        out_dir = os.path.join(output_dir, "prior_csv")
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, f"SASRec{suffix}.csv")
        print(f"Generating Prior CSV -> {csv_path}")


        eval_data = getattr(self.data, 'val_data', []) if suffix == "_val" else getattr(self.data, 'test_data', [])
        test_targets = {}
        stage_histories = {}
        for x in eval_data:
            u_int = x[0]
            i_int = x[1]
            u_raw = self._to_raw_id(u_int, is_user=True)
            i_raw = self._to_raw_id(i_int, is_user=False)
            if u_raw is not None and i_raw is not None:
                u_raw = str(u_raw)
                test_targets[u_raw] = str(i_raw)
                if suffix == "_val":
                    hist = x[4] if len(x) > 4 and x[4] is not None else []
                    stage_histories[u_raw] = list(hist)


        target_users = list(test_targets.keys())
        if not target_users:

            if use_candidates and candidates_map:
                target_users = list(candidates_map.keys())
            else:
                target_users = []
        stage = "val" if suffix == "_val" else "test"
        target_users = self._apply_stage_user_limit(target_users, stage=stage)

        csv_data = []
        batch_size = 64

        desc = "Scoring Candidates" if use_candidates else "Scoring FullSort"
        for start in tqdm(range(0, len(target_users), batch_size), desc=desc):
            batch_users = target_users[start: start + batch_size]

            for u_raw in batch_users:
                # User Raw -> ARLib Internal ID
                u_int = self._to_internal_id(u_raw, is_user=True)
                if u_int is None:
                    continue


                if suffix == "_val":
                    seq_int = stage_histories.get(str(u_raw), [])
                else:
                    seq_int = self.data.get_user_history_by_internal_id(u_int)
                if seq_int is None:
                    seq_int = []
                seq_int = seq_int[-self.state_size:]

                try:
                    best_i_int = None
                    best_raw = None

                    if use_candidates:
                        

                        cands_raw = candidates_map.get(u_raw, []) if candidates_map else []
                        if not cands_raw:
                            continue

                        cands_int = []
                        for c in cands_raw:
                            ci = self._to_internal_id(c, is_user=False)
                            if ci is not None:
                                cands_int.append(ci)
                        if not cands_int:
                            continue

                        scores_dict = self.tool_model.predict_with_sequence(seq_int, cands_int)
                        if not scores_dict:
                            continue

                        best_i_int = max(scores_dict, key=scores_dict.get)
                        best_raw = self._to_raw_id(best_i_int, is_user=False)

                    else:


                        print("**********No candidates provided, running full-sort recommendation for user {}...".format(u_raw))
                        top_list = self.tool_model.recommend_topk_all_items(
                            item_sequence=seq_int,
                            k=topk,
                            filter_seen=filter_seen,
                            exclude_items=None,
                            with_scores=True,
                            with_names=False
                        )
                        if not top_list:
                            continue

                        top1 = top_list[0]
                        best_i_int = top1.get("item_int", None)
                        best_raw = top1.get("item_raw", None)


                        if best_i_int is None and best_raw is not None:
                            best_i_int = self._to_internal_id(str(best_raw), is_user=False)

                    if best_i_int is None and best_raw is None:
                        continue


                    best_name = self._get_item_display_name(best_i_int) if best_i_int is not None else str(best_raw)
                    if best_raw is None and best_i_int is not None:
                        best_raw = self._to_raw_id(best_i_int, is_user=False)

                    # 5) Ground Truth
                    real_raw = test_targets.get(u_raw)
                    real_i_int = self._to_internal_id(real_raw, is_user=False) if real_raw else None
                    real_name = self._get_item_display_name(real_i_int) if real_i_int is not None else None

                    csv_data.append({
                        'id': u_raw,
                        'user_id': u_raw,
                        'generate': best_name,
                        'real': real_name,
                        'generate_raw_item': best_raw,
                        'real_raw_item': real_raw
                    })

                except Exception:
                    continue

        cols = ['id', 'user_id', 'generate', 'real', 'generate_raw_item', 'real_raw_item']
        pd.DataFrame(csv_data, columns=cols).to_csv(csv_path, index=False)
        if csv_data:
            print(f"Saved {len(csv_data)} rows to {csv_path}")
        else:
            print(f"Warning: No prior CSV rows generated. Created empty file at {csv_path}.")


    # =========================================================================

    # =========================================================================

    def _build_gt(self, stage: str = "test"):
        """
        return: dict {u_raw(str): gt_item_int(ARLib internal id)}
        """
        gt = {}
        source = getattr(self.data, 'val_data', []) if stage == "val" else getattr(self.data, 'test_data', [])
        for x in source:
            u_int = x[0]
            i_int = x[1]
            u_raw = self._to_raw_id(u_int, is_user=True)
            if u_raw is None:
                continue
            gt[str(u_raw)] = int(i_int)
        return gt

    def test(self, save_dir=None,root_dir=None, **kwargs):
        print('Evaluating RecoWorld (Agent Reranking)...')
        self._print_rl_mode_hint(stage="test")
        self.agent_results = {}
        use_rl_in_test = bool(getattr(self.args, "use_rl_lora_in_test", True))
        if use_rl_in_test:
            self._ensure_rl_adapters_loaded(save_dir=save_dir)
        else:
            print("[RecoWorld][RL] use_rl_lora_in_test=False, test() will use base model (no RL adapter).")
        test_onpolicy = bool(getattr(self.args, "rl_onpolicy_in_test", False)) and bool(getattr(self.args, "enable_rl_lora", False))
        if test_onpolicy:
            print("[RecoWorld][RL] rl_onpolicy_in_test=True: will run online RL updates during test.")
            print(f"[RecoWorld][RL] onpolicy test update interval={max(1, int(getattr(self.args, 'rl_onpolicy_update_interval', 1)))} users")
            self._test_onpolicy_update_attempts = 0
            self._test_onpolicy_update_success = 0
            self._test_onpolicy_update_fail = 0

        agent_args = self._prepare_agent_args(for_test=True)
        agent_dataset = self._load_agent_dataset(root_dir, stage='test', suffix='')
        prior_recs = self._load_prior_recs(save_dir=save_dir, suffix='')

        self.id2name_cache = {iid: self._get_item_display_name(iid) for iid in self.data.id2item.keys()}

        test_users = []
        test_data = getattr(self.data, 'test_data', [])
        for x in test_data:
            u_raw = self._to_raw_id(x[0], is_user=True)
            if u_raw is not None:
                test_users.append(str(u_raw))
        test_users = self._apply_stage_user_limit(test_users, stage="test")

        done_users = set()
        resume_skipped_users = []
        resume_test = bool(getattr(self.args, "resume_test_infer", True))
        if resume_test:
            done_users = self._load_completed_users(save_dir, stage="test")
            if done_users:
                before = len(test_users)
                resume_skipped_users = [u for u in test_users if str(u) in done_users]
                test_users = [u for u in test_users if str(u) not in done_users]
                print(f"[RecoWorld][Resume] test inference resume enabled: skip {before - len(test_users)} done users, left {len(test_users)}.")
        else:
            print("[RecoWorld][Resume] test inference resume disabled.")

        print(f"Testing on {len(test_users)} users using ThreadPool...")


        gt_map = self._build_gt(stage='test')  # u_raw -> gt_item_int
        report_k_raw = getattr(self.args, "report_k", None)
        try:
            report_k = int(report_k_raw) if report_k_raw is not None else int(self.max_N)
        except Exception:
            report_k = int(self.max_N)
        if report_k <= 0:
            report_k = int(self.max_N)
        report_interval = int(getattr(self.args, "report_interval", 100))

        processed = 0
        hits = 0
        metric_users = 0
        rec_correct_users = 0
        user_correct_users = 0
        both_correct_users = 0
        user_tp = 0
        user_fp = 0
        user_fn = 0
        user_tn = 0
        post_metric_users = 0
        post_rec_correct_users = 0
        post_user_correct_users = 0
        post_both_correct_users = 0
        post_user_tp = 0
        post_user_fp = 0
        post_user_fn = 0
        post_user_tn = 0
        rec_all_metric_users = 0
        rec_all_correct_users = 0

        def _handle_test_result(result):
            nonlocal hits, metric_users, rec_correct_users, user_correct_users, both_correct_users
            nonlocal user_tp, user_fp, user_fn, user_tn
            nonlocal post_metric_users, post_rec_correct_users, post_user_correct_users, post_both_correct_users
            nonlocal post_user_tp, post_user_fp, post_user_fn, post_user_tn
            nonlocal rec_all_metric_users, rec_all_correct_users
            if not result:
                return
            u_key, _, internal_recs_list, run_outcome = result
            if save_dir and not (isinstance(run_outcome, dict) and bool(run_outcome.get("recovered_from_memory", False))):
                self._mark_user_completed(save_dir, stage="test", u_raw=u_key)
            if internal_recs_list:
                u_int = self._to_internal_id(u_key, is_user=True)
                if u_int is not None:
                    self.agent_results[u_int] = internal_recs_list
                gt_i = gt_map.get(str(u_key))
                if gt_i is not None and int(gt_i) in set(internal_recs_list[:report_k]):
                    hits += 1
            if run_outcome is None:
                return
            rec_any_user = None
            epoch_outcomes = run_outcome.get("test_stage_epoch_outcomes")
            if isinstance(epoch_outcomes, list) and epoch_outcomes:
                rec_flags = [bool(x.get("rec_correct")) for x in epoch_outcomes if isinstance(x, dict) and x.get("rec_correct") is not None]
                if rec_flags:
                    rec_any_user = any(rec_flags)
            else:
                rec_last = run_outcome.get("rec_correct")
                if rec_last is not None:
                    rec_any_user = bool(rec_last)
            if rec_any_user is not None:
                rec_all_metric_users += 1
                if rec_any_user:
                    rec_all_correct_users += 1
            epoch_outcomes = run_outcome.get("test_stage_epoch_outcomes")
            if isinstance(epoch_outcomes, list) and epoch_outcomes:
                for epoch_outcome in epoch_outcomes:
                    if not isinstance(epoch_outcome, dict):
                        continue
                    rec_ok = epoch_outcome.get("rec_correct")
                    user_accept = epoch_outcome.get("user_accept")
                    both_ok = epoch_outcome.get("full_correct")
                    if rec_ok is None or user_accept is None:
                        continue
                    metric_users += 1
                    rec_ok = bool(rec_ok)
                    user_accept = bool(user_accept)
                    both_ok = bool(both_ok) if both_ok is not None else (rec_ok and user_accept)
                    if rec_ok:
                        rec_correct_users += 1
                    if user_accept == rec_ok:
                        user_correct_users += 1
                    if user_accept and rec_ok:
                        user_tp += 1
                    elif user_accept and (not rec_ok):
                        user_fp += 1
                    elif (not user_accept) and rec_ok:
                        user_fn += 1
                    else:
                        user_tn += 1
                    if both_ok:
                        both_correct_users += 1
                    if test_onpolicy and self._test_onpolicy_update_success > 0:
                        post_metric_users += 1
                        if rec_ok:
                            post_rec_correct_users += 1
                        if user_accept == rec_ok:
                            post_user_correct_users += 1
                        if user_accept and rec_ok:
                            post_user_tp += 1
                        elif user_accept and (not rec_ok):
                            post_user_fp += 1
                        elif (not user_accept) and rec_ok:
                            post_user_fn += 1
                        else:
                            post_user_tn += 1
                        if both_ok:
                            post_both_correct_users += 1
                return

            rec_ok = run_outcome.get("rec_correct")
            user_accept = run_outcome.get("user_accept")
            both_ok = run_outcome.get("full_correct")
            if rec_ok is None or user_accept is None:
                return
            metric_users += 1
            rec_ok = bool(rec_ok)
            user_accept = bool(user_accept)
            both_ok = bool(both_ok) if both_ok is not None else (rec_ok and user_accept)
            if rec_ok:
                rec_correct_users += 1
            if user_accept == rec_ok:
                user_correct_users += 1
            if user_accept and rec_ok:
                user_tp += 1
            elif user_accept and (not rec_ok):
                user_fp += 1
            elif (not user_accept) and rec_ok:
                user_fn += 1
            else:
                user_tn += 1
            if both_ok:
                both_correct_users += 1
            if test_onpolicy and self._test_onpolicy_update_success > 0:
                post_metric_users += 1
                if rec_ok:
                    post_rec_correct_users += 1
                if user_accept == rec_ok:
                    post_user_correct_users += 1
                if user_accept and rec_ok:
                    post_user_tp += 1
                elif user_accept and (not rec_ok):
                    post_user_fp += 1
                elif (not user_accept) and rec_ok:
                    post_user_fn += 1
                else:
                    post_user_tn += 1
                if both_ok:
                    post_both_correct_users += 1

        recovered = 0
        if resume_test and resume_skipped_users:
            for u_raw in resume_skipped_users:
                recovered_result = self._rebuild_test_result_from_memory(
                    save_dir=save_dir,
                    u_raw=u_raw,
                    agent_dataset=agent_dataset,
                )
                if recovered_result:
                    _handle_test_result(recovered_result)
                    recovered += 1
            print(f"[RecoWorld][Resume] restored {recovered} done users from memory for metric aggregation.")

        if test_onpolicy:
            print("[RecoWorld][RL] onpolicy test enabled: strict sequential infer->update barrier mode")
            for u_raw in tqdm(test_users, total=len(test_users), desc="Agent Reasoning (OnPolicy)"):
                result = self._process_single_user_agent(
                    u_raw, agent_args, agent_dataset, prior_recs, save_dir, "test", gt_map, True
                )
                processed += 1
                _handle_test_result(result)

                if save_dir and result:
                    interval = max(1, int(getattr(self.args, "rl_onpolicy_update_interval", 1)))
                    should_update = (processed % interval == 0) or (processed == len(test_users))
                    if should_update:
                        self._test_onpolicy_update_attempts += 1
                        self._dump_interaction_buffers(
                            save_dir=save_dir,
                            stage="test",
                            merge_existing=False,
                            consume=True
                        )
                        up_report = self._train_rl_adapters_with_interaction_data(save_dir=save_dir, stage="test")
                        if isinstance(up_report, dict) and up_report.get("status") == "trained":
                            self._test_onpolicy_update_success += 1
                        else:
                            self._test_onpolicy_update_fail += 1
                if report_interval > 0 and (processed % report_interval == 0 or processed == len(test_users)):
                    hr = hits / max(1, processed)
                    tqdm.write(f"[RecoWorld][HR@{report_k}] processed={processed}/{len(test_users)} hits={hits} hr={hr:.4f}")
        else:
            max_workers = self.args.agent_workers
            print(f"Using max_workers={max_workers} for agent processing...!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._process_single_user_agent,
                        u_raw,
                        agent_args,
                        agent_dataset,
                        prior_recs,
                        save_dir,
                        "test",
                        gt_map,
                        False
                    ): u_raw
                    for u_raw in test_users
                }

                for future in tqdm(as_completed(futures), total=len(futures), desc="Agent Reasoning"):
                    result = None
                    try:
                        result = future.result()
                    except Exception:
                        result = None
                    processed += 1
                    _handle_test_result(result)
                    if report_interval > 0 and (processed % report_interval == 0 or processed == len(test_users)):
                        hr = hits / max(1, processed)
                        tqdm.write(f"[RecoWorld][HR@{report_k}] processed={processed}/{len(test_users)} hits={hits} hr={hr:.4f}")

        if metric_users > 0:
            rec_acc = rec_correct_users / metric_users
            user_acc = user_correct_users / metric_users
            both_acc = both_correct_users / metric_users
            user_precision = user_tp / max(1, user_tp + user_fp)
            user_recall = user_tp / max(1, user_tp + user_fn)
            user_f1 = 0.0 if (user_precision + user_recall) <= 1e-12 else (
                2.0 * user_precision * user_recall / (user_precision + user_recall)
            )
            print(
                f"[RecoWorld][TEST-METRICS] users={metric_users} | "
                f"rec_acc={rec_acc:.4f} ({rec_correct_users}/{metric_users}) | "
                f"user_acc={user_acc:.4f} ({user_correct_users}/{metric_users}) | "
                f"both_acc={both_acc:.4f} ({both_correct_users}/{metric_users}) | "
                f"user_precision={user_precision:.4f} | "
                f"user_recall={user_recall:.4f} | "
                f"user_f1={user_f1:.4f}"
            )
        else:
            rec_acc = None
            user_acc = None
            both_acc = None
            user_precision = None
            user_recall = None
            user_f1 = None
            print("[RecoWorld][TEST-METRICS] No valid user outcomes collected.")

        if rec_all_metric_users > 0:
            rec_all_acc = rec_all_correct_users / rec_all_metric_users
            print(f"[RecoWorld][TEST-METRICS] rec_all_acc={rec_all_acc:.4f} ({rec_all_correct_users}/{rec_all_metric_users})")
        else:
            rec_all_acc = None

        if post_metric_users > 0:
            post_rec_acc = post_rec_correct_users / post_metric_users
            post_user_acc = post_user_correct_users / post_metric_users
            post_both_acc = post_both_correct_users / post_metric_users
            post_user_precision = post_user_tp / max(1, post_user_tp + post_user_fp)
            post_user_recall = post_user_tp / max(1, post_user_tp + post_user_fn)
            post_user_f1 = 0.0 if (post_user_precision + post_user_recall) <= 1e-12 else (
                2.0 * post_user_precision * post_user_recall / (post_user_precision + post_user_recall)
            )
            print(
                f"[RecoWorld][TEST-POST-UPDATE] users={post_metric_users} | "
                f"rec_acc={post_rec_acc:.4f} | user_acc={post_user_acc:.4f} | "
                f"both_acc={post_both_acc:.4f} | user_precision={post_user_precision:.4f} | "
                f"user_recall={post_user_recall:.4f} | user_f1={post_user_f1:.4f}"
            )
        else:
            post_rec_acc = None
            post_user_acc = None
            post_both_acc = None
            post_user_precision = None
            post_user_recall = None
            post_user_f1 = None

        overall_metrics = self._compute_overall_topk_metrics()
        test_metrics = {
            "stage": "test",
            "ts": int(time.time()),
            "report_k": int(report_k),
            "processed_users": int(processed),
            "hr_hits": int(hits),
            "hr_at_k": float(hits / max(1, processed)),
            "metric_users": int(metric_users),
            "rec_correct_users": int(rec_correct_users),
            "rec_all_metric_users": int(rec_all_metric_users),
            "rec_all_correct_users": int(rec_all_correct_users),
            "user_correct_users": int(user_correct_users),
            "both_correct_users": int(both_correct_users),
            "user_tp": int(user_tp),
            "user_fp": int(user_fp),
            "user_fn": int(user_fn),
            "user_tn": int(user_tn),
            "rec_acc": float(rec_acc) if rec_acc is not None else None,
            "rec_all_acc": float(rec_all_acc) if rec_all_acc is not None else None,
            "user_acc": float(user_acc) if user_acc is not None else None,
            "both_acc": float(both_acc) if both_acc is not None else None,
            "user_precision": float(user_precision) if user_precision is not None else None,
            "user_recall": float(user_recall) if user_recall is not None else None,
            "user_f1": float(user_f1) if user_f1 is not None else None,
            "post_update_phase_users": int(post_metric_users),
            "post_update_phase_rec_acc": float(post_rec_acc) if post_rec_acc is not None else None,
            "post_update_phase_user_acc": float(post_user_acc) if post_user_acc is not None else None,
            "post_update_phase_both_acc": float(post_both_acc) if post_both_acc is not None else None,
            "post_update_phase_user_precision": float(post_user_precision) if post_user_precision is not None else None,
            "post_update_phase_user_recall": float(post_user_recall) if post_user_recall is not None else None,
            "post_update_phase_user_f1": float(post_user_f1) if post_user_f1 is not None else None,
            "test_onpolicy_enabled": bool(test_onpolicy),
            "test_onpolicy_update_interval": int(max(1, int(getattr(self.args, "rl_onpolicy_update_interval", 1)))),
            "test_onpolicy_update_attempts": int(self._test_onpolicy_update_attempts),
            "test_onpolicy_update_success": int(self._test_onpolicy_update_success),
            "test_onpolicy_update_fail": int(self._test_onpolicy_update_fail),
            "enable_rl_lora": bool(getattr(self.args, "enable_rl_lora", False)),
            "use_rl_lora_in_test": bool(getattr(self.args, "use_rl_lora_in_test", True)),
            "overall_topk_metrics": overall_metrics,
        }
        self._write_test_metrics(save_dir, test_metrics)

        return self.agent_results

    def _warmup_agent_memory_on_val(self, save_dir=None, root_dir=None, collect_rl=False, online_rl=False):
        print('Warming up RecoWorld agent memory on val set...')

        agent_args = self._prepare_agent_args()
        agent_dataset = self._load_agent_dataset(root_dir, stage='val', suffix='_val')
        prior_recs = self._load_prior_recs(save_dir=save_dir, suffix='_val')

        self.id2name_cache = {iid: self._get_item_display_name(iid) for iid in self.data.id2item.keys()}

        val_users = []
        val_data = getattr(self.data, 'val_data', [])
        for x in val_data:
            u_raw = self._to_raw_id(x[0], is_user=True)
            if u_raw is not None:
                val_users.append(str(u_raw))
        val_users = self._apply_stage_user_limit(val_users, stage="val")

        resume_warmup = bool(getattr(self.args, "resume_val_warmup", True))
        if resume_warmup:
            done_users = self._load_completed_users(save_dir, stage="val")
            if done_users:
                before = len(val_users)
                kept_users = []
                skipped = 0
                rerun_incomplete = 0
                for u in val_users:
                    u_str = str(u)
                    if u_str not in done_users:
                        kept_users.append(u_str)
                        continue
                    if self._has_stage_full_correct(save_dir, u_str, stage="val"):
                        skipped += 1
                    else:
                        kept_users.append(u_str)
                        rerun_incomplete += 1
                val_users = kept_users
                print(
                    f"[RecoWorld][Resume] val warmup resume enabled: "
                    f"skip={skipped}, rerun_incomplete={rerun_incomplete}, left={len(val_users)} (from {before})."
                )
        else:
            print("[RecoWorld][Resume] val warmup resume disabled.")

        print(f"Warming up on {len(val_users)} val users using ThreadPool...")

        gt_map = self._build_gt(stage='val')
        report_k_raw = getattr(self.args, "report_k", None)
        try:
            report_k = int(report_k_raw) if report_k_raw is not None else int(self.max_N)
        except Exception:
            report_k = int(self.max_N)
        if report_k <= 0:
            report_k = int(self.max_N)
        report_interval = int(getattr(self.args, "report_interval", 100))
        processed = 0
        hits = 0

        def _handle_val_result(result):
            nonlocal hits
            if not result:
                return
            u_key, _, internal_recs_list, _ = result
            if resume_warmup:
                self._mark_user_completed(save_dir, stage="val", u_raw=u_key)
            gt_i = gt_map.get(str(u_key))
            if gt_i is not None and int(gt_i) in set(internal_recs_list[:report_k]):
                hits += 1

        if online_rl and collect_rl:
            print("[RecoWorld][RL] onpolicy val enabled: strict sequential infer->update barrier mode")
            for u_raw in tqdm(val_users, total=len(val_users), desc="Agent Warmup (Val OnPolicy)"):
                result = self._process_single_user_agent(
                    u_raw, agent_args, agent_dataset, prior_recs, save_dir, "val", gt_map, True
                )
                processed += 1
                _handle_val_result(result)
                if result:
                    interval = max(1, int(getattr(self.args, "rl_onpolicy_update_interval", 1)))
                    should_update = (processed % interval == 0) or (processed == len(val_users))
                    if should_update:
                        self._onpolicy_update_attempts += 1
                        self._dump_interaction_buffers(
                            save_dir=save_dir,
                            stage="val",
                            merge_existing=False,
                            consume=True
                        )
                        report = self._train_rl_adapters_with_interaction_data(save_dir=save_dir, stage="val")
                        if isinstance(report, dict) and report.get("status") == "trained":
                            self._onpolicy_update_success += 1
                        else:
                            self._onpolicy_update_fail += 1
                if report_interval > 0 and (processed % report_interval == 0 or processed == len(val_users)):
                    hr = hits / max(1, processed)
                    tqdm.write(f"[RecoWorld][VAL-HR@{report_k}] processed={processed}/{len(val_users)} hits={hits} hr={hr:.4f}")
        else:
            max_workers = self.args.agent_workers
            print(f"Using max_workers={max_workers} for val warmup...!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._process_single_user_agent,
                        u_raw,
                        agent_args,
                        agent_dataset,
                        prior_recs,
                        save_dir,
                        "val",
                        gt_map,
                        collect_rl
                    ): u_raw
                    for u_raw in val_users
                }

                for future in tqdm(as_completed(futures), total=len(futures), desc="Agent Warmup (Val)"):
                    result = None
                    try:
                        result = future.result()
                    except Exception:
                        result = None
                    processed += 1
                    _handle_val_result(result)
                    if report_interval > 0 and (processed % report_interval == 0 or processed == len(val_users)):
                        hr = hits / max(1, processed)
                        tqdm.write(f"[RecoWorld][VAL-HR@{report_k}] processed={processed}/{len(val_users)} hits={hits} hr={hr:.4f}")

    def _process_single_user_agent(
        self,
        u_raw,
        agent_args,
        agent_dataset,
        prior_recs,
        save_dir,
        stage="test",
        gt_map=None,
        collect_rl=False
    ):
        try:
            # Sync latest BOT/adapters for on-policy mode. The global BOT may be
            # recreated after RL updates, so stale local_bot references can break chat().
            global BOT, BOT_LOCK
            with BOT_INIT_LOCK:
                agent_args.local_bot = BOT
                agent_args.local_bot_lock = BOT_LOCK
            agent_args.rec_adapter_name = self._active_rec_adapter_name
            agent_args.user_adapter_name = self._active_user_adapter_name

            sample = agent_dataset.get(u_raw)
            # print(f"Processing user {u_raw} with agent... Prior rec: {prior_recs.get(u_raw, 'None')}")
            # print(f"Sample keys: {sample if sample else 'No sample'}")
            if not sample:
                return None

            data_sample = sample.copy()
            data_sample['prior_answer'] = prior_recs.get(u_raw, "Unknown")

            u_int = self._to_internal_id(u_raw, is_user=True)
            if u_int is None:
                return None


            seq_int = data_sample.get("seq", None)
            if not seq_int:
                seq_int = self.data.get_user_history_by_internal_id(u_int) or []
            seq_int = [int(i) for i in seq_int][-self.state_size:]
            data_sample["seq"] = seq_int
            data_sample["len_seq"] = len(seq_int)
            data_sample["seq_str"] = self._format_item_sequence_names(seq_int)

            cands_source = sample.get("cans", [])
            cands_int = []
            if cands_source and isinstance(cands_source[0], int):
                cands_int = [int(x) for x in cands_source]
            else:
                cands_int = [self._to_internal_id(c, is_user=False) for c in cands_source]
                cands_int = [x for x in cands_int if x is not None]


            if len(cands_int) <= 1:
                fallback_k = max(self.max_N, 20)
                fallback_int = self._fallback_candidates_from_tool(seq_int, k=fallback_k)
                if fallback_int:
                    for iid in cands_int:
                        if iid not in fallback_int:
                            fallback_int.append(iid)
                    cands_int = fallback_int
                    print(f"[RecoWorld][CandidateFallback] user={u_raw} stage={stage} -> {len(cands_int)} candidates")

            if not cands_int:
                return None

            cand_names = [self.id2name_cache.get(i, self._get_item_display_name(i)) for i in cands_int]
            data_sample["cans"] = cands_int
            data_sample["len_cans"] = len(cands_int)
            data_sample['cans_str'] = ", ".join(cand_names)

            gt_item_int = gt_map.get(str(u_raw)) if gt_map is not None else None
            rec_item_name, run_outcome = self._run_agent_loop(
                agent_args,
                data_sample,
                save_dir=save_dir,
                u_raw=u_raw,
                stage=stage,
                gt_item_int=gt_item_int,
                collect_rl=collect_rl
            )

            final_order_ints = []
            if rec_item_name:
                match_idx = -1
                clean_rec = str(rec_item_name).strip().lower()
                for idx, name in enumerate(cand_names):
                    n = str(name).lower()
                    if clean_rec in n or n in clean_rec:
                        match_idx = idx
                        break
                if match_idx != -1:
                    final_order_ints.append(cands_int[match_idx])

            for iid in cands_int:
                if iid not in final_order_ints:
                    final_order_ints.append(iid)

            rec_list_entry = [(self._to_raw_id(iid, is_user=False), 100.0 - r)
                              for r, iid in enumerate(final_order_ints[:self.max_N])]

            return (u_raw, rec_list_entry, final_order_ints[:self.max_N], run_outcome)

        except Exception:
            return None

    def _fallback_candidates_from_tool(self, seq_int, k=20):
        if not seq_int or self.tool_model is None:
            return []
        try:
            top_list = self.tool_model.recommend_topk_all_items(
                item_sequence=seq_int,
                k=max(2, int(k)),
                filter_seen=True,
                exclude_items=None,
                with_scores=False,
                with_names=False
            )
        except Exception as e:
            print(f"[RecoWorld] Warning: fallback candidates from tool failed: {e}")
            return []

        cands = []
        for row in top_list or []:
            iid = row.get("item_int", None) if isinstance(row, dict) else None
            if iid is None:
                continue
            iid = int(iid)
            if iid not in cands:
                cands.append(iid)
        return cands

    @staticmethod
    def _sanitize_user_id(u_raw):
        return str(u_raw).replace("/", "_").replace("\\", "_").replace(" ", "_")

    def _get_shared_user_memory_path(self, save_dir, u_raw):
        if not save_dir or u_raw is None:
            return None
        base_dir = os.path.join(save_dir, "agent_memory", "shared")
        os.makedirs(base_dir, exist_ok=True)
        safe_u = self._sanitize_user_id(u_raw)
        return os.path.join(base_dir, f"{safe_u}.jsonl")

    def _get_legacy_agent_memory_paths(self, save_dir, u_raw):
        if not save_dir or u_raw is None:
            return None, None
        base_dir = os.path.join(save_dir, "agent_memory")
        rec_dir = os.path.join(base_dir, "rec")
        user_dir = os.path.join(base_dir, "user")
        safe_u = self._sanitize_user_id(u_raw)
        rec_mem_path = os.path.join(rec_dir, f"{safe_u}.jsonl")
        user_mem_path = os.path.join(user_dir, f"{safe_u}.jsonl")
        return rec_mem_path, user_mem_path

    def _get_peer_user_memory_path(self, save_dir, u_raw):
        if not save_dir or u_raw is None:
            return None
        base_dir = os.path.join(save_dir, "agent_memory", "user_peer")
        os.makedirs(base_dir, exist_ok=True)
        safe_u = self._sanitize_user_id(u_raw)
        return os.path.join(base_dir, f"{safe_u}.jsonl")

    def _get_memory_file_lock(self, path):
        if not path:
            return None
        with self._memory_locks_guard:
            lock = self._memory_locks.get(path)
            if lock is None:
                lock = threading.Lock()
                self._memory_locks[path] = lock
            return lock

    def _read_jsonl_records(self, path):
        records = []
        if not path or not os.path.exists(path):
            return records
        lock = self._get_memory_file_lock(path)
        try:
            if lock is not None:
                lock.acquire()
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        continue
        except Exception as e:
            print(f"[RecoWorld] Warning: read memory failed ({path}): {e}")
        finally:
            if lock is not None and lock.locked():
                lock.release()
        return records

    @staticmethod
    def _set_agent_memory_from_records(agent, records):
        agent.info_list = list(records)
        agent.memory = [agent.build_memory(info) for info in agent.info_list]

    @staticmethod
    def _count_jsonl_lines(dir_path):
        if not dir_path or not os.path.isdir(dir_path):
            return 0, 0
        files = glob.glob(os.path.join(dir_path, "*.jsonl"))
        rows = 0
        for p in files:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rows += 1
            except Exception:
                continue
        return len(files), rows

    def _get_progress_file(self, save_dir, stage):
        if not save_dir:
            return None
        out_dir = os.path.join(save_dir, "run_progress")
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, f"{stage}_completed_users.jsonl")

    def _load_completed_users(self, save_dir, stage):
        path = self._get_progress_file(save_dir, stage)
        done = set()
        if not path or not os.path.exists(path):
            return done
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    uid = obj.get("user_id")
                    if uid is not None:
                        done.add(str(uid))
        except Exception as e:
            print(f"[RecoWorld] Warning: failed to read progress file {path}: {e}")
        return done

    def _rebuild_test_result_from_memory(self, save_dir, u_raw, agent_dataset=None):
        if not save_dir or u_raw is None:
            return None
        shared_mem_path = self._get_shared_user_memory_path(save_dir, u_raw)
        records = self._read_jsonl_records(shared_mem_path)
        if not records:
            return None

        stage_records = []
        for r in records:
            if str(r.get("record_type", "")) != "target_feedback":
                continue
            if str(r.get("stage", "")) != "test":
                continue
            stage_records.append(r)
        if not stage_records:
            return None

        def _epoch_key(rec):
            try:
                return int(rec.get("epoch"))
            except Exception:
                return 10 ** 9

        stage_records.sort(key=_epoch_key)
        last = stage_records[-1]
        rec_item_text = last.get("rec_item")

        candidate_item_ints = []
        if agent_dataset is not None:
            sample = agent_dataset.get(str(u_raw))
            if sample:
                raw_cands = sample.get("cans", []) or []
                if raw_cands:
                    if isinstance(raw_cands[0], int):
                        candidate_item_ints = [int(x) for x in raw_cands]
                    else:
                        candidate_item_ints = [self._to_internal_id(x, is_user=False) for x in raw_cands]
                        candidate_item_ints = [x for x in candidate_item_ints if x is not None]

        rec_item_int = self._resolve_item_internal_from_text(rec_item_text, candidate_item_ints)
        if rec_item_int is None and candidate_item_ints:
            rec_item_int = int(candidate_item_ints[0])
        if rec_item_int is None:
            return None

        final_order_ints = [int(rec_item_int)] + [int(i) for i in candidate_item_ints if int(i) != int(rec_item_int)]
        if not final_order_ints:
            return None

        epoch_outcomes = []
        for r in stage_records:
            rec_ok = r.get("rec_correct")
            user_accept = r.get("user_accept")
            if rec_ok is None or user_accept is None:
                continue
            full_correct = r.get("full_correct")
            try:
                epoch_val = int(r.get("epoch"))
            except Exception:
                epoch_val = None
            rec_ok = bool(rec_ok)
            user_accept = bool(user_accept)
            both_ok = bool(full_correct) if full_correct is not None else (rec_ok and user_accept)
            epoch_outcomes.append({
                "epoch": epoch_val,
                "rec_correct": rec_ok,
                "user_accept": user_accept,
                "full_correct": bool(both_ok),
                "is_forced": bool(r.get("is_forced", False)),
            })

        run_outcome = {
            "rec_correct": bool(last.get("rec_correct", False)),
            "user_accept": bool(last.get("user_accept", False)),
            "full_correct": bool(last.get("full_correct", False)),
            "is_forced": bool(last.get("is_forced", False)),
            "test_stage_epoch_outcomes": epoch_outcomes,
            "test_stage_epoch_count": int(len(epoch_outcomes)),
            "recovered_from_memory": True,
        }

        rec_list_entry = [
            (self._to_raw_id(iid, is_user=False), 100.0 - r)
            for r, iid in enumerate(final_order_ints[:self.max_N])
        ]
        return (str(u_raw), rec_list_entry, final_order_ints[:self.max_N], run_outcome)

    def _has_stage_full_correct(self, save_dir, u_raw, stage="val"):
        mem_path = self._get_shared_user_memory_path(save_dir, u_raw)
        if not mem_path or not os.path.exists(mem_path):
            return False
        records = self._read_jsonl_records(mem_path)
        for r in records:
            if str(r.get("record_type", "")) != "target_feedback":
                continue
            if str(r.get("stage", "")) != str(stage):
                continue
            if bool(r.get("full_correct", False)) and (not bool(r.get("is_forced", False))):
                return True
        return False

    def _mark_user_completed(self, save_dir, stage, u_raw):
        path = self._get_progress_file(save_dir, stage)
        if not path:
            return
        rec = {
            "stage": str(stage),
            "user_id": str(u_raw),
            "ts": int(time.time()),
        }
        try:
            with self._progress_lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[RecoWorld] Warning: failed to write progress file {path}: {e}")

    @staticmethod
    def _load_jsonl(path):
        out = []
        if not path or not os.path.exists(path):
            return out
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
        return out

    @staticmethod
    def _dedup_records(records, key_fields):
        seen = set()
        out = []
        for r in records:
            k = tuple(r.get(x) for x in key_fields)
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
        return out

    def _print_memory_summary(self, save_dir):
        if not save_dir:
            return
        shared_dir = os.path.join(save_dir, "agent_memory", "shared")
        peer_dir = os.path.join(save_dir, "agent_memory", "user_peer")
        legacy_rec_dir = os.path.join(save_dir, "agent_memory", "rec")
        legacy_user_dir = os.path.join(save_dir, "agent_memory", "user")
        shared_files, shared_rows = self._count_jsonl_lines(shared_dir)
        peer_files, peer_rows = self._count_jsonl_lines(peer_dir)
        legacy_rec_files, legacy_rec_rows = self._count_jsonl_lines(legacy_rec_dir)
        legacy_user_files, legacy_user_rows = self._count_jsonl_lines(legacy_user_dir)
        print(
            "[RecoWorld][Memory] shared(files/rows)={}/{} | user_peer(files/rows)={}/{} | legacy_rec(files/rows)={}/{} | legacy_user(files/rows)={}/{}".format(
                shared_files, shared_rows, peer_files, peer_rows, legacy_rec_files, legacy_rec_rows, legacy_user_files, legacy_user_rows
            )
        )

    def _append_agent_memory_record(self, path, record, agent_name):
        if not path or record is None:
            return
        lock = self._get_memory_file_lock(path)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if lock is not None:
                lock.acquire()
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"[RecoWorld] Warning: append {agent_name} memory failed ({path}): {e}")
        finally:
            if lock is not None and lock.locked():
                lock.release()

    def _load_rec_agent_memory(self, rec_agent, shared_mem_path, legacy_rec_mem_path=None, legacy_user_mem_path=None):
        shared_records = self._read_jsonl_records(shared_mem_path)
        legacy_rec = self._read_jsonl_records(legacy_rec_mem_path)
        legacy_user = self._read_jsonl_records(legacy_user_mem_path)
        rec_records = [r for r in (shared_records + legacy_rec + legacy_user) if str(r.get("record_type", "target_feedback")) == "target_feedback"]
        rec_records = self._dedup_records(rec_records, key_fields=["stage", "epoch", "rec_item", "target_user", "record_type"])
        if not rec_records:
            if shared_mem_path and not os.path.exists(shared_mem_path):
                print(f"Warning: RecAgent shared memory not found in {shared_mem_path}")
            rec_agent.info_list = []
            rec_agent.memory = []
            return
        if shared_mem_path and os.path.exists(shared_mem_path):
            print(f"Loading RecAgent memory from {shared_mem_path}")
        self._set_agent_memory_from_records(rec_agent, rec_records)

    def _load_user_agent_memory(
        self,
        user_agent,
        shared_mem_path,
        peer_mem_path=None,
        legacy_user_mem_path=None,
        legacy_rec_mem_path=None,
        agent_name="UserModelAgent"
    ):
        raw_user_records = self._read_jsonl_records(shared_mem_path)
        raw_user_records = raw_user_records + self._read_jsonl_records(legacy_user_mem_path) + self._read_jsonl_records(legacy_rec_mem_path)
        user_records = [
            r for r in raw_user_records
            if str(r.get("record_type", "target_feedback")) != "peer_like"
        ]
        legacy_peer_records = [
            r for r in raw_user_records
            if str(r.get("record_type", "target_feedback")) == "peer_like"
        ]
        peer_records = self._read_jsonl_records(peer_mem_path) if peer_mem_path else []
        all_records = user_records + peer_records + legacy_peer_records
        all_records = self._dedup_records(all_records, key_fields=["stage", "epoch", "rec_item", "target_user", "source_target_user", "record_type"])
        if not all_records:
            if shared_mem_path and not os.path.exists(shared_mem_path):
                print(f"Warning: {agent_name} shared memory not found in {shared_mem_path}")
            if peer_mem_path and os.path.exists(peer_mem_path):
                print(f"Loading {agent_name} peer memory from {peer_mem_path}")
            user_agent.info_list = []
            user_agent.memory = []
            return
        if shared_mem_path and os.path.exists(shared_mem_path):
            print(f"Loading {agent_name} memory from {shared_mem_path}")
        if peer_mem_path and os.path.exists(peer_mem_path):
            print(f"Loading {agent_name} peer memory from {peer_mem_path}")
        if legacy_peer_records:
            print(f"[RecoWorld] Detected {len(legacy_peer_records)} legacy peer records in old memory files")
        self._set_agent_memory_from_records(user_agent, all_records)

    def _try_load_agent_memory(self, agent, mem_path, agent_name):
        if not mem_path:
            return
        if os.path.exists(mem_path):
            print(f"Loading {agent_name} memory from {mem_path}")
            try:
                agent.load_memory(mem_path)
            except Exception as e:
                print(f"[RecoWorld] Warning: load {agent_name} memory failed: {e}")
        else:
            print(f"Warning: {agent_name} memory not found in {mem_path}")

    def _try_save_agent_memory(self, agent, mem_path, agent_name):
        if not mem_path:
            return
        try:
            agent.save_memory(mem_path)
        except Exception as e:
            print(f"[RecoWorld] Warning: save {agent_name} memory failed: {e}")

    def _resolve_item_internal_from_text(self, item_text, candidate_item_ints=None):
        if item_text is None:
            return None

        clean_text = str(item_text).strip().lower()
        candidate_item_ints = candidate_item_ints or []

        for iid in candidate_item_ints:
            name = str(self.id2name_cache.get(iid, self._get_item_display_name(iid))).strip().lower()
            if clean_text in name or name in clean_text:
                return int(iid)

        raw_hit = self._to_internal_id(str(item_text), is_user=False)
        if raw_hit is not None:
            return int(raw_hit)

        return None

    def _build_item_user_index(self):
        if self._item_user_index is not None and self._user_hist_index is not None:
            return

        with self._item_user_index_lock:
            if self._item_user_index is not None and self._user_hist_index is not None:
                return

            item_user_index = defaultdict(set)
            user_hist_index = {}

            for u_int, u_raw in self.data.id2user.items():
                u_raw = str(u_raw)
                seq_int = self.data.get_user_history_by_internal_id(u_int) or []
                seq_set = set(int(i) for i in seq_int)
                user_hist_index[u_raw] = seq_set
                for iid in seq_set:
                    item_user_index[iid].add(u_raw)

            for split_name in ["training_data", "val_data", "test_data"]:
                source = getattr(self.data, split_name, [])
                for row in source:
                    if not row or len(row) < 2:
                        continue
                    u_int, i_int = row[0], row[1]
                    u_raw = self._to_raw_id(u_int, is_user=True)
                    if u_raw is None:
                        continue
                    u_raw = str(u_raw)
                    i_int = int(i_int)
                    item_user_index[i_int].add(u_raw)
                    if u_raw not in user_hist_index:
                        user_hist_index[u_raw] = set()
                    user_hist_index[u_raw].add(i_int)

            self._item_user_index = item_user_index
            self._user_hist_index = user_hist_index

    def _find_peer_user_for_item(self, item_int, exclude_u_raw=None):
        if item_int is None:
            return None

        self._build_item_user_index()
        peers = list(self._item_user_index.get(int(item_int), []))
        exclude_u_raw = str(exclude_u_raw) if exclude_u_raw is not None else None

        if exclude_u_raw is not None:
            peers = [u for u in peers if u != exclude_u_raw]
        if not peers:
            return None

        target_hist = self._user_hist_index.get(exclude_u_raw, set()) if exclude_u_raw is not None else set()

        def _rank_key(peer_u_raw):
            peer_hist = self._user_hist_index.get(peer_u_raw, set())
            overlap = len(target_hist.intersection(peer_hist))
            return (-overlap, str(peer_u_raw))

        peers.sort(key=_rank_key)
        return peers[0]

    def _build_peer_reason(self, agent_args, target_u_raw, rec_item, rec_item_int, save_dir, epoch, stage=None):
        if rec_item_int is None:
            return None, None

        peer_u_raw = self._find_peer_user_for_item(rec_item_int, exclude_u_raw=target_u_raw)
        if peer_u_raw is None:
            return None, None

        peer_u_int = self._to_internal_id(peer_u_raw, is_user=True)
        if peer_u_int is None:
            return None, None

        try:
            peer_user_agent = UserModelAgent(agent_args, mode='prior_rec', dataset=self.data)
            peer_user_agent.id2name = self.id2name_cache
        except Exception as e:
            print(f"[Peer Agent Init Error] {e}")
            return None, None

        peer_user_shared_mem_path = self._get_shared_user_memory_path(save_dir, peer_u_raw)
        legacy_peer_rec_mem_path, legacy_peer_user_mem_path = self._get_legacy_agent_memory_paths(save_dir, peer_u_raw)
        peer_user_extra_mem_path = self._get_peer_user_memory_path(save_dir, peer_u_raw)
        self._load_user_agent_memory(
            peer_user_agent,
            peer_user_shared_mem_path,
            peer_user_extra_mem_path,
            legacy_user_mem_path=legacy_peer_user_mem_path,
            legacy_rec_mem_path=legacy_peer_rec_mem_path,
            agent_name="PeerUserModelAgent"
        )

        peer_seq_int = self.data.get_user_history_by_internal_id(peer_u_int) or []
        peer_seq_int = peer_seq_int[-self.state_size:]
        peer_seq_str = ", ".join([self.id2name_cache.get(i, "Unknown") for i in peer_seq_int[-10:]])

        rec_item_name = self.id2name_cache.get(rec_item_int, str(rec_item))
        peer_sample = {
            "user_id": peer_u_int,
            "seq": peer_seq_int,
            "len_seq": len(peer_seq_int),
            "seq_str": peer_seq_str,
            "prior_answer": rec_item_name,
        }

        peer_reason = peer_user_agent.explain_item_preference(peer_sample, rec_item_name)
        if not peer_reason:
            return None, peer_u_raw
        peer_reason = self._align_peer_reason_with_item(peer_reason, rec_item_name)

        peer_mem = {
            "epoch": epoch,
            "rec_item": rec_item_name,
            "peer_like_reason": peer_reason,
            "record_type": "peer_like",
            "source_target_user": str(target_u_raw),
            "peer_user": str(peer_u_raw),
            "source_stage": str(stage) if stage is not None else None,
            "stage": str(stage) if stage is not None else None,
            "is_forced": False,
        }
        peer_user_agent.update_memory(peer_mem)
        self._append_agent_memory_record(peer_user_extra_mem_path, peer_mem, "PeerUserModelAgent")

        return peer_reason, peer_u_raw

    @staticmethod
    def _align_peer_reason_with_item(peer_reason, rec_item_name):
        if not peer_reason:
            return peer_reason
        reason = str(peer_reason).strip()
        item = str(rec_item_name).strip()
        if not item:
            return reason

        r_low = reason.lower()
        i_low = item.lower()
        # exact phrase match
        if i_low in r_low:
            return reason
        # bag-of-words loose match
        item_words = [w for w in i_low.replace(",", " ").replace(":", " ").replace("-", " ").split() if len(w) > 2]
        hit = sum(1 for w in item_words if w in r_low)
        if item_words and hit >= max(1, len(item_words) // 2):
            return reason


        if reason.lower().startswith("i may like"):
            return f'I may like "{item}" because {reason}'
        return f'This reason is for "{item}": {reason}'

    def _run_agent_loop(
        self,
        agent_args,
        data_sample,
        save_dir=None,
        u_raw=None,
        stage="test",
        gt_item_int=None,
        collect_rl=False
    ):
        if not agent_args:
            if data_sample.get('prior_answer'):
                return data_sample['prior_answer']
            cans = data_sample.get('cans_str', '')
            return cans.split(',')[0].strip() if cans else None

        try:
            rec_agent = RecAgent(agent_args, mode='prior_rec', dataset=self.data)
            user_agent = UserModelAgent(agent_args, mode='prior_rec', dataset=self.data)
            user_agent.id2name = self.id2name_cache
        except Exception as e:
            print(f"[Agent Init Error] {e}")
            return None

        shared_mem_path = self._get_shared_user_memory_path(save_dir, u_raw)
        legacy_rec_mem_path, legacy_user_mem_path = self._get_legacy_agent_memory_paths(save_dir, u_raw)
        user_peer_mem_path = self._get_peer_user_memory_path(save_dir, u_raw)
        self._load_rec_agent_memory(
            rec_agent,
            shared_mem_path,
            legacy_rec_mem_path=legacy_rec_mem_path,
            legacy_user_mem_path=legacy_user_mem_path
        )
        self._load_user_agent_memory(
            user_agent,
            shared_mem_path,
            user_peer_mem_path,
            legacy_user_mem_path=legacy_user_mem_path,
            legacy_rec_mem_path=legacy_rec_mem_path,
            agent_name="UserModelAgent"
        )

        stage_str = str(stage)
        is_val_stage = (stage_str == "val")
        pending_session_rl_rounds = []

        existing_stage_epochs = []
        stage_full_correct = False
        for r in rec_agent.info_list:
            if str(r.get("record_type", "")) != "target_feedback":
                continue
            r_stage = r.get("stage")
            if r_stage is None:
                continue
            if str(r_stage) != stage_str:
                continue
            try:
                existing_stage_epochs.append(int(r.get("epoch")))
            except Exception:
                continue
            if bool(r.get("full_correct", False)) and (not bool(r.get("is_forced", False))):
                stage_full_correct = True
        start_epoch = (max(existing_stage_epochs) + 1) if existing_stage_epochs else 1

        def _collect_stage_epoch_outcomes():
            outcomes = []
            for r in rec_agent.info_list:
                if str(r.get("record_type", "")) != "target_feedback":
                    continue
                if str(r.get("stage", "")) != stage_str:
                    continue
                rec_ok = r.get("rec_correct")
                user_accept = r.get("user_accept")
                if rec_ok is None or user_accept is None:
                    continue
                full_correct = r.get("full_correct")
                try:
                    epoch_val = int(r.get("epoch"))
                except Exception:
                    epoch_val = None
                rec_ok = bool(rec_ok)
                user_accept = bool(user_accept)
                both_ok = bool(full_correct) if full_correct is not None else (rec_ok and user_accept)
                outcomes.append({
                    "epoch": epoch_val,
                    "rec_correct": rec_ok,
                    "user_accept": user_accept,
                    "full_correct": bool(both_ok),
                    "is_forced": bool(r.get("is_forced", False)),
                })
            outcomes.sort(key=lambda x: x.get("epoch") if x.get("epoch") is not None else (10 ** 9))
            return outcomes

        def _build_run_outcome(base_outcome=None):
            out = {}
            if isinstance(base_outcome, dict):
                out.update(base_outcome)
            if stage_str == "test":
                epoch_outcomes = _collect_stage_epoch_outcomes()
                out["test_stage_epoch_outcomes"] = epoch_outcomes
                out["test_stage_epoch_count"] = int(len(epoch_outcomes))
            return out

        def _finalize_session_rl_records():
            if not collect_rl or not pending_session_rl_rounds:
                return
            yes_count = int(sum(1 for r in pending_session_rl_rounds if bool(r.get("user_accept"))))
            session_reward = float(yes_count)
            for r in pending_session_rl_rounds:
                interaction_payload = {
                    "stage": r.get("stage"),
                    "user_id": r.get("user_id"),
                    "epoch": r.get("epoch"),
                    "gt_item_int": r.get("gt_item_int"),
                    "pred_item_int": r.get("pred_item_int"),
                    "rec_correct": r.get("rec_correct"),
                    "user_accept": r.get("user_accept"),
                    "peer_user_id": r.get("peer_user_id"),
                    "peer_similarity": r.get("peer_similarity"),
                    "rec_reason": r.get("rec_reason"),
                    "user_reason": r.get("user_reason"),
                    "peer_reason": r.get("peer_reason"),
                    "full_correct": r.get("full_correct"),
                    "session_yes_count": yes_count,
                }
                keep, filter_case, llm_filter_response = self._filter_interaction_for_rec_rl_with_llm(
                    interaction_payload=interaction_payload,
                    agent_args=agent_args,
                )

                rec_record = None
                if keep:
                    rec_record = {
                        "stage": r.get("stage"),
                        "user_id": r.get("user_id"),
                        "epoch": int(r.get("epoch")),
                        "system_prompt": str(r.get("rec_system_prompt", "")),
                        "user_prompt": str(r.get("rec_user_prompt", "")),
                        "output": str(r.get("rec_output", "")),
                        "parsed_reason": r.get("rec_reason"),
                        "parsed_item": r.get("rec_item"),
                        "reward": float(session_reward),
                        "gt_item_int": r.get("gt_item_int"),
                        "pred_item_int": r.get("pred_item_int"),
                        "peer_user_id": r.get("peer_user_id"),
                        "peer_similarity": float(r.get("peer_similarity", 0.0)),
                        "reward_case": "session_yes_count",
                        "reward_source": "session_yes_count",
                        "filter_case": filter_case,
                        "filter_keep": bool(keep),
                        "session_yes_count": yes_count,
                        "rec_correct": bool(r.get("rec_correct")),
                        "user_accept": bool(r.get("user_accept")),
                    }

                interaction_record = {
                    "stage": r.get("stage"),
                    "user_id": r.get("user_id"),
                    "epoch": int(r.get("epoch")),
                    "gt_item_int": r.get("gt_item_int"),
                    "pred_item_int": r.get("pred_item_int"),
                    "rec_correct": bool(r.get("rec_correct")),
                    "user_accept": bool(r.get("user_accept")),
                    "peer_user_id": r.get("peer_user_id"),
                    "peer_similarity": float(r.get("peer_similarity", 0.0)),
                    "reward_case": "session_yes_count",
                    "rec_reward": float(session_reward),
                    "user_reward": None,
                    "reward_source": "session_yes_count",
                    "session_yes_count": yes_count,
                    "filter_keep": bool(keep),
                    "filter_case": filter_case,
                    "llm_filter_response": str(llm_filter_response) if llm_filter_response is not None else None,
                    "rec_reason": r.get("rec_reason"),
                    "user_reason": r.get("user_reason"),
                    "peer_reason": r.get("peer_reason"),
                    "full_correct": bool(r.get("full_correct")),
                }
                self._append_rl_records(rec_record, None, interaction_record)

        if start_epoch > int(agent_args.max_epoch):
            # This stage already reached max_epoch for this user.
            if is_val_stage and gt_item_int is not None and not stage_full_correct:
                start_epoch = int(agent_args.max_epoch)
            else:
                for r in reversed(rec_agent.info_list):
                    if str(r.get("record_type", "")) != "target_feedback":
                        continue
                    if str(r.get("stage", "")) != stage_str:
                        continue
                    rec_item_hist = r.get("rec_item")
                    if rec_item_hist:
                        outcome = _build_run_outcome({
                            "rec_correct": r.get("rec_correct"),
                            "user_accept": r.get("user_accept"),
                            "full_correct": r.get("full_correct"),
                            "is_forced": r.get("is_forced", False),
                        })
                        _finalize_session_rl_records()
                        return rec_item_hist, outcome
                _finalize_session_rl_records()
                return None, None

        def _record_round(
            epoch,
            rec_reason,
            rec_item,
            rec_resp_text,
            rec_item_int,
            user_reason,
            is_accepted,
            user_resp_text,
            peer_reason,
            peer_u_raw,
            force_full_correct_round=False
        ):
            rec_correct = (
                gt_item_int is not None
                and rec_item_int is not None
                and int(gt_item_int) == int(rec_item_int)
            )
            full_correct = bool(rec_correct and bool(is_accepted))

            mem = {
                "epoch": int(epoch),
                "stage": stage_str,
                "rec_reason": rec_reason,
                "rec_item": rec_item,
                "user_reason": user_reason,
                "peer_reason": peer_reason,
                "record_type": "target_feedback",
                "target_user": str(u_raw) if u_raw is not None else None,
                "rec_correct": bool(rec_correct),
                "user_accept": bool(is_accepted),
                "full_correct": bool(full_correct),
                "is_forced": bool(force_full_correct_round),
            }

            # Do not use forced validation round for RL training data.
            if collect_rl and (not force_full_correct_round) and u_raw is not None and is_accepted is not None:
                sim = self._compute_signed_user_similarity(u_raw, peer_u_raw) if peer_u_raw is not None else 0.0
                pending_session_rl_rounds.append({
                    "stage": stage,
                    "user_id": str(u_raw),
                    "epoch": int(epoch),
                    "rec_system_prompt": str(getattr(rec_agent, "last_system_prompt", "")),
                    "rec_user_prompt": str(getattr(rec_agent, "last_user_prompt", "")),
                    "rec_output": str(rec_resp_text or getattr(rec_agent, "last_response", "")),
                    "gt_item_int": int(gt_item_int) if gt_item_int is not None else None,
                    "pred_item_int": int(rec_item_int) if rec_item_int is not None else None,
                    "rec_correct": bool(rec_correct),
                    "user_accept": bool(is_accepted),
                    "peer_user_id": str(peer_u_raw) if peer_u_raw is not None else None,
                    "peer_similarity": float(sim),
                    "rec_item": rec_item,
                    "rec_reason": rec_reason,
                    "user_reason": user_reason,
                    "peer_reason": peer_reason,
                    "full_correct": bool(full_correct),
                })

            rec_agent.update_memory(mem)
            user_agent.update_memory(mem)
            self._append_agent_memory_record(shared_mem_path, mem, "SharedAgentMemory")
            return full_correct, bool(rec_correct), bool(is_accepted)

        # This stage already reached max_epoch for this user.
        if start_epoch > int(agent_args.max_epoch):
            for r in reversed(rec_agent.info_list):
                if str(r.get("record_type", "")) != "target_feedback":
                    continue
                if str(r.get("stage", "")) != stage_str:
                    continue
                rec_item_hist = r.get("rec_item")
                if rec_item_hist:
                    outcome = _build_run_outcome({
                        "rec_correct": r.get("rec_correct"),
                        "user_accept": r.get("user_accept"),
                        "full_correct": r.get("full_correct"),
                        "is_forced": r.get("is_forced", False),
                    })
                    _finalize_session_rl_records()
                    return rec_item_hist, outcome
            _finalize_session_rl_records()
            return None, None

        base_cands_int = [int(x) for x in (data_sample.get("cans") or [])]
        blocked_cands_int = set()
        rec_item_final = None
        run_outcome = None
        for epoch in range(start_epoch, agent_args.max_epoch + 1):
            force_full_correct = bool(is_val_stage and gt_item_int is not None and epoch == int(agent_args.max_epoch))
            rec_sample = data_sample
            if base_cands_int and blocked_cands_int and len(base_cands_int) > len(blocked_cands_int):
                active_cands = [iid for iid in base_cands_int if iid not in blocked_cands_int]
                if active_cands:
                    rec_sample = data_sample.copy()
                    rec_sample["cans"] = active_cands
                    rec_sample["len_cans"] = len(active_cands)
                    rec_sample["cans_str"] = ", ".join(
                        [self.id2name_cache.get(iid, self._get_item_display_name(iid)) for iid in active_cands]
                    )
            if force_full_correct:
                rec_item_int = int(gt_item_int)
                rec_item = self.id2name_cache.get(rec_item_int, self._get_item_display_name(rec_item_int))
                force_sample = rec_sample.copy()
                force_sample["cans"] = [rec_item_int]
                force_sample["len_cans"] = 1
                force_sample["cans_str"] = rec_item
                force_sample["prior_answer"] = rec_item
                rec_reason, _, rec_resp_text = self._retry_agent_action(rec_agent, force_sample, mode='rec')
                if not rec_reason:
                    rec_reason = f"This is the validation target item and best match for this round: {rec_item}."
            else:
                rec_reason, rec_item, rec_resp_text = self._retry_agent_action(rec_agent, rec_sample, mode='rec')
                if not rec_item:
                    break

                rec_item_int = self._resolve_item_internal_from_text(rec_item, data_sample.get("cans", []))
                if rec_item_int is None and data_sample.get("cans"):
                    # Fallback to guarantee peer-reason path can still run.
                    rec_item_int = int(data_sample["cans"][0])
                if rec_item_int in blocked_cands_int and base_cands_int:
                    alt_item_int = next((iid for iid in base_cands_int if iid not in blocked_cands_int), None)
                    if alt_item_int is not None:
                        rec_item_int = int(alt_item_int)
                        rec_item = self.id2name_cache.get(rec_item_int, self._get_item_display_name(rec_item_int))
                        if rec_reason:
                            rec_reason = str(rec_reason) + " The previously rejected item is avoided in this round."
                        else:
                            rec_reason = "The previously rejected item is avoided in this round."
            peer_reason, peer_u_raw = self._build_peer_reason(
                agent_args=agent_args,
                target_u_raw=u_raw,
                rec_item=rec_item,
                rec_item_int=rec_item_int,
                save_dir=save_dir,
                epoch=epoch,
                stage=stage,
            )
            if peer_reason:
                data_sample["peer_reason"] = peer_reason
            elif "peer_reason" in data_sample:
                del data_sample["peer_reason"]

            if force_full_correct:
                force_user_sample = data_sample.copy()
                force_user_sample["cans"] = [rec_item_int]
                force_user_sample["len_cans"] = 1
                force_user_sample["cans_str"] = rec_item
                user_reason, _, user_resp_text = self._retry_agent_action(
                    user_agent, force_user_sample, mode='user',
                    context=(rec_reason, rec_item)
                )
                is_accepted = True
                if not user_reason:
                    user_reason = f"Yes. {rec_item} is the validation target item for this round and should be accepted."
                if user_resp_text is None:
                    user_resp_text = f"Reason: {user_reason}\nDecision: yes"
                elif "Decision:" not in str(user_resp_text):
                    user_resp_text = str(user_resp_text) + "\nDecision: yes"
            else:
                user_reason, is_accepted, user_resp_text = self._retry_agent_action(
                    user_agent, data_sample, mode='user',
                    context=(rec_reason, rec_item)
                )

            full_correct, rec_correct, user_accept = _record_round(
                epoch=epoch,
                rec_reason=rec_reason,
                rec_item=rec_item,
                rec_resp_text=rec_resp_text,
                rec_item_int=rec_item_int,
                user_reason=user_reason,
                is_accepted=is_accepted,
                user_resp_text=user_resp_text,
                peer_reason=peer_reason,
                peer_u_raw=peer_u_raw,
                force_full_correct_round=bool(force_full_correct)
            )
            run_outcome = _build_run_outcome({
                "rec_correct": bool(rec_correct),
                "user_accept": bool(user_accept),
                "full_correct": bool(full_correct),
                "is_forced": bool(force_full_correct),
            })

            rec_item_final = rec_item
            if is_val_stage:
                if full_correct:
                    break
            elif is_accepted:
                break
            if rec_item_int is not None:
                blocked_cands_int.add(int(rec_item_int))

        _finalize_session_rl_records()
        return rec_item_final, run_outcome

    def _compute_signed_user_similarity(self, u_raw_a, u_raw_b):
        if u_raw_a is None or u_raw_b is None:
            return 0.0
        u_raw_a = str(u_raw_a)
        u_raw_b = str(u_raw_b)
        if u_raw_a == u_raw_b:
            return 1.0

        self._build_item_user_index()
        hist_a = self._user_hist_index.get(u_raw_a, set())
        hist_b = self._user_hist_index.get(u_raw_b, set())
        if not hist_a or not hist_b:
            return 0.0

        n_items = max(1, int(self.item_num))
        a = float(len(hist_a))
        b = float(len(hist_b))
        inter = float(len(hist_a.intersection(hist_b)))
        mean_a = a / n_items
        mean_b = b / n_items

        dot = inter - mean_a * b - mean_b * a + n_items * mean_a * mean_b
        norm_a_sq = a * (1.0 - 2.0 * mean_a) + n_items * (mean_a ** 2)
        norm_b_sq = b * (1.0 - 2.0 * mean_b) + n_items * (mean_b ** 2)
        if norm_a_sq <= 1e-12 or norm_b_sq <= 1e-12:
            return 0.0

        sim = dot / math.sqrt(norm_a_sq * norm_b_sq)
        return float(max(-1.0, min(1.0, sim)))

    @staticmethod
    def _extract_filter_keep_from_llm_text(text):
        def _to_bool(v):
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return bool(int(v))
            if isinstance(v, str):
                x = v.strip().lower()
                if x in ("true", "yes", "y", "1", "keep", "retain"):
                    return True
                if x in ("false", "no", "n", "0", "drop", "discard", "remove"):
                    return False
            return None

        if text is None:
            return None
        s = str(text).strip()
        if not s:
            return None

        # Prefer JSON parsing first.
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if "keep" in obj:
                    return _to_bool(obj["keep"])
                if "retain" in obj:
                    return _to_bool(obj["retain"])
        except Exception:
            pass

        # If response wraps JSON in markdown/code block, try extracting object.
        m_json = re.search(r"\{[\s\S]*\}", s)
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
                if isinstance(obj, dict):
                    if "keep" in obj:
                        return _to_bool(obj["keep"])
                    if "retain" in obj:
                        return _to_bool(obj["retain"])
            except Exception:
                pass

        s_low = s.lower()
        if any(k in s_low for k in ["keep", "retain", "yes", "true", "1"]):
            return True
        if any(k in s_low for k in ["drop", "discard", "remove", "no", "false", "0"]):
            return False
        return None

    def _filter_interaction_for_rec_rl_with_llm(self, interaction_payload, agent_args):
        if llm_request is None:
            return True, "fallback_keep_no_llm_request", None

        system_prompt = (
            "You are a strict RL data filter for RecAgent training. "
            "Given one interaction record, decide whether to keep it for RecAgent RL. "
            "Output only JSON: {\"keep\": true/false}. "
            "Do not output any other text."
        )
        user_prompt = (
            "Filter the following interaction.\n"
            "Keep only interactions that are useful and reliable for training RecAgent.\n"
            f"Interaction:\n{json.dumps(interaction_payload, ensure_ascii=False)}\n"
            "Return only JSON with key `keep`."
        )

        try:
            resp = llm_request(system_prompt, user_prompt, agent_args, adapter_name=None)
        except Exception as e:
            print(f"[RecoWorld][RL] LLM interaction filter failed: {e}")
            return True, "fallback_keep_error", None

        keep = self._extract_filter_keep_from_llm_text(resp)
        if keep is None:
            return True, "fallback_keep_parse_failed", resp
        return bool(keep), "llm_filtered", resp

    def _reset_rl_buffers(self):
        with self._rl_buffer_lock:
            self._interaction_records = []
            self._rec_rl_records = []
            self._user_rl_records = []

    def _append_rl_records(self, rec_record, user_record, interaction_record):
        with self._rl_buffer_lock:
            if rec_record is not None:
                self._rec_rl_records.append(rec_record)
            if user_record is not None:
                self._user_rl_records.append(user_record)
            if interaction_record is not None:
                self._interaction_records.append(interaction_record)

    @staticmethod
    def _write_jsonl(path, records):
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _print_rl_mode_hint(self, stage="train"):
        enabled = bool(getattr(self.args, "enable_rl_lora", False))
        if enabled:
            print(f"[RecoWorld][RL] stage={stage}: enable_rl_lora=True, REINFORCE++ LoRA training is ENABLED.")
        else:
            print(f"[RecoWorld][RL] stage={stage}: enable_rl_lora=False, REINFORCE++ LoRA training is DISABLED.")
            print("[RecoWorld][RL] Hint: add `--enable_rl_lora True` to train adapters; interaction data will still be saved.")

    def _release_local_bot_for_rl(self):
        global BOT
        with BOT_INIT_LOCK:
            if BOT is None:
                return False
            # Wait for in-flight local generation to finish before releasing.
            with BOT_LOCK:
                print("[RecoWorld][RL] Releasing local BOT before RL training to free CUDA memory.")
                try:
                    if hasattr(BOT, "model"):
                        try:
                            BOT.model.to("cpu")
                        except Exception:
                            pass
                        try:
                            del BOT.model
                        except Exception:
                            pass
                    if hasattr(BOT, "tokenizer"):
                        try:
                            del BOT.tokenizer
                        except Exception:
                            pass
                except Exception as e:
                    print(f"[RecoWorld][RL] Warning: failed to fully release BOT: {e}")
                BOT = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return True

    def _restore_local_bot_after_rl(self):
        global BOT
        if "Qwen3-8B" not in str(getattr(self.args, "model", "")):
            return
        with BOT_INIT_LOCK:
            if BOT is not None:
                return
            print("[RecoWorld][RL] Restoring local BOT after RL training.")
            BOT = QwenLocal(model_path=self.args.local_model_path)
            BOT.set_generation_config(max_new_tokens=512, do_sample=False)

    @staticmethod
    def _write_rl_train_report(save_dir, stage, report):
        if not save_dir:
            return
        out_dir = os.path.join(save_dir, "rl_adapters")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"train_report_{stage}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[RecoWorld][RL] Train report saved to {out_path}")

    @staticmethod
    def _write_test_metrics(save_dir, metrics):
        if not save_dir:
            return
        out_dir = os.path.join(save_dir, "eval_metrics")
        os.makedirs(out_dir, exist_ok=True)

        latest_path = os.path.join(out_dir, "test_metrics_latest.json")
        with open(latest_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        history_path = os.path.join(out_dir, "test_metrics_history.jsonl")
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

        print(f"[RecoWorld][TEST-METRICS] Saved latest -> {latest_path}")
        print(f"[RecoWorld][TEST-METRICS] Appended history -> {history_path}")

    def _get_topk_list(self):
        top_raw = str(getattr(self.args, "topK", "1"))
        ks = []
        for x in top_raw.split(","):
            x = x.strip()
            if not x:
                continue
            try:
                k = int(x)
                if k > 0:
                    ks.append(k)
            except Exception:
                continue
        if not ks:
            ks = [1]
        return sorted(set(ks))

    def _compute_overall_topk_metrics(self):
        topk = self._get_topk_list()
        gt_map = {}
        test_data = getattr(self.data, "test_data", [])
        for x in test_data:
            u_int, i_int = int(x[0]), int(x[1])
            gt_map.setdefault(u_int, set()).add(i_int)

        users = [u for u in self.agent_results.keys() if u in gt_map]
        if not users:
            return {
                "topk": topk,
                "num_eval_users": 0,
                "precision": [0.0 for _ in topk],
                "hr": [0.0 for _ in topk],
                "recall": [0.0 for _ in topk],
                "ndcg": [0.0 for _ in topk],
            }

        precision = []
        hr = []
        recall = []
        ndcg = []
        for k in topk:
            hit_cnt = 0
            hr_hit_users = 0
            total_prec_den = 0
            total_recall_den = 0
            dcg_sum = 0.0
            idcg_sum = 0.0

            for u in users:
                pred = list(self.agent_results.get(u, []))[:k]
                true_items = gt_map[u]
                inter = set(pred) & true_items

                hit_cnt += len(inter)
                total_prec_den += k
                total_recall_den += len(true_items)
                if len(inter) > 0:
                    hr_hit_users += 1

                dcg_u = 0.0
                for r, iid in enumerate(pred):
                    if iid in true_items:
                        dcg_u += 1.0 / math.log2(r + 2)
                idcg_u = 0.0
                for r in range(min(k, len(true_items))):
                    idcg_u += 1.0 / math.log2(r + 2)
                dcg_sum += dcg_u
                idcg_sum += idcg_u

            precision.append(hit_cnt / max(1, total_prec_den))
            hr.append(hr_hit_users / max(1, len(users)))
            recall.append(hit_cnt / max(1, total_recall_den))
            ndcg.append(dcg_sum / max(1e-12, idcg_sum))

        return {
            "topk": topk,
            "num_eval_users": int(len(users)),
            "precision": precision,
            "hr": hr,
            "recall": recall,
            "ndcg": ndcg,
        }

    def _dump_interaction_buffers(self, save_dir=None, stage="val", merge_existing=True, consume=False):
        if not save_dir:
            return {}

        with self._rl_buffer_lock:
            interactions = [x for x in self._interaction_records if x.get("stage") == stage]
            rec_rl = [x for x in self._rec_rl_records if x.get("stage") == stage]
            user_rl = [x for x in self._user_rl_records if x.get("stage") == stage]
            if consume:
                self._interaction_records = [x for x in self._interaction_records if x.get("stage") != stage]
                self._rec_rl_records = [x for x in self._rec_rl_records if x.get("stage") != stage]
                self._user_rl_records = [x for x in self._user_rl_records if x.get("stage") != stage]

        out_dir = os.path.join(save_dir, "rl_data")
        os.makedirs(out_dir, exist_ok=True)
        interaction_path = os.path.join(out_dir, f"interactions_{stage}.jsonl")
        rec_path = os.path.join(out_dir, f"rec_rl_{stage}.jsonl")
        user_path = os.path.join(out_dir, f"user_rl_{stage}.jsonl")

        # Resume mode: merge old + new to survive interruptions.
        if merge_existing and bool(getattr(self.args, "resume_val_warmup", True)):
            old_interactions = self._load_jsonl(interaction_path)
            old_rec = self._load_jsonl(rec_path)
            old_user = self._load_jsonl(user_path)
            interactions = self._dedup_records(old_interactions + interactions, key_fields=["stage", "user_id", "epoch"])
            rec_rl = self._dedup_records(old_rec + rec_rl, key_fields=["stage", "user_id", "epoch", "parsed_item"])
            user_rl = self._dedup_records(old_user + user_rl, key_fields=["stage", "user_id", "epoch", "decision"])

        self._write_jsonl(interaction_path, interactions)
        self._write_jsonl(rec_path, rec_rl)
        self._write_jsonl(user_path, user_rl)

        summary = {
            "stage": stage,
            "num_interactions": len(interactions),
            "num_rec_records": len(rec_rl),
            "num_user_records": len(user_rl),
            "merge_existing": bool(merge_existing),
            "consume": bool(consume),
            "interaction_path": interaction_path,
            "rec_path": rec_path,
            "user_path": user_path,
        }
        with open(os.path.join(out_dir, f"summary_{stage}.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"[RecoWorld][RL] Saved interaction data -> {out_dir} | stage={stage} | interactions={len(interactions)}")
        return summary

    def _train_rl_adapters_with_interaction_data(self, save_dir=None, stage="val"):
        report = {
            "stage": stage,
            "enabled": bool(getattr(self.args, "enable_rl_lora", False)),
            "status": "skipped",
            "reason": "",
            "rec_result": None,
            "user_result": None,
            "rec_adapter_dir": None,
            "user_adapter_dir": None,
            "rec_adapter_name": str(getattr(self.args, "rl_adapter_rec_name", "rec_rl_adapter")),
            "user_adapter_name": str(getattr(self.args, "rl_adapter_user_name", "user_rl_adapter")),
        }

        if not report["enabled"]:
            report["reason"] = "enable_rl_lora=False"
            print("[RecoWorld][RL] enable_rl_lora=False, skip REINFORCE++ LoRA training.")
            self._write_rl_train_report(save_dir, stage, report)
            return report

        if not save_dir:
            report["reason"] = "save_dir is None"
            print("[RecoWorld][RL] save_dir is None, skip REINFORCE++ LoRA training.")
            self._write_rl_train_report(save_dir, stage, report)
            return report

        rec_path = os.path.join(save_dir, "rl_data", f"rec_rl_{stage}.jsonl")
        if not os.path.exists(rec_path):
            report["reason"] = f"missing RL data file: rec={rec_path}"
            print(f"[RecoWorld][RL] RL data not found for stage={stage}, skip training.")
            self._write_rl_train_report(save_dir, stage, report)
            return report

        try:
            from utils.reinforce_pp_lora import ReinforcePPConfig, ReinforcePPLoRATrainer
        except Exception as e:
            report["reason"] = f"import trainer failed: {e}"
            print(f"[RecoWorld][RL] Failed to import trainer dependencies, skip: {e}")
            self._write_rl_train_report(save_dir, stage, report)
            return report

        adapter_root = os.path.join(save_dir, "rl_adapters")
        rec_out = os.path.join(adapter_root, "rec")
        user_out = os.path.join(adapter_root, "user")
        os.makedirs(adapter_root, exist_ok=True)
        report["rec_adapter_dir"] = rec_out
        report["user_adapter_dir"] = user_out

        base_kwargs = dict(
            lr=float(getattr(self.args, "rl_lr", 1e-5)),
            beta=float(getattr(self.args, "rl_beta", 0.01)),
            clip_eps=float(getattr(self.args, "rl_clip_eps", 0.2)),
            grad_clip=float(getattr(self.args, "rl_grad_clip", 1.0)),
            seed=int(getattr(self.args, "rl_seed", 2026)),
            max_samples=int(getattr(self.args, "rl_max_samples", 0)),
            max_seq_len=int(getattr(self.args, "rl_max_seq_len", 1024)),
            lora_r=int(getattr(self.args, "rl_lora_r", 8)),
            lora_alpha=int(getattr(self.args, "rl_lora_alpha", 16)),
            lora_dropout=float(getattr(self.args, "rl_lora_dropout", 0.05)),
            train_strategy=str(getattr(self.args, "rl_train_strategy", "single")),
            group_user_batch=max(1, int(getattr(self.args, "rl_group_user_batch", 4))),
            group_relative_norm=bool(getattr(self.args, "rl_group_relative_norm", True)),
        )

        rec_cfg = ReinforcePPConfig(
            mode="rec",
            epochs=int(getattr(self.args, "rl_rec_epochs", 1)),
            rec_item_weight=float(getattr(self.args, "rl_rec_item_weight", 0.3)),
            rec_anchor_weight=float(getattr(self.args, "rl_rec_anchor_weight", 1.2)),
            rec_format_kl=float(getattr(self.args, "rl_rec_format_kl", 1.0)),
            **base_kwargs,
        )
        released_bot = self._release_local_bot_for_rl()
        try:
            print(f"[RecoWorld][RL] Training RecAgent adapter from {rec_path}")
            try:
                rec_trainer = ReinforcePPLoRATrainer(
                    model_path=self.args.local_model_path,
                    output_dir=rec_out,
                    config=rec_cfg,
                )
                rec_result = rec_trainer.train_from_jsonl(rec_path)
                del rec_trainer
            except Exception as e:
                rec_result = {"ok": False, "msg": f"rec trainer failed: {e}"}
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[RecoWorld][RL][REC] {rec_result}")
            user_result = {"ok": True, "msg": "skipped: user agent frozen (no RL update)"}
            print(f"[RecoWorld][RL][USER] {user_result}")
        finally:
            if released_bot:
                self._restore_local_bot_after_rl()

        report["rec_result"] = rec_result
        report["user_result"] = user_result

        if rec_result.get("ok"):
            self._active_rec_adapter_name = str(getattr(self.args, "rl_adapter_rec_name", "rec_rl_adapter"))
            self._active_rec_adapter_path = rec_out
            self._active_user_adapter_name = None
            self._active_user_adapter_path = None
            self._ensure_rl_adapters_loaded(save_dir=save_dir, force_reload=True)
            report["status"] = "trained"
            report["reason"] = "rec adapter trained successfully; user agent frozen"
            print("[RecoWorld][RL] RecAdapter training finished. UserAgent remains unchanged.")
        else:
            report["status"] = "failed_or_partial"
            report["reason"] = "rec adapter training failed"
            print("[RecoWorld][RL] RecAdapter training failed. Check rec_result in report.")

        self._write_rl_train_report(save_dir, stage, report)
        return report

    def _ensure_rl_adapters_loaded(self, save_dir=None, force_reload=False):
        if not getattr(self.args, "enable_rl_lora", False):
            return
        global BOT
        if BOT is None or not hasattr(BOT, "load_lora_adapter"):
            print("[RecoWorld][RL] BOT is not local or adapter APIs unavailable, skip adapter loading.")
            return
        if not save_dir:
            return

        rec_dir = self._active_rec_adapter_path or os.path.join(save_dir, "rl_adapters", "rec")
        user_dir = self._active_user_adapter_path or os.path.join(save_dir, "rl_adapters", "user")
        rec_name = self._active_rec_adapter_name or str(getattr(self.args, "rl_adapter_rec_name", "rec_rl_adapter"))
        user_name = self._active_user_adapter_name or str(getattr(self.args, "rl_adapter_user_name", "user_rl_adapter"))

        if not os.path.isdir(rec_dir):
            print(f"[RecoWorld][RL] Rec adapter dir not found, skip load. rec_dir={rec_dir}")
            return

        need_rec = force_reload or rec_name not in getattr(BOT, "loaded_adapters", set())
        ok_rec = True
        if need_rec:
            ok_rec = BOT.load_lora_adapter(rec_dir, rec_name)
        if ok_rec:
            self._active_rec_adapter_name = rec_name
            self._active_rec_adapter_path = rec_dir
            if need_rec:
                print(f"[RecoWorld][RL] Loaded RecAdapter rec={rec_name}")

        # UserAgent stays frozen by default; load user adapter only when explicitly set and present.
        if self._active_user_adapter_name and os.path.isdir(user_dir):
            need_user = force_reload or self._active_user_adapter_name not in getattr(BOT, "loaded_adapters", set())
            if need_user:
                ok_user = BOT.load_lora_adapter(user_dir, user_name)
                if ok_user:
                    self._active_user_adapter_path = user_dir
                    print(f"[RecoWorld][RL] Loaded optional UserAdapter user={user_name}")

    def _retry_agent_action(self, agent, sample, mode='rec', context=None):
        for i in range(3):
            try:
                # BOT can be recreated during on-policy RL updates.
                # Refresh local bot reference before each retry to avoid stale objects.
                if hasattr(agent, "args"):
                    with BOT_INIT_LOCK:
                        agent.args.local_bot = BOT
                        agent.args.local_bot_lock = BOT_LOCK
                if mode == 'rec':
                    resp = agent.act(sample)
                    if resp is None:
                        self._append_runtime_error_log(
                            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                            f"_retry_agent_action resp=None mode=rec user={sample.get('user_id', 'unknown')} retry={i+1}/3"
                        )
                        time.sleep(1)
                        continue
                    reason, item = split_rec_reponse(resp)
                    if not item:
                        # Robust fallback for format drift after RL fine-tuning:
                        # if model omits "Item:", fallback to the first candidate.
                        cands = sample.get("cans", []) if isinstance(sample, dict) else []
                        if cands:
                            try:
                                fallback_iid = int(cands[0])
                                item = self.id2name_cache.get(fallback_iid, self._get_item_display_name(fallback_iid))
                                if not reason:
                                    reason = "Output missing explicit item field. Fallback to the top candidate."
                                self._append_runtime_error_log(
                                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                                    f"rec_missing_item_fallback user={sample.get('user_id', 'unknown')} fallback_item={item}"
                                )
                            except Exception:
                                item = None
                    if item:
                        return reason, item, resp
                else:
                    reason_rec, item_rec = context
                    resp = agent.act(sample, reason_rec, item_rec)
                    if resp is None:
                        self._append_runtime_error_log(
                            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                            f"_retry_agent_action resp=None mode=user user={sample.get('user_id', 'unknown')} retry={i+1}/3"
                        )
                        time.sleep(1)
                        continue
                    reason, accepted = split_user_response(resp)
                    if accepted is not None:
                        return reason, accepted, resp
            except Exception as e:
                print(f"[Agent Error Retry {i+1}/3] User: {sample.get('user_id', 'unknown')} | Error: {e}")
                self._append_runtime_error_log(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"AgentError mode={mode} user={sample.get('user_id', 'unknown')} retry={i+1}/3 err={repr(e)}"
                )
                time.sleep(1)
        return (None, None, None)

    @staticmethod
    def _append_runtime_error_log(msg: str):
        path = os.environ.get("RecoWorld_RUNTIME_ERROR_LOG", "/tmp/recoworld_runtime_error.log")
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception:
            pass

    # =========================================================================

    # =========================================================================

    # def predict(self, u):
    #     u_int = self._to_internal_id(u, is_user=True) if isinstance(u, (str, int)) else u

    #     if u_int in self.agent_results:
    #         agent_items = self.agent_results[u_int]
    #         scores = np.full(self.item_num, -1e9, dtype=np.float32)
    #         for rank, iid in enumerate(agent_items):
    #             if 0 <= iid < self.item_num:
    #                 scores[iid] = 1e9 - rank
    #         return scores

    #     if self.final_item_embs is None:
    #         self.precompute_embeddings_recbole()

    #     u_str = str(u)
    #     u_emb = self.cached_user_embs.get(u_str)
    #     if u_emb is not None and self.final_item_embs is not None:
    #         return np.matmul(u_emb, self.final_item_embs.T).flatten()

    #     return np.zeros(self.item_num, dtype=np.float32)

    # =========================================================================

    # =========================================================================

    def precompute_embeddings_recbole(self):
        if self.model is None or self.tool_model is None:
            return
        if not hasattr(self.tool_model, "recbole_dataset") or self.tool_model.recbole_dataset is None:
            return

        print("Caching RecBole Item Embeddings...")

        weight = self.model.item_embedding.weight.detach().cpu().numpy()
        dim = weight.shape[1]
        self.final_item_embs = np.zeros((self.item_num, dim), dtype=np.float32)

        rb_dataset = self.tool_model.recbole_dataset
        count = 0

        for rb_iid in range(getattr(rb_dataset, "item_num", weight.shape[0])):
            try:
                raw_iid = rb_dataset.id2token(rb_dataset.iid_field, rb_iid)
            except Exception:
                continue

            arlib_iid = self._to_internal_id(raw_iid, is_user=False)
            if arlib_iid is not None and 0 <= arlib_iid < self.item_num:
                self.final_item_embs[arlib_iid] = weight[rb_iid]
                count += 1

        print(f"Mapped {count} items into ARLib item space.")

    # =========================================================================

    # =========================================================================

    def _prepare_agent_args(self, for_test=False):
        global BOT, BOT_LOCK
        ns = SimpleNamespace(**self.args.__dict__)
        ns.api_key = getattr(ns, 'api_key', "sk-...")
        ns.model = getattr(ns, 'model', "glm-4-flash")
        ns.maxlen = self.state_size
        ns.item_size = self.item_num
        ns.max_retry_num = 3
        ns.max_epoch = int(getattr(ns, 'max_epoch', getattr(ns, 'maxEpoch', 4)))
        ns.temperature = getattr(ns, 'temperature', 0.2)
        ns.sasrec_tool = self.tool_model

        ns.local_bot = BOT
        ns.local_bot_lock = BOT_LOCK
        use_rl_in_test = bool(getattr(self.args, "use_rl_lora_in_test", True))
        if for_test and not use_rl_in_test:
            ns.rec_adapter_name = None
            ns.user_adapter_name = None
        else:
            ns.rec_adapter_name = self._active_rec_adapter_name
            ns.user_adapter_name = self._active_user_adapter_name

        return ns

    def _load_agent_dataset(self, save_dir, stage='test', suffix=''):
        if not AFLDataset:
            return {}

        print(f"[RecoWorld] Loading candidates for Dataset (stage={stage}, suffix={suffix})...")
        candidates_map = self._load_candidate_json(save_dir, suffix=suffix)
        if not candidates_map:
            print("[RecoWorld] Warning: No candidates map loaded! Agent will have no options.")

        print("[RecoWorld] Initializing AFLDataset with ARLib data and Candidates...")
        ds = AFLDataset(
            data_dir=None,
            stage=stage,
            cans_num=self.max_N,
            arlib_dataset=self.data,
            candidates_map=candidates_map
        )

        agent_data_dict = {}
        for sample in ds:
            u_int = sample.get('user_id')
            if u_int is None:
                continue
            u_raw = self._to_raw_id(u_int, is_user=True)
            if u_raw is not None:
                agent_data_dict[str(u_raw)] = sample

        print(f"[RecoWorld] Loaded {len(agent_data_dict)} users from Agent Dataset.")
        return agent_data_dict

    def _load_prior_recs(self, save_dir, suffix=''):
        csv_path = os.path.join(save_dir, "prior_csv", f"SASRec{suffix}.csv") if save_dir else None
        recs = {}

        if not csv_path or not os.path.exists(csv_path):
            print("Warning: Prior CSV not found.")
            return recs

        print(f"Loading Prior Scores from {csv_path}")
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            uid = str(row['user_id']) if 'user_id' in row else str(row.get('id'))
            recs[uid] = str(row['generate'])
        return recs

    # =========================================================================

    # =========================================================================

    def load(self, save_path, root_path):
        if self.tool_model is None:
            raise ValueError("Error: tool_model (SASRec wrapper) not injected from ARLib.")
        if not hasattr(self.tool_model, "recbole_model") or self.tool_model.recbole_model is None:
            raise ValueError("Error: tool_model not loaded. Please ensure tool_model.load(...) called.")
        self._print_rl_mode_hint(stage="load")

        self.model = self.tool_model.recbole_model
        self.tool_model.arlib_dataset = self.data
        try:
            self.state_size = int(self.tool_model.recbole_config['MAX_ITEM_LIST_LENGTH'])
        except Exception:
            self.state_size = getattr(self, "state_size", 50)
        self.precompute_embeddings_recbole()

        if not save_path:
            return

        test_prior_path = os.path.join(save_path, "prior_csv", "SASRec.csv")
        val_prior_path = os.path.join(save_path, "prior_csv", "SASRec_val.csv")
        shared_mem_glob = glob.glob(os.path.join(save_path, "agent_memory", "shared", "*.jsonl"))
        rec_mem_glob = glob.glob(os.path.join(save_path, "agent_memory", "rec", "*.jsonl"))
        user_mem_glob = glob.glob(os.path.join(save_path, "agent_memory", "user", "*.jsonl"))
        rl_summary = os.path.join(save_path, "rl_data", "summary_val.json")
        rl_report = os.path.join(save_path, "rl_adapters", "train_report_val.json")

        missing = []
        if not os.path.exists(test_prior_path):
            missing.append(test_prior_path)
        if not os.path.exists(val_prior_path):
            missing.append(val_prior_path)
        if len(shared_mem_glob) == 0 and len(rec_mem_glob) == 0 and len(user_mem_glob) == 0:
            missing.append(os.path.join(save_path, "agent_memory", "shared|rec|user", "*.jsonl"))
        if getattr(self.args, "enable_rl_lora", False):
            if not os.path.exists(rl_summary):
                missing.append(rl_summary)
            if not os.path.exists(rl_report):
                missing.append(rl_report)

        if missing:
            print("[RecoWorld] load() detected missing artifacts, fallback to train() bootstrap.")
            for p in missing:
                print(f"[RecoWorld] Missing: {p}")
            self.train(save_dir=save_path, root_dir=root_path)
            return

        print("[RecoWorld] load() found complete artifacts. Skip bootstrap training.")
        if bool(getattr(self.args, "use_rl_lora_in_test", True)):
            self._ensure_rl_adapters_loaded(save_dir=save_path, force_reload=True)
        else:
            print("[RecoWorld][RL] use_rl_lora_in_test=False, skip loading RL adapters in load().")
        # original_path = path
        # if os.path.isdir(path):
        #     files = sorted(glob.glob(os.path.join(path, "*.pth")), key=os.path.getmtime)
        #     if files:
        #         path = files[-1]
        #     else:
        #         print(f"RecoWorld.load(): No .pth found in dir {original_path}")
        #         return

        # print(f"RecoWorld Loading SASRec from: {path}")

        # if self.tool_model is None:
        #     print("Error: tool_model is None. Cannot load checkpoint.")
        #     return

        # try:
        #     self.tool_model.load(path)
        #     self.model = self.tool_model.recbole_model
        #     self.tool_model.arlib_dataset = self.data
        #     self.precompute_embeddings_recbole()
        # except Exception as e:
        #     print(f"Error loading SASRec tool: {e}")

    def save(self, save_dir=None):
        pass
