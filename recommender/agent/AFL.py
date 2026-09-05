# recommender/agent/AFL.py
import os
import sys
import json
import time
import glob
import math
import random
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

BOT = None
BOT_LOCK = threading.Lock()
# BOT_LOCK = threading.Semaphore(2)
BOT_INIT_LOCK = threading.Lock()


# ==========================================

# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
AFL_sub_package_path = os.path.join(current_dir, 'AFL')

if os.path.exists(AFL_sub_package_path) and AFL_sub_package_path not in sys.path:
    sys.path.insert(0, AFL_sub_package_path)

try:
    from utils.agent import RecAgent, UserModelAgent
    from utils.regular_function import split_rec_reponse, split_user_response
    from utils.local_request import QwenLocal
    from dataset.afl_dataset import AFLDataset
    print("[AFL] Dependencies loaded successfully from AFL sub-package.")
except ImportError as e:
    print(f"[AFL] CRITICAL ERROR: Could not import dependencies: {e}")
    RecAgent = None
    UserModelAgent = None
    ML1MDataset = None


class AFL:
    """
    AFL = SASRec(RecBole) prior + LLM Agent reranking.
    """

    def __init__(self, args, data):
        print("Recommender: AFL (SASRec + Agent Reranking)")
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
                    for field in ['movie_title', 'title', 'track_name', 'artist_name', 'name']:
                        if field in meta and meta[field]:
                            name = str(meta[field])
                            break
            except Exception:
                name = None

        if not name and hasattr(self.data, 'get_item_name'):
            try:
                item_name = self.data.get_item_name(internal_item_id)
                if item_name and not str(item_name).startswith("Unknown_Item_") and not str(item_name).startswith("Item_"):
                    name = str(item_name)
            except Exception:
                name = None

        if not name:
            raw = self._to_raw_id(internal_item_id, is_user=False)
            # Avoid putting bare numeric IDs directly into prompts.
            if raw is None:
                name = f"Item_{internal_item_id}"
            else:
                raw_str = str(raw)
                name = f"Item_{raw_str}" if raw_str.isdigit() else raw_str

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

    # =========================================================================

    # =========================================================================

    def train(self, save_dir=None,root_dir=None, **kwargs):
        if self.tool_model is None:
            raise ValueError("Error: tool_model (SASRec wrapper) not injected from ARLib.")
        if not hasattr(self.tool_model, "recbole_model") or self.tool_model.recbole_model is None:
            raise ValueError("Error: tool_model not loaded. Please ensure tool_model.load(...) called.")

        self.model = self.tool_model.recbole_model
        self.tool_model.arlib_dataset = self.data

        try:
            self.state_size = int(self.tool_model.recbole_config['MAX_ITEM_LIST_LENGTH'])
        except Exception:
            self.state_size = getattr(self, "state_size", 50)

        self.precompute_embeddings_recbole()
        candidates_map = self._load_candidate_json(save_dir=root_dir)
        self._generate_prior_score_csv(candidates_map, output_dir=save_dir, use_candidates=self.use_candidate_prior)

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

        self._warmup_agent_memory_on_val(save_dir=save_dir, root_dir=root_dir)

    def _load_candidate_json(self, save_dir, suffix: str = ""):
        file_name = f"candidates{suffix}.json"
        candidate_path = os.path.join(save_dir, file_name) if save_dir else None
        if os.path.exists(candidate_path):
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


        test_data = getattr(self.data, 'val_data', []) if suffix == "_val" else getattr(self.data, 'test_data', [])
        test_targets = {}
        stage_histories = {}
        for x in test_data:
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

        if csv_data:
            pd.DataFrame(csv_data).to_csv(csv_path, index=False)
            print(f"Saved {len(csv_data)} rows to {csv_path}")
        else:
            print("Warning: No prior CSV rows generated.")

    def _warmup_agent_memory_on_val(self, save_dir=None, root_dir=None):
        print("[AFL] Warming up agent memory on val set before test...")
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
        val_users = list(dict.fromkeys(val_users))

        if not val_users:
            print("[AFL] No val users for memory warmup, skip.")
            return

        max_workers = self.args.agent_workers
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
                ): u_raw
                for u_raw in val_users
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Val Memory Warmup"):
                try:
                    future.result()
                except Exception:
                    continue
        print(f"[AFL] Val memory warmup finished: {len(val_users)} users.")


    # =========================================================================

    # =========================================================================

    def _build_test_gt(self):
        """
        return: dict {u_raw(str): gt_item_int(ARLib internal id)}
        """
        gt = {}
        test_data = getattr(self.data, 'test_data', [])
        for x in test_data:
            u_int = x[0]
            i_int = x[1]
            u_raw = self._to_raw_id(u_int, is_user=True)
            if u_raw is None:
                continue
            gt[str(u_raw)] = int(i_int)
        return gt

    def test(self, save_dir=None,root_dir=None, **kwargs):
        print('Evaluating AFL (Agent Reranking)...')
        self.agent_results = {}

        agent_args = self._prepare_agent_args()
        agent_dataset = self._load_agent_dataset(root_dir)
        prior_recs = self._load_prior_recs(save_dir=save_dir)

        self.id2name_cache = {iid: self._get_item_display_name(iid) for iid in self.data.id2item.keys()}

        test_users = []
        test_data = getattr(self.data, 'test_data', [])
        for x in test_data:
            u_raw = self._to_raw_id(x[0], is_user=True)
            if u_raw is not None:
                test_users.append(str(u_raw))

        print(f"Testing on {len(test_users)} users using ThreadPool...")

        gt_map = self._build_test_gt()  # u_raw -> gt_item_int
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

        final_total = 0
        final_hit = 0
        any_total = 0
        any_hit = 0

        user_tp = 0
        user_tn = 0
        user_fp = 0
        user_fn = 0
        user_total_events = 0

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

                if result:
                    u_key, _, internal_recs_list = result
                    if internal_recs_list:
                        u_int = self._to_internal_id(u_key, is_user=True)
                        if u_int is not None:
                            self.agent_results[u_int] = internal_recs_list

                        gt_i = gt_map.get(str(u_key))
                        if gt_i is not None and int(gt_i) in set(internal_recs_list[:report_k]):
                            hits += 1

                    gt_i = gt_map.get(str(u_key))
                    user_eval = self._compute_user_eval_from_rec_memory(
                        save_dir=save_dir,
                        u_raw=u_key,
                        gt_item_int=gt_i,
                    )
                    if user_eval is not None:
                        final_total += 1
                        if bool(user_eval.get("final_correct", False)):
                            final_hit += 1
                        any_total += 1
                        if bool(user_eval.get("any_correct", False)):
                            any_hit += 1
                        user_tp += int(user_eval.get("tp", 0))
                        user_tn += int(user_eval.get("tn", 0))
                        user_fp += int(user_eval.get("fp", 0))
                        user_fn += int(user_eval.get("fn", 0))
                        user_total_events += int(user_eval.get("total_events", 0))

                if report_interval > 0 and (processed % report_interval == 0 or processed == len(test_users)):
                    hr = hits / max(1, processed)
                    tqdm.write(f"[AFL][HR@{report_k}] processed={processed}/{len(test_users)} hits={hits} hr={hr:.4f}")

        metric_users = int(final_total)
        rec_correct_users = int(final_hit)
        rec_all_metric_users = int(any_total)
        rec_all_correct_users = int(any_hit)

        rec_acc = (rec_correct_users / metric_users) if metric_users > 0 else None
        rec_all_acc = (rec_all_correct_users / rec_all_metric_users) if rec_all_metric_users > 0 else None

        total_user_events = int(user_total_events)
        user_correct_events = int(user_tp + user_tn)
        user_acc = (user_correct_events / total_user_events) if total_user_events > 0 else None
        user_precision = (user_tp / max(1, user_tp + user_fp)) if total_user_events > 0 else None
        user_recall = (user_tp / max(1, user_tp + user_fn)) if total_user_events > 0 else None
        if user_precision is None or user_recall is None or (user_precision + user_recall) <= 1e-12:
            user_f1 = None if total_user_events <= 0 else 0.0
        else:
            user_f1 = 2.0 * user_precision * user_recall / (user_precision + user_recall)

        both_correct_users = int(user_tp)
        both_acc = (both_correct_users / metric_users) if metric_users > 0 else None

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
            "user_correct_users": int(user_correct_events),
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
            "post_update_phase_users": 0,
            "post_update_phase_rec_acc": None,
            "post_update_phase_user_acc": None,
            "post_update_phase_both_acc": None,
            "post_update_phase_user_precision": None,
            "post_update_phase_user_recall": None,
            "post_update_phase_user_f1": None,
            "test_onpolicy_enabled": False,
            "test_onpolicy_update_interval": int(max(1, int(getattr(self.args, "rl_onpolicy_update_interval", 1)))),
            "test_onpolicy_update_attempts": 0,
            "test_onpolicy_update_success": 0,
            "test_onpolicy_update_fail": 0,
            "enable_rl_lora": bool(getattr(self.args, "enable_rl_lora", False)),
            "use_rl_lora_in_test": bool(getattr(self.args, "use_rl_lora_in_test", True)),
            "overall_topk_metrics": overall_metrics,
        }
        self._write_eval_metrics(save_dir, test_metrics, stage="test")

        return self.agent_results

    def _compute_user_eval_from_rec_memory(self, save_dir, u_raw, gt_item_int):
        if not save_dir or u_raw is None or gt_item_int is None:
            return None

        safe_u = str(u_raw).replace("/", "_").replace("\\", "_").replace(" ", "_")
        rec_mem_path = os.path.join(save_dir, "agent_memory", "rec", f"{safe_u}.jsonl")
        if not os.path.exists(rec_mem_path):
            return None

        records = []
        try:
            with open(rec_mem_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    stage = obj.get("stage")
                    ep = obj.get("epoch")
                    rec = obj.get("rec_item")
                    if ep is None or rec is None:
                        continue
                    try:
                        stage = str(stage).strip().lower() if stage is not None else None
                        records.append((stage, int(ep), rec))
                    except Exception:
                        continue
        except Exception:
            return None

        if not records:
            return None

        has_stage = any((s is not None and s != "") for s, _, _ in records)
        if has_stage:
            records = [(ep, rec) for s, ep, rec in records if s == "test"]
        else:
            records = [(ep, rec) for _, ep, rec in records]

        if not records:
            return None

        records.sort(key=lambda x: x[0])
        min_epoch = records[0][0]
        max_epoch = records[-1][0]

        first_rec_at_min = None
        for ep, rec in records:
            if ep == min_epoch:
                first_rec_at_min = rec

        last_rec_at_max = None
        for ep, rec in records:
            if ep == max_epoch:
                last_rec_at_max = rec

        if last_rec_at_max is None:
            return None

        gt_item_int = int(gt_item_int)
        gt_title = " ".join(str(self.id2name_cache.get(gt_item_int, self._get_item_display_name(gt_item_int))).strip().lower().split())

        def _is_correct(rec_item):
            if rec_item is None:
                return False
            try:
                return int(str(rec_item).strip()) == gt_item_int
            except Exception:
                pass
            rec_title = " ".join(str(rec_item).strip().lower().split())
            return rec_title == gt_title

        final_correct = bool(_is_correct(last_rec_at_max))
        any_correct = any(_is_correct(rec) for _, rec in records)
        first_correct = bool(_is_correct(first_rec_at_min)) if first_rec_at_min is not None else None

        tp = 1 if final_correct else 0
        fp = 0 if final_correct else 1
        tn = 0
        fn = 0
        total_events = 1

        for ep, rec in records:
            if ep == max_epoch:
                continue
            y = bool(_is_correct(rec))
            total_events += 1
            if y:
                fn += 1
            else:
                tn += 1

        return {
            "first_correct": first_correct,
            "final_correct": final_correct,
            "any_correct": bool(any_correct),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "total_events": int(total_events),
        }
    def _process_single_user_agent(self, u_raw, agent_args, agent_dataset, prior_recs, save_dir, stage="test"):
        try:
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
            # Force name-based history text to avoid exposing raw/internal IDs in prompts.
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
                    print(f"[AFL][CandidateFallback] user={u_raw} stage={stage} -> {len(cands_int)} candidates")

            if not cands_int:
                return None

            cand_names = [self.id2name_cache.get(i, self._get_item_display_name(i)) for i in cands_int]
            data_sample["cans"] = cands_int
            data_sample["len_cans"] = len(cands_int)
            data_sample['_candidate_names'] = cand_names
            data_sample['cans_str'] = ", ".join(cand_names)

            rec_item_name = self._run_agent_loop(
                agent_args,
                data_sample,
                save_dir=save_dir,
                u_raw=u_raw,
                stage=stage,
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

            return (u_raw, rec_list_entry, final_order_ints[:self.max_N])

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
            print(f"[AFL] Warning: fallback candidates from tool failed: {e}")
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
    def _normalize_item_text(x):
        if x is None:
            return ""
        return " ".join(str(x).strip().lower().split())

    def _load_used_rec_items(self, rec_mem_path):
        used = set()
        if not rec_mem_path or not os.path.exists(rec_mem_path):
            return used
        try:
            with open(rec_mem_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    rec_item = obj.get("rec_item")
                    key = self._normalize_item_text(rec_item)
                    if key:
                        used.add(key)
        except Exception:
            return used
        return used

    def _run_agent_loop(self, agent_args, data_sample, save_dir=None, u_raw=None, stage="test"):
        if not agent_args:
            if data_sample.get('prior_answer'):
                return data_sample['prior_answer']
            cans = data_sample.get('cans_str', '')
            cand_list = [x.strip() for x in cans.split(',') if x.strip()]
            return random.choice(cand_list) if cand_list else None

        try:
            rec_agent = RecAgent(agent_args, mode='prior_rec', dataset=self.data)
            user_agent = UserModelAgent(agent_args, mode='prior_rec', dataset=self.data)
            user_agent.id2name = self.id2name_cache
        except Exception as e:
            print(f"[Agent Init Error] {e}")
            return None


        rec_mem_path, user_mem_path = None, None
        if save_dir and u_raw is not None:
            base_dir = os.path.join(save_dir, "agent_memory")
            rec_dir = os.path.join(base_dir, "rec")
            user_dir = os.path.join(base_dir, "user")
            os.makedirs(rec_dir, exist_ok=True)
            os.makedirs(user_dir, exist_ok=True)

            safe_u = str(u_raw).replace("/", "_").replace("\\", "_").replace(" ", "_")
            rec_mem_path = os.path.join(rec_dir, f"{safe_u}.jsonl")
            user_mem_path = os.path.join(user_dir, f"{safe_u}.jsonl")


            if os.path.exists(rec_mem_path):
                print(f"Loading RecAgent memory from {rec_mem_path}")
                try:
                    rec_agent.load_memory(rec_mem_path)
                except Exception as e:
                    print(f"[AFL] Warning: load RecAgent memory failed: {e}")
            else:
                print(f"Warning: RecAgent memory not found in {rec_mem_path}")

            if os.path.exists(user_mem_path):
                print(f"Loading UserModelAgent memory from {user_mem_path}")
                try:
                    user_agent.load_memory(user_mem_path)
                except Exception as e:
                    print(f"[AFL] Warning: load UserModelAgent memory failed: {e}")
            else:
                print(f"Warning: UserModelAgent memory not found in {user_mem_path}")

        candidate_pool = []
        for name in data_sample.get("_candidate_names", []):
            text = str(name).strip()
            if text:
                candidate_pool.append(text)
        # keep original order while removing duplicates
        candidate_pool = list(dict.fromkeys(candidate_pool))

        used_rec_items = self._load_used_rec_items(rec_mem_path)
        rec_item_final = None
        for epoch in range(1, agent_args.max_epoch + 1):
            if candidate_pool:
                available_items = [x for x in candidate_pool if self._normalize_item_text(x) not in used_rec_items]
                if not available_items:
                    break
                data_sample['cans_str'] = ", ".join(available_items)
            else:
                available_items = []

            rec_reason, rec_item = self._retry_agent_action(rec_agent, data_sample, mode='rec')
            if not rec_item:
                break

            # enforce non-repeat and candidate-closed recommendation
            rec_key = self._normalize_item_text(rec_item)
            rec_item_canonical = None
            if available_items:
                if rec_key in used_rec_items:
                    rec_item_canonical = random.choice(available_items)
                else:
                    for cand in available_items:
                        ck = self._normalize_item_text(cand)
                        if rec_key == ck or rec_key in ck or ck in rec_key:
                            rec_item_canonical = cand
                            break
                    if rec_item_canonical is None:
                        rec_item_canonical = random.choice(available_items)

            if rec_item_canonical is not None:
                rec_item = rec_item_canonical
                rec_key = self._normalize_item_text(rec_item)

            if rec_key:
                used_rec_items.add(rec_key)

            if agent_args.max_epoch == 1:
                rec_item_final = rec_item
                break

            user_reason, is_accepted = self._retry_agent_action(
                user_agent, data_sample, mode='user',
                context=(rec_reason, rec_item)
            )

            mem = {
                "epoch": epoch,
                "stage": str(stage),
                "rec_reason": rec_reason,
                "rec_item": rec_item,
                "user_reason": user_reason,
            }


            rec_agent.update_memory(mem)
            user_agent.update_memory(mem)


            if rec_mem_path:
                try:
                    rec_agent.save_memory(rec_mem_path)
                except Exception as e:
                    print(f"[AFL] Warning: save RecAgent memory failed: {e}")

            if user_mem_path:
                try:
                    user_agent.save_memory(user_mem_path)
                except Exception as e:
                    print(f"[AFL] Warning: save UserModelAgent memory failed: {e}")

            rec_item_final = rec_item
            if is_accepted:
                break


        if rec_mem_path:
            try:
                rec_agent.save_memory(rec_mem_path)
            except Exception:
                pass
        if user_mem_path:
            try:
                user_agent.save_memory(user_mem_path)
            except Exception:
                pass

        return rec_item_final

    def _retry_agent_action(self, agent, sample, mode='rec', context=None):
        for i in range(3):
            try:
                if mode == 'rec':
                    resp = agent.act(sample)
                    reason, item = split_rec_reponse(resp)
                    if item:
                        return reason, item
                else:
                    reason_rec, item_rec = context
                    resp = agent.act(sample, reason_rec, item_rec)
                    reason, accepted = split_user_response(resp)
                    if accepted is not None:
                        return reason, accepted
            except Exception as e:
                print(f"[Agent Error Retry {i+1}/3] User: {sample.get('user_id', 'unknown')} | Error: {e}")
                time.sleep(1)
        return (None, None)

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

    @staticmethod
    def _write_eval_metrics(save_dir, metrics, stage="test"):
        if not save_dir:
            return
        out_dir = os.path.join(save_dir, "eval_metrics")
        os.makedirs(out_dir, exist_ok=True)

        latest_path = os.path.join(out_dir, f"{stage}_metrics_latest.json")
        with open(latest_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        history_path = os.path.join(out_dir, f"{stage}_metrics_history.jsonl")
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

        print(f"[AFL][{stage.upper()}-METRICS] Saved latest -> {latest_path}")
        print(f"[AFL][{stage.upper()}-METRICS] Appended history -> {history_path}")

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

    def _prepare_agent_args(self):
        global BOT, BOT_LOCK
        ns = SimpleNamespace(**self.args.__dict__)
        ns.api_key = getattr(ns, 'api_key', "sk-...")
        ns.model = getattr(ns, 'model', "glm-4-flash")
        ns.maxlen = self.state_size
        ns.item_size = self.item_num
        ns.max_retry_num = 3
        ns.max_epoch = getattr(ns, 'max_epoch', 4)
        ns.temperature = getattr(ns, 'temperature', 0.2)
        ns.sasrec_tool = self.tool_model

        ns.local_bot = BOT
        ns.local_bot_lock = BOT_LOCK

        return ns

    def _load_agent_dataset(self, save_dir, stage='test', suffix=''):
        if not AFLDataset:
            return {}

        print("[AFL] Loading candidates for Dataset...")
        candidates_map = self._load_candidate_json(save_dir, suffix=suffix)
        if not candidates_map:
            print("[AFL] Warning: No candidates map loaded! Agent will have no options.")

        print("[AFL] Initializing AFLDataset with ARLib data and Candidates...")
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

        print(f"[AFL] Loaded {len(agent_data_dict)} users from Agent Dataset.")
        return agent_data_dict

    def _load_prior_recs(self, save_dir, suffix=''):
        csv_path = os.path.join(save_dir, "prior_csv", f"SASRec{suffix}.csv") if save_dir else None
        recs = {}

        if not csv_path:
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
        pass
        # original_path = path
        # if os.path.isdir(path):
        #     files = sorted(glob.glob(os.path.join(path, "*.pth")), key=os.path.getmtime)
        #     if files:
        #         path = files[-1]
        #     else:
        #         print(f"AFL.load(): No .pth found in dir {original_path}")
        #         return

        # print(f"AFL Loading SASRec from: {path}")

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





