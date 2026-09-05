import os
import json
import re
import torch
import numpy as np
import pandas as pd
import sys

# 假设当前文件位于 recommender/agent/AFL/utils/agent.py

from utils.api_request import api_request
from utils.model import SASRec


def llm_request(system_prompt: str, user_prompt: str, args, adapter_name: str = None):
    """
    统一推理入口：
    - 如果 args.local_bot 存在 -> 用本地 QwenLocal
    - 否则 -> 用原 api_request
    并发：
    - 本地 generate 用 lock 串行化，避免多线程炸显存
    """
    bot = getattr(args, "local_bot", None)
    lock = getattr(args, "local_bot_lock", None)

    if bot is not None:
        try:
            if lock is None:
                if adapter_name and hasattr(bot, "set_active_adapter"):
                    bot.set_active_adapter(adapter_name)
                return bot.chat(system_prompt, user_prompt)
            else:
                with lock:
                    if adapter_name and hasattr(bot, "set_active_adapter"):
                        bot.set_active_adapter(adapter_name)
                    return bot.chat(system_prompt, user_prompt)
        except Exception as e:
            print("[llm_request] local bot exception:", repr(e))
            return None

    # In local-Qwen mode, do not fallback to remote API when local bot is temporarily unavailable.
    if "Qwen3-8B" in str(getattr(args, "model", "")):
        print("[llm_request] local bot is None in local-Qwen mode; skip API fallback this round.")
        return None

    # fallback to API
    return api_request(system_prompt, user_prompt, args)


class RecAgent:
    def __init__(self, args, mode='prior_rec', dataset=None):
        self.memory = []
        self.info_list = []
        self.args = args
        self.mode = mode
        self.adapter_name = getattr(args, "rec_adapter_name", None)
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_response = ""
        

        self.dataset = dataset 
        if self.dataset is None:
            raise ValueError("[RecAgent] dataset (ARLib DataLoader) is required for initialization!")
            
        self.load_prompt()

    def load_prompt(self):
        """根据 dataset 对象中的名称属性决定加载哪套 Prompt"""

        data_name = str(getattr(self.dataset, 'dataName', '')).lower()
        dataset_dir_str = str(getattr(self.dataset, 'dataset_dir', '')).lower()
        

        if self.mode =='prior_rec':
            if 'lastfm' in data_name or 'lastfm' in dataset_dir_str:
                from constant.lastfm_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'ml-1m' in data_name or 'ml-1m' in dataset_dir_str:
                from constant.ml1m_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'ml100k' in data_name or 'ml100k' in dataset_dir_str:
                from constant.ml100k_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'beauty' in data_name or 'beauty' in dataset_dir_str:
                from constant.beauty_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'instruments' in data_name or 'instruments' in dataset_dir_str:
                from constant.instruments_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'cds_and_vinyl' in data_name or 'cds_and_vinyl' in dataset_dir_str:
                from constant.cds_and_vinyl_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            else:

                raise ValueError(f"[RecAgent] Unknown dataset name: '{data_name}'. Cannot load prompts.")
            
            self.rec_system_prompt = rec_system_prompt
            self.rec_user_prompt = rec_user_prompt
            self.rec_memory_system_prompt = rec_memory_system_prompt
            self.rec_memory_user_prompt = rec_memory_user_prompt
            self.rec_build_memory = rec_build_memory
        else:
            raise ValueError("Invalid mode: {}".format(self.mode))

    def act(self, data, reason=None, item=None):
        if self.mode =='prior_rec':
            # Unified prompt path: memory can be empty string.
            system_prompt = self.rec_memory_system_prompt
            history_str = '\n'.join(self.memory)
            user_prompt = self.rec_memory_user_prompt.format(
                data['seq_str'],
                data['len_cans'],
                data['cans_str'],
                data.get('prior_answer', 'Unknown'),
                history_str
            )
            



            # response = api_request(system_prompt, user_prompt, self.args)
            self.last_system_prompt = system_prompt
            self.last_user_prompt = user_prompt
            response = llm_request(system_prompt, user_prompt, self.args, adapter_name=self.adapter_name)
            self.last_response = response if response is not None else ""
            return response
        else:
            raise ValueError("Invalid mode: {}".format(self.mode))
        
    def build_memory(self, info):
        return self.rec_build_memory.format(
            info.get('epoch'),
            info.get('rec_item'),
            info.get('rec_reason'),
            info.get('user_reason')
        )
    
    def update_memory(self, info):
        self.info_list.append(info)
        self.memory.append(self.build_memory(info))

    def save_memory(self, path):

        with open(path, 'w', encoding='utf-8') as f:
            for item in self.info_list:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    def load_memory(self, path):
        self.info_list = []
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    self.info_list.append(json.loads(line))
        self.memory = [self.build_memory(info) for info in self.info_list]


class UserModelAgent:
    def __init__(self, args, mode='prior_rec', dataset=None):
        self.memory = []
        self.info_list = []
        self.args = args
        self.mode = mode
        self.adapter_name = getattr(args, "user_adapter_name", None)
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_response = ""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        

        self.dataset = dataset
        if self.dataset is None:
            raise ValueError("[UserModelAgent] dataset (ARLib DataLoader) is required!")

        self.load_prompt()
        

        self.id2name = dict()
        self.name2id = dict()
        self.build_id2name()


        self.sasrec_tool = args.sasrec_tool
        self.use_recbole_tool = True
        # print("[Agent] Using provided RecBole SASRec tool")
        self.item_num = getattr(args, 'item_size', 3494)
        self.seq_size = getattr(args, 'maxlen', 50)

        
    def build_id2name(self):
        """
        从 self.dataset (DataLoader) 中直接提取 ID 到名称的映射。
        不再依赖磁盘上的 .item 或 .json 文件。
        """
        # print("[UserModelAgent] Building ID map from Dataset Object...")
        
        if not hasattr(self.dataset, 'id2item'):
            print("[Agent] Warning: Dataset object has no 'id2item' attribute.")
            return

        count = 0

        for internal_id, raw_id in self.dataset.id2item.items():
            name = "Unknown"
            

            if hasattr(self.dataset, 'get_item_meta'):
                try:
                    meta = self.dataset.get_item_meta(internal_id)

                    if meta and 'movie_title' in meta:
                        name = str(meta['movie_title'])
                    elif meta and 'title' in meta:
                        name = str(meta['title'])
                    else:
                        name = str(raw_id)
                except:
                    name = str(raw_id)
            else:
                name = str(raw_id)
            

            if '|' in name:
                clean_name = name.split('|')[0]
            else:
                clean_name = name
            

            clean_name = clean_name.split(', The')[0].strip()
            
            self.id2name[internal_id] = clean_name
            self.name2id[clean_name] = internal_id
            count += 1
            
        # print(f"[Agent] ID Map built. {count} items mapped from memory.")
        

    def load_prompt(self):

        data_name = str(getattr(self.dataset, 'dataName', '')).lower()
        dataset_dir_str = str(getattr(self.dataset, 'dataset_dir', '')).lower()

        if self.mode == 'prior_rec':
            if 'lastfm' in data_name or 'lastfm' in dataset_dir_str:
                from constant.lastfm_prior_model_prompt import (
                    user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt,
                    user_peer_reason_system_prompt, user_peer_reason_user_prompt,
                    user_build_memory, user_build_memory_2, user_peer_build_memory
                )
            elif 'ml-1m' in data_name or 'ml-1m' in dataset_dir_str:
                from constant.ml1m_prior_model_prompt import (
                    user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt,
                    user_peer_reason_system_prompt, user_peer_reason_user_prompt,
                    user_build_memory, user_build_memory_2, user_peer_build_memory
                )
            elif 'ml100k' in data_name or 'ml100k' in dataset_dir_str:
                from constant.ml100k_prior_model_prompt import (
                    user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt,
                    user_peer_reason_system_prompt, user_peer_reason_user_prompt,
                    user_build_memory, user_build_memory_2, user_peer_build_memory
                )
            elif 'instruments' in data_name or 'instruments' in dataset_dir_str:
                from constant.instruments_prior_model_prompt import (
                    user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt,
                    user_peer_reason_system_prompt, user_peer_reason_user_prompt,
                    user_build_memory, user_build_memory_2, user_peer_build_memory
                )
            elif 'beauty' in data_name or 'beauty' in dataset_dir_str:
                from constant.beauty_prior_model_prompt import (
                    user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt,
                    user_peer_reason_system_prompt, user_peer_reason_user_prompt,
                    user_build_memory, user_build_memory_2, user_peer_build_memory
                )
            elif 'cds_and_vinyl' in data_name or 'cds_and_vinyl' in dataset_dir_str:
                from constant.cds_and_vinyl_prior_model_prompt import (
                    user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt,
                    user_peer_reason_system_prompt, user_peer_reason_user_prompt,
                    user_build_memory, user_build_memory_2, user_peer_build_memory
                )
            else:
                raise ValueError(f"Unknown dataset: {data_name}")
            
            self.user_system_promt = user_system_promt
            self.user_user_prompt = user_user_prompt
            self.user_memory_system_prompt = user_memory_system_prompt
            self.user_memory_user_prompt = user_memory_user_prompt
            self.user_peer_reason_system_prompt = user_peer_reason_system_prompt
            self.user_peer_reason_user_prompt = user_peer_reason_user_prompt
            self.user_build_memory = user_build_memory
            self.user_build_memory_2 = user_build_memory_2
            self.user_peer_build_memory = user_peer_build_memory
        else:

            pass

    def act(self, data, reason=None, item=None):
        if self.mode == 'prior_rec':

            model_output = self.model_generate(data['seq'], data['len_seq'], data['cans'])
            peer_reason = data.get('peer_reason', 'No additional user preference reason is available.')
            # Unified prompt path: memory can be empty string.
            system_prompt = self.user_memory_system_prompt.format(data['seq_str'], data['prior_answer'])
            history_str = '\n'.join(self.memory)
            user_prompt = self.user_memory_user_prompt.format(
                data['cans_str'],
                model_output,
                history_str,
                item,
                reason,
                peer_reason
            )

            # response = api_request(system_prompt, user_prompt, self.args)
            self.last_system_prompt = system_prompt
            self.last_user_prompt = user_prompt
            response = llm_request(system_prompt, user_prompt, self.args, adapter_name=self.adapter_name)
            self.last_response = response if response is not None else ""


            return response
        else:
            raise ValueError("Invalid mode: {}".format(self.mode))

    def explain_item_preference(self, data, item_name):
        seq_str = data.get('seq_str', '')
        if not seq_str:
            seq = data.get('seq', []) or []
            seq_str = ", ".join([self.id2name.get(i, "Unknown") for i in seq[-10:]])

        system_prompt = self.user_peer_reason_system_prompt.format(seq_str)
        user_prompt = self.user_peer_reason_user_prompt.format(item_name)
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        response = llm_request(system_prompt, user_prompt, self.args, adapter_name=self.adapter_name)
        self.last_response = response if response is not None else ""
        return self._extract_reason(response)

    @staticmethod
    def _extract_reason(response):
        if response is None:
            return None

        text = str(response).strip()
        if not text:
            return None

        match = re.search(r"Reason:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
        if match:
            reason = match.group(1).strip()
            reason = re.split(r"\n\s*(Decision|Item)\s*:", reason, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            return reason if reason else text
        return text

    def pred_model(self, data, score):
        seq_str = data.get('seq_str', '')
        cans_str = data.get('cans_str', '')
        pred_item = data.get('pred_item', '')
        prior_answer = data.get('prior_answer', 'Unknown')
        peer_reason = data.get('peer_reason', 'No additional user preference reason is available.')

        if len(self.memory) == 0:
            system_prompt = self.user_system_promt.format(seq_str, prior_answer)
            user_prompt = self.user_user_prompt.format(cans_str, pred_item, pred_item, score, peer_reason)
        else:
            history_str = '\n'.join(self.memory)
            system_prompt = self.user_memory_system_prompt.format(seq_str, prior_answer)
            user_prompt = self.user_memory_user_prompt.format(
                cans_str,
                pred_item,
                history_str,
                pred_item,
                score,
                peer_reason
            )
            
        # response = api_request(system_prompt, user_prompt, self.args)
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        response = llm_request(system_prompt, user_prompt, self.args, adapter_name=self.adapter_name)
        self.last_response = response if response is not None else ""
        return response
    
    def build_memory(self, info):
        if info.get('peer_like_reason') is not None:
            src_user = info.get('source_target_user')
            src_stage = info.get('source_stage')
            rec_item = info.get('rec_item')
            reason = info.get('peer_like_reason')
            return (
                f'As a peer user for target user {src_user} in stage {src_stage}, '
                f'you explained why you may like movie {rec_item}.\n'
                f'Your reason is: {reason}\n'
            )

        user_reason = info.get('user_reason')
        rec_reason = info.get('rec_reason')
        if user_reason is not None:
            return self.user_build_memory.format(
                info.get('epoch'),
                info.get('rec_item'),
                rec_reason,
                user_reason
            )
        return self.user_build_memory_2.format(
            info.get('epoch'),
            info.get('rec_item'),
            rec_reason
        )
    
    def update_memory(self, info):
        self.info_list.append(info)
        self.memory.append(self.build_memory(info))

    def save_memory(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            for item in self.info_list:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    def load_memory(self, path):
        self.info_list = []
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    self.info_list.append(json.loads(line))
        self.memory = [self.build_memory(info) for info in self.info_list]

    def model_generate(self, seq, len_seq, candidates):
        return self._model_generate_recbole(seq, len_seq, candidates)


    def score(self, seq, len_seq, candidates):
        if self.use_recbole_tool:
            return self._score_recbole(seq, len_seq, candidates)
        
        # 原有逻辑
        seq = [int(x) for x in list(seq)]
        states = torch.LongTensor(np.array([seq])).to(self.device)
        prediction = self.model.forward_eval(states, np.array([len_seq]))

        sampling_idx=[True]*self.item_num
        for i in candidates:
            sampling_idx.__setitem__(int(i),False)
        sampling_idxs = torch.stack([torch.tensor(sampling_idx)],dim=0)
        prediction = prediction.cpu().detach().masked_fill(sampling_idxs,prediction.min().item()-1)
        values, topK = prediction.topk(len(candidates), dim=1, largest=True, sorted=True)
        
        score_dict = {}
        for i in range(len(topK.numpy()[0])):
            id = topK.numpy()[0][i]
            val = values.numpy()[0][i]
            name = self.id2name.get(id, str(id))
            score_dict[name] = val
        return score_dict
    
    def _model_generate_recbole(self, seq, len_seq, candidates):
        """调用 RecBole SASRec 工具生成推荐"""
        score_dict = self._score_recbole(seq, len_seq, candidates)
        sorted_items = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
        len_ret = max(1, int(len(sorted_items) / 2))
        name_list = [name for name, score in sorted_items[:len_ret]]
        return ', '.join(name_list)
    
    def _score_recbole(self, seq, len_seq, candidates):
        """
        调用 RecBole SASRec 工具进行打分。
        需要先将 Internal ID 转回 Raw ID。
        """
        seq = [int(x) for x in list(seq)]
        candidates = [int(x) for x in candidates]
        
        arlib_dataset = self.sasrec_tool.arlib_dataset
        
        # Internal ID -> Raw ID
        raw_seq = [arlib_dataset.id2item.get(i) for i in seq if arlib_dataset.id2item.get(i) is not None]
        raw_candidates = [arlib_dataset.id2item.get(i) for i in candidates if arlib_dataset.id2item.get(i) is not None]
        
        if not raw_seq or not raw_candidates:
            return {}
        

        score_dict_by_raw_id = self.sasrec_tool.predict_with_sequence(
            item_sequence=raw_seq,
            candidate_ids=raw_candidates
        )
        
        # Raw ID -> Name
        score_dict = {}
        for raw_id, score in score_dict_by_raw_id.items():
            iid_internal = arlib_dataset.item.get(str(raw_id))
            if iid_internal is not None:

                name = self.id2name.get(iid_internal, str(raw_id))
                score_dict[name] = score
        
        return score_dict
