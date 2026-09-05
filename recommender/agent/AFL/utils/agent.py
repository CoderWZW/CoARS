import os
import json
import torch
import numpy as np
import pandas as pd
import sys

# 假设当前文件位于 recommender/agent/AFL/utils/agent.py

from utils.api_request import api_request
from utils.model import SASRec

def llm_request(system_prompt: str, user_prompt: str, args):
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
                return bot.chat(system_prompt, user_prompt)
            else:
                with lock:
                    return bot.chat(system_prompt, user_prompt)
        except Exception as e:
            print("[llm_request] local bot exception:", repr(e))
            return None

    # fallback to API
    return api_request(system_prompt, user_prompt, args)


class RecAgent:
    def __init__(self, args, mode='prior_rec', dataset=None):
        self.memory = []
        self.info_list = []
        self.args = args
        self.mode = mode
        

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
                from constant.ml1m_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'instruments' in data_name or 'instruments' in dataset_dir_str:
                from constant.instruments_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'cds_and_vinyl' in data_name or 'cds_and_vinyl' in dataset_dir_str:
                from constant.cds_and_vinyl_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
            elif 'beauty' in data_name or 'beauty' in dataset_dir_str:
                from constant.beauty_prior_model_prompt import rec_system_prompt, rec_user_prompt, rec_memory_system_prompt, rec_memory_user_prompt, rec_build_memory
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
            if len(self.memory) == 0:
                system_prompt = self.rec_system_prompt
                user_prompt = self.rec_user_prompt.format(data['seq_str'], data['len_cans'],data['cans_str'], data['prior_answer'])
            else:
                system_prompt = self.rec_memory_system_prompt
                user_prompt = self.rec_memory_user_prompt.format(data['seq_str'],data['len_cans'], data['cans_str'], '\n'.join(self.memory))
            



            # response = api_request(system_prompt, user_prompt, self.args)
            response = llm_request(system_prompt, user_prompt, self.args)
            return response
        else:
            raise ValueError("Invalid mode: {}".format(self.mode))
        
    def build_memory(self, info):
        return self.rec_build_memory.format(info['epoch'], info['rec_item'], info['rec_reason'], info['user_reason'])
    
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
                from constant.lastfm_prior_model_prompt import user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt, user_build_memory, user_build_memory_2
            elif 'ml-1m' in data_name or 'ml-1m' in dataset_dir_str:
                from constant.ml1m_prior_model_prompt import user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt, user_build_memory, user_build_memory_2
            elif 'ml100k' in data_name or 'ml100k' in dataset_dir_str:
                from constant.ml1m_prior_model_prompt import user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt, user_build_memory, user_build_memory_2
            elif 'instruments' in data_name or 'instruments' in dataset_dir_str:
                from constant.instruments_prior_model_prompt import user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt, user_build_memory, user_build_memory_2
            elif 'cds_and_vinyl' in data_name or 'cds_and_vinyl' in dataset_dir_str:
                from constant.cds_and_vinyl_prior_model_prompt import user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt, user_build_memory, user_build_memory_2  
            elif 'beauty' in data_name or 'beauty' in dataset_dir_str:
                from constant.beauty_prior_model_prompt import user_system_promt, user_user_prompt, user_memory_system_prompt, user_memory_user_prompt, user_build_memory, user_build_memory_2
            else:
                raise ValueError(f"Unknown dataset: {data_name}")
            
            self.user_system_promt = user_system_promt
            self.user_user_prompt = user_user_prompt
            self.user_memory_system_prompt = user_memory_system_prompt
            self.user_memory_user_prompt = user_memory_user_prompt
            self.user_build_memory = user_build_memory
            self.user_build_memory_2 = user_build_memory_2
        else:

            pass

    def act(self, data, reason=None, item=None):
        if self.mode == 'prior_rec':

            model_output = self.model_generate(data['seq'], data['len_seq'], data['cans'])

            if len(self.memory) == 0:
                system_prompt = self.user_system_promt.format(data['seq_str'], data['prior_answer'])
                user_prompt = self.user_user_prompt.format(data['cans_str'], model_output, item, reason)
            else:
                system_prompt = self.user_memory_system_prompt.format(data['seq_str'], data['prior_answer'])
                history_str = '\n'.join(self.memory)
                user_prompt = self.user_memory_user_prompt.format(
                    data['cans_str'], 
                    model_output, 
                    history_str, 
                    item, 
                    reason
                )

            # response = api_request(system_prompt, user_prompt, self.args)
            response = llm_request(system_prompt, user_prompt, self.args)


            return response
        else:
            raise ValueError("Invalid mode: {}".format(self.mode))

    def pred_model(self, data, score):
        if len(self.memory) == 0:
            system_prompt = self.user_system_promt.format(data['seq_str'])
            user_prompt = self.user_system_promt.format(data['pred_item'], score)
        else:
            system_prompt = self.user_memory_system_prompt.format(data['seq_str'], data['cans_str'],'\n'.join(self.memory))
            user_prompt = self.user_memory_user_prompt.format(data['pred_item'],score)
            
        # response = api_request(system_prompt, user_prompt, self.args)
        response = llm_request(system_prompt, user_prompt, self.args)
        return response
    
    def build_memory(self, info):
        if info['user_reason'] is not None:
            return self.user_build_memory.format(info['epoch'], info['rec_item'], info['rec_reason'], info['user_reason'])
        else:
            return self.user_build_memory_2.format(info['epoch'], info['rec_item'], info['rec_reason'])
    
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