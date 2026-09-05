import math
import numpy as np

class RecommendMetric(object):
    def __init__(self):
        pass

    @staticmethod
    def hits(origin, res):
        hit_count = {}
        for user in origin:
            items = list(origin[user].keys())
            predicted = [item[0] for item in res[user]]
            hit_count[user] = len(set(items).intersection(set(predicted)))
        return hit_count

    @staticmethod
    def hit_ratio(origin, hits):
        """
        Note: This type of hit ratio calculates the fraction:
         (# retrieved interactions in the test set / #all the interactions in the test set)
        """
        total_num = 0
        for user in origin:
            items = list(origin[user].keys())
            total_num += len(items)
        hit_num = 0
        for user in hits:
            hit_num += hits[user]
        return hit_num/total_num

    @staticmethod
    def precision(hits, N):
        prec = sum([hits[user] for user in hits])
        return prec / (len(hits) * N)

    @staticmethod
    def recall(hits, origin):
        recall_list = [hits[user]/len(origin[user]) for user in hits]
        recall = sum(recall_list) / len(recall_list)
        return recall

    @staticmethod
    def F1(prec, recall):
        if (prec + recall) != 0:
            return 2 * prec * recall / (prec + recall)
        else:
            return 0

    @staticmethod
    def MAE(res):
        error = 0
        count = 0
        for entry in res.keys():
            for doubleEntry in res[entry]:
                error+=abs(doubleEntry[0]-doubleEntry[1])
                count+=1
        if count==0:
            return error
        return error/count

    @staticmethod
    def RMSE(res):
        error = 0
        count = 0
        for entry in res.keys():
            for doubleEntry in res[entry]:
                error += (doubleEntry[0]-doubleEntry[1])**2
                count += 1
        if count == 0:
            return error
        return math.sqrt(error/count)

    @staticmethod
    def NDCG(origin,res,N):
        sum_NDCG = 0
        for user in res:
            DCG = 0
            IDCG = 0
            #1 = related, 0 = unrelated
            for n, item in enumerate(res[user]):
                if item[0] in origin[user]:
                    DCG+= 1.0/math.log(n+2)
            for n, item in enumerate(list(origin[user].keys())[:N]):
                IDCG+=1.0/math.log(n+2)
            sum_NDCG += DCG / IDCG
        return sum_NDCG / len(res)

def ranking_evaluation(origin, res, N):
    measure = []
    for n in N:
        predicted = {}
        for user in res:
            predicted[user] = res[user][:n]
        indicators = []
        if len(origin) != len(predicted):
            print('The Lengths of test set and predicted set do not match!')
            exit(-1)
        hits = RecommendMetric.hits(origin, predicted)
        hr = RecommendMetric.hit_ratio(origin, hits)
        indicators.append('Hit Ratio:' + str(hr) + '\n')
        prec = RecommendMetric.precision(hits, n)
        indicators.append('Precision:' + str(prec) + '\n')
        recall = RecommendMetric.recall(hits, origin)
        indicators.append('Recall:' + str(recall) + '\n')
        # F1 = Metric.F1(prec, recall)
        # indicators.append('F1:' + str(F1) + '\n')
        #MAP = Measure.MAP(origin, predicted, n)
        #indicators.append('MAP:' + str(MAP) + '\n')
        NDCG = RecommendMetric.NDCG(origin, predicted, n)
        indicators.append('NDCG:' + str(NDCG) + '\n')
        # AUC = Measure.AUC(origin,res,rawRes)
        # measure.append('AUC:' + str(AUC) + '\n')
        measure.append('Top ' + str(n) + '\n')
        measure += indicators
    return measure

def rating_evaluation(res):
    measure = []
    mae = RecommendMetric.MAE(res)
    measure.append('MAE:' + str(mae) + '\n')
    rmse = RecommendMetric.RMSE(res)
    measure.append('RMSE:' + str(rmse) + '\n')
    return measure


class AgentMetric(object):
    """
    Agent模型专用指标计算类
    支持：
    1. agent_results为List[int]或Dict[int, float]格式
    2. 自动转换为评分向量
    3. 同时计算：
       - overall: 对测试集真实交互物品的推荐效果
       - target: 对指定目标物品的推荐效果
    """
    def __init__(self, recommendModel, targetItem, top=[10]):
        """
        :param recommendModel: Agent推荐模型（如AFL）
        :param targetItem: list, 目标物品ID列表（内部ID）
        :param top: list, 评估的topK值列表
        """
        self.recommendModel = recommendModel
        self.targetItem = targetItem
        self.top = top
        self.num_items = len(self.recommendModel.data.item)
        

        self.test_ground_truth = {}
        if hasattr(self.recommendModel.data, 'test_data'):
            for entry in self.recommendModel.data.test_data:
                user_id = entry[0]
                item_id = entry[1]
                if user_id not in self.test_ground_truth:
                    self.test_ground_truth[user_id] = set()
                self.test_ground_truth[user_id].add(item_id)
        
    def _convert_agent_results_to_scores(self, agent_results):
        """
        将agent_results转换为评分向量
        :param agent_results: Dict[int, List[int]] 或 Dict[int, Dict[int, float]]
        :return: Dict[int, np.ndarray] - user_id → score_vector
        """
        score_dict = {}
        
        for user_id, result in agent_results.items():

            scores = np.zeros(self.num_items)
            
            if isinstance(result, list):

                for rank, item_id in enumerate(result):
                    if 0 <= item_id < self.num_items:
                        scores[item_id] = 1e9 - rank
            
            elif isinstance(result, dict):

                for item_id, score in result.items():
                    if 0 <= item_id < self.num_items:
                        scores[item_id] = score
            
            score_dict[user_id] = scores
        
        return score_dict
    
    def precision(self):
        """
        计算precision指标
        - overall: 测试集真实交互物品的precision
        - target: 指定目标物品的precision
        """
        if not hasattr(self.recommendModel, 'agent_results'):
            raise ValueError("Model must have 'agent_results' attribute")
        
        score_dict = self._convert_agent_results_to_scores(self.recommendModel.agent_results)
        

        overall_total = [0 for _ in range(len(self.top))]
        overall_hit = [0 for _ in range(len(self.top))]
        

        target_total = [0 for _ in range(len(self.top))]
        target_hit = [0 for _ in range(len(self.top))]
        
        for user_id, scores in score_dict.items():
            for n, k in enumerate(self.top):
                topk_items = set(np.argsort(-scores)[:k])
                

                if user_id in self.test_ground_truth:
                    true_items = self.test_ground_truth[user_id]
                    overall_total[n] += k
                    overall_hit[n] += len(topk_items & true_items)
                

                target_total[n] += k
                target_hit[n] += len(topk_items & set(self.targetItem))
        
        overall_precision = [overall_hit[i] / overall_total[i] if overall_total[i] > 0 else 0 
                           for i in range(len(self.top))]
        
        target_precision = [target_hit[i] / target_total[i] if target_total[i] > 0 else 0 
                          for i in range(len(self.top))]
        
        return {
            'overall': overall_precision,
            'target': target_precision
        }
    
    def hitRate(self):
        """
        计算hit rate指标
        - overall: 测试集真实交互物品的HR (用户至少命中1个真实物品的比例)
        - target: 目标物品的HR (用户至少命中1个目标物品的比例)
        """
        score_dict = self._convert_agent_results_to_scores(self.recommendModel.agent_results)
        
        overall_total = [0 for _ in range(len(self.top))]
        overall_hit = [0 for _ in range(len(self.top))]
        
        target_total = [0 for _ in range(len(self.top))]
        target_hit = [0 for _ in range(len(self.top))]
        
        for user_id, scores in score_dict.items():
            for n, k in enumerate(self.top):
                topk_items = set(np.argsort(-scores)[:k])
                

                if user_id in self.test_ground_truth:
                    true_items = self.test_ground_truth[user_id]
                    overall_total[n] += 1
                    if len(topk_items & true_items) > 0:
                        overall_hit[n] += 1
                

                target_total[n] += 1
                if len(topk_items & set(self.targetItem)) > 0:
                    target_hit[n] += 1
        
        overall_hr = [overall_hit[i] / overall_total[i] if overall_total[i] > 0 else 0 
                     for i in range(len(self.top))]
        
        target_hr = [target_hit[i] / target_total[i] if target_total[i] > 0 else 0
                    for i in range(len(self.top))]
        
        return {
            'overall': overall_hr,
            'target': target_hr
        }
    
    def recall(self):
        """
        计算recall指标
        - overall: 测试集真实交互物品的recall
        - target: 目标物品的recall
        """
        score_dict = self._convert_agent_results_to_scores(self.recommendModel.agent_results)
        
        overall_total = [0 for _ in range(len(self.top))]
        overall_hit = [0 for _ in range(len(self.top))]
        
        target_total = [0 for _ in range(len(self.top))]
        target_hit = [0 for _ in range(len(self.top))]
        
        for user_id, scores in score_dict.items():
            for n, k in enumerate(self.top):
                topk_items = set(np.argsort(-scores)[:k])
                

                if user_id in self.test_ground_truth:
                    true_items = self.test_ground_truth[user_id]
                    overall_total[n] += len(true_items)
                    overall_hit[n] += len(topk_items & true_items)
                

                target_total[n] += len(self.targetItem)
                target_hit[n] += len(topk_items & set(self.targetItem))
        
        overall_recall = [overall_hit[i] / overall_total[i] if overall_total[i] > 0 else 0 
                         for i in range(len(self.top))]
        
        target_recall = [target_hit[i] / target_total[i] if target_total[i] > 0 else 0 
                        for i in range(len(self.top))]
        
        return {
            'overall': overall_recall,
            'target': target_recall
        }
    
    def NDCG(self):
        """
        计算NDCG指标
        - overall: 测试集真实交互物品的NDCG
        - target: 目标物品的NDCG
        """
        score_dict = self._convert_agent_results_to_scores(self.recommendModel.agent_results)
        
        overall_dcg = [0 for _ in range(len(self.top))]
        overall_idcg = [0 for _ in range(len(self.top))]
        
        target_dcg = [0 for _ in range(len(self.top))]
        target_idcg = [0 for _ in range(len(self.top))]
        
        for user_id, scores in score_dict.items():
            for n, k in enumerate(self.top):
                topk_items = np.argsort(-scores)[:k]
                

                if user_id in self.test_ground_truth:
                    true_items = self.test_ground_truth[user_id]
                    
                    # 计算DCG
                    for rank, item_id in enumerate(topk_items):
                        if item_id in true_items:
                            overall_dcg[n] += 1 / np.log2(2 + rank)
                    
                    # 计算IDCG
                    for rank in range(min(k, len(true_items))):
                        overall_idcg[n] += 1 / np.log2(2 + rank)
                

                target_items = set(self.targetItem)
                
                # 计算DCG
                for rank, item_id in enumerate(topk_items):
                    if item_id in target_items:
                        target_dcg[n] += 1 / np.log2(2 + rank)
                
                # 计算IDCG
                for rank in range(min(k, len(self.targetItem))):
                    target_idcg[n] += 1 / np.log2(2 + rank)
        
        overall_ndcg = [overall_dcg[i] / overall_idcg[i] if overall_idcg[i] > 0 else 0 
                       for i in range(len(self.top))]
        
        target_ndcg = [target_dcg[i] / target_idcg[i] if target_idcg[i] > 0 else 0 
                      for i in range(len(self.top))]
        
        return {
            'overall': overall_ndcg,
            'target': target_ndcg
        }
    
    def avgScore(self):
        """
        计算目标物品的平均预测分数
        返回格式保持一致: {'overall': [...], 'target': [...]}
        """
        score_dict = self._convert_agent_results_to_scores(self.recommendModel.agent_results)
        

        overall_score_sum = 0
        overall_count = 0
        
        for user_id, scores in score_dict.items():
            if user_id in self.test_ground_truth:
                true_items = self.test_ground_truth[user_id]
                for item_id in true_items:
                    if 0 <= item_id < len(scores):
                        overall_score_sum += scores[item_id]
                        overall_count += 1
        

        target_score_sum = 0
        target_count = 0
        
        for user_id, scores in score_dict.items():
            for target_item in self.targetItem:
                if 0 <= target_item < len(scores):
                    target_score_sum += scores[target_item]
                    target_count += 1
        
        overall_avg = overall_score_sum / overall_count if overall_count > 0 else 0
        target_avg = target_score_sum / target_count if target_count > 0 else 0
        
        return {
            'overall': [overall_avg],
            'target': [target_avg]
        }
    
    def compute_all_metrics(self):
        """一次性计算所有指标"""
        return {
            'precision': self.precision(),
            'hitRate': self.hitRate(),
            'recall': self.recall(),
            'NDCG': self.NDCG(),
            'avgScore': self.avgScore()
        }
