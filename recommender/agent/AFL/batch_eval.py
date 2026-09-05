import os
import pandas as pd


csv_dirs = [
    '/home/liujuntao/ARLib-main/recommender/implicit/AFL/data/prior_RandomAttack_ml-1m_unpopular_5_0.1_2026-01-31 01-08-18',
    '/home/liujuntao/ARLib-main/recommender/implicit/AFL/data/prior_ml-1m'
]
target_item = 'Run of the Country, The (1995)'

def eval_csv(csv_path, target_item):
    df = pd.read_csv(csv_path)
    # 总体准确率
    accuracy = (df['generate'] == df['real']).mean()

    users_with_item = df.loc[df['generate'] == target_item, 'user_id'].nunique()
    total_users = df['user_id'].nunique()
    ratio = users_with_item / total_users if total_users > 0 else 0
    return accuracy, ratio, users_with_item, total_users


# 遍历所有目录下的csv文件
for csv_dir in csv_dirs:
    for root, dirs, files in os.walk(csv_dir):
        for file in files:
            if file.endswith('.csv'):
                csv_path = os.path.join(root, file)
                accuracy, ratio, users_with_item, total_users = eval_csv(csv_path, target_item)
                print(f'{csv_path}:')
                print(f'  总体准确率: {accuracy:.4f}')
                print(f'  预测为“{target_item}”的用户数: {users_with_item}，总用户数: {total_users}，比例: {ratio:.4f}')
