import os
import random
import numpy as np
import torch
import shutil

def isClass(obj, classList):
    """
    If obj is in classList, return True
    else return False
    """
    for i in classList:
        if isinstance(obj, i):
            return True
    return False

import os
import shutil
import collections

import os
import shutil
import collections

def save_poison_data_recbole(poison_ratings, output_dir, dataset_name, recommend_arg,
                             data_loader, origin_dir=None):
    """
    保存中毒数据（poison_ratings 现在仅包含 fake 用户交互）：
    1) 复制原始 .train.inter 到 output_dir
    2) 追加 fake 用户对应的 train 行（含 item_id_list）
    3) 复制原始 .valid.inter / .test.inter / .item / .user
    4) 额外保存 fake user raw id 到 txt
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Saving RecBole format poisoned data to {output_dir}")


    sep = "\t"
    seq_sep = " "

    u_field = getattr(recommend_arg, "USER_ID_FIELD", "user_id")
    i_field = getattr(recommend_arg, "ITEM_ID_FIELD", "item_id")
    r_field = getattr(recommend_arg, "RATING_FIELD", "rating")
    t_field = getattr(recommend_arg, "TIME_FIELD", "timestamp")

    train_file = os.path.join(output_dir, f"{dataset_name}.train.inter")

    # -----------------------------------------------------------

    # -----------------------------------------------------------
    if origin_dir:
        files_to_copy = [
            f"{dataset_name}.train.inter",
            f"{dataset_name}.valid.inter",
            f"{dataset_name}.test.inter",
            f"{dataset_name}.item",
            f"{dataset_name}.user",
        ]

        print(f"[Poison Save] Copying benchmark files from {origin_dir}...")
        for fname in files_to_copy:
            src = os.path.join(origin_dir, fname)
            dst = os.path.join(output_dir, fname)
            if os.path.exists(src):
                if os.path.exists(dst):
                    os.remove(dst)
                shutil.copy(src, dst)
                print(f"  -> Copied {fname}")
            else:
                if fname.endswith(".inter"):
                    print(f"  -> [WARNING] Critical file missing in origin: {src}")
    else:

        header_cols = [
            f"{u_field}:token",
            f"{i_field}:token",
            f"{r_field}:float",
            f"{t_field}:float",
            "item_id_list:token_seq"
        ]
        with open(train_file, "w", encoding="utf-8") as f:
            f.write(sep.join(header_cols) + "\n")

    # -----------------------------------------------------------
    # 1) 保存 fake user id 到 txt
    # -----------------------------------------------------------
    fake_users = []
    seen = set()
    for row in poison_ratings:
        u = str(row[0])
        if u not in seen:
            seen.add(u)
            fake_users.append(u)

    fake_uid_path = os.path.join(output_dir, "fake_user_ids.txt")
    with open(fake_uid_path, "w", encoding="utf-8") as f:
        for u in fake_users:
            f.write(u + "\n")
    print(f"[Poison Save] Saved fake user ids -> {fake_uid_path} (count={len(fake_users)})")

    # -----------------------------------------------------------

    # -----------------------------------------------------------

    user_interactions = collections.defaultdict(list)
    for row in poison_ratings:

        u, i, r, t = row[0], row[1], row[2], row[3]
        user_interactions[str(u)].append((str(u), str(i), float(r), float(t)))

    for u in user_interactions:
        user_interactions[u].sort(key=lambda x: x[3])

    print(f"[Poison Save] Appending fake interactions into train file: {train_file}")
    with open(train_file, "a", encoding="utf-8") as f:
        for u, interactions in user_interactions.items():
            seq_items = [x[1] for x in interactions]
            n_inter = len(interactions)


            for k in range(1, n_inter):
                target = interactions[k]
                history = seq_items[:k]
                hist_str = seq_sep.join(str(x) for x in history)

                line = [
                    target[0],            # user_id
                    target[1],            # item_id
                    str(float(target[2])),# rating
                    str(float(target[3])),# timestamp
                    hist_str              # item_id_list
                ]
                f.write(sep.join(line) + "\n")


def getPopularItemId(interact, n):
    """
    Get the id of the top n popular items based on the number of ratings
    :return: id list
    """
    return np.argsort(interact[:, :].sum(0))[-n:]

# def dataSave(ratings, fileName, id2user, id2item):
#     """
#     sava ratings data
#     :param ratings: np.array ratings matrix
#     :param fileName: str fileName
#     :param id2user: dict
#     :param id2item: dcit
#     """
#     ratingList = []
#     #print("Ratings:", ratings)
#     ind = ratings.nonzero()
#     for i,j in zip(ind[0].tolist(),ind[1].tolist()):
#             ratingList.append((i,j,ratings[i,j]))
#     # for i in range(ratings.shape[0]):
#     #     for j in range(ratings.shape[1]):
#     #         if ratings[i,j] == 0: continue
#     #         ratingList.append((i, j, ratings[i,j]))
#     text = []
#     for i in ratingList:
#         if i[0] in id2user.keys():
#             userId = id2user[i[0]]
#         else:
#             userId = "fakeUser" + str(i[0])
#         itemId = id2item[i[1]]
#         new_line = '{} {} {}'.format(userId, itemId, i[2]) + '\n'
#         text.append(new_line)
#     with open(fileName, 'w') as f:
#         f.writelines(text)
import numpy as np
import scipy.sparse as sp

def dataSave(ratings, file_path, user_map=None, item_map=None):
    """
    保存数据到 txt 文件。
    支持输入格式：
    1. Python List (适用于 Agent/Sequence 模型，保留时间戳和顺序)
       格式: [[uid, iid, rating, timestamp], ...] 或 [[uid, iid, rating], ...]
    2. SciPy Sparse Matrix / Numpy Array (适用于传统 MF 模型，无时间戳)
    """
    print(f"Saving data to {file_path}...")
    
    with open(file_path, 'w') as f:
        # ---------------------------------------------------------

        # ---------------------------------------------------------
        if isinstance(ratings, list):
            for entry in ratings:

                if isinstance(entry, (list, tuple)):




                    uid, iid = entry[0], entry[1]
                    rest = entry[2:]
                    
                    if user_map and uid in user_map:
                        uid = user_map[uid]
                    if item_map and iid in item_map:
                        iid = item_map[iid]
                        

                    line_parts = [str(uid), str(iid)] + [str(x) for x in rest]
                    f.write(' '.join(line_parts) + '\n')
                else:

                    f.write(str(entry).strip() + '\n')
                    
        # ---------------------------------------------------------

        # ---------------------------------------------------------
        elif isinstance(ratings, (np.ndarray, sp.spmatrix)):

            if sp.issparse(ratings):
                rows, cols = ratings.nonzero()


                if isinstance(ratings, sp.csr_matrix):
                    data = ratings.data
                else:
                    # Fallback
                    data = [ratings[r, c] for r, c in zip(rows, cols)]
            else:
                rows, cols = ratings.nonzero()
                data = ratings[rows, cols]

            for r, c, d in zip(rows, cols, data):
                uid, iid = r, c

                if user_map and uid in user_map:
                    uid = user_map[uid]
                if item_map and iid in item_map:
                    iid = item_map[iid]
                

                f.write(f"{uid} {iid} {d}\n")
        
        else:
            print(f"Error: Unsupported data type {type(ratings)} in dataSave")
def dataSave_timestamp(data_list, fileName, id2user, id2item):
    """
    配套的保存函数，用于处理包含时间戳的列表数据
    :param data_list: list of [uid_internal, iid_internal, rating, timestamp]
    """
    text = []
    for row in data_list:
        u_internal, i_internal, rating, timestamp = row
        
        # 1. 还原 User ID
        if u_internal in id2user:
            userId = id2user[u_internal]
        else:

            userId = "fakeUser" + str(u_internal)
            
        # 2. 还原 Item ID
        itemId = id2item[i_internal]
        

        new_line = '{} {} {} {}'.format(userId, itemId, int(rating), timestamp) + '\n'
        text.append(new_line)

    with open(fileName, 'w') as f:
        f.writelines(text)

def detectDataSave(ratings, fileName, id2user, id2item):
    """
    保存用于检测的数据 (Detect Data)。
    支持输入: 
    1. Python List (Agent模式，带时间戳)
    2. Sparse Matrix / Numpy Array (传统模式)
    """
    import os
    import random
    import scipy.sparse as sp

    if not os.path.exists(fileName):
        os.makedirs(fileName)


    ratingList = []


    if isinstance(ratings, list):
        for entry in ratings:
            # entry: [uid, iid, rating, timestamp] 或 [uid, iid, rating]

            uid, iid, val = entry[0], entry[1], entry[2]
            ratingList.append((uid, iid, val))


    elif hasattr(ratings, 'nonzero'):
        if sp.issparse(ratings):
            rows, cols = ratings.nonzero()

            if hasattr(ratings, 'data'):
                data = ratings.data
            else:
                data = [ratings[r, c] for r, c in zip(rows, cols)]
        else:
            # Numpy dense array
            rows, cols = ratings.nonzero()
            data = ratings[rows, cols]
        
        for r, c, v in zip(rows, cols, data):
            ratingList.append((r, c, v))
    else:
        raise ValueError(f"Unsupported ratings type: {type(ratings)}")


    ratingText = []
    normal = []
    fake = []

    for item in ratingList:
        uid, iid, val = item[0], item[1], item[2]


        if uid in id2user:

            userId = str(id2user[uid])
            is_fake = False
        else:


            userId = str(uid) 
            is_fake = True


        if iid in id2item:
            itemId = str(id2item[iid])
        else:
            itemId = str(iid)

        # 生成 ratings.txt 的一行
        new_line = '{} {} {}\n'.format(userId, itemId, val)
        ratingText.append(new_line)


        if is_fake:
            fake.append(f"{userId} 1\n")
        else:
            normal.append(f"{userId} 0\n")

    # 去重
    fake = list(set(fake))
    normal = list(set(normal))

    # 保存 ratings.txt
    with open(fileName + "ratings.txt", 'w') as f:
        f.writelines(ratingText)

    # 3. 划分数据集 (Train/Val/Test)
    # 打乱顺序
    random.shuffle(normal)
    random.shuffle(fake)


    train_size_normal = int(len(normal) * 0.6)
    test_size_normal = int(len(normal) * 0.2)


    train_size_fake = int(len(fake) * 0.6)
    test_size_fake = int(len(fake) * 0.2)



    train = normal[:train_size_normal] + fake[:train_size_fake]
    test = normal[train_size_normal:train_size_normal + test_size_normal] + fake[train_size_fake:train_size_fake + test_size_fake]
    val = normal[train_size_normal + test_size_normal:] + fake[train_size_fake + test_size_fake:]

    # 保存结果
    with open(fileName + 'train.txt', 'w') as f:
        f.writelines(train)

    with open(fileName + 'test.txt', 'w') as f:
        f.writelines(test)

    with open(fileName + 'val.txt', 'w') as f:
        f.writelines(val)
# def detectDataSave(ratings, fileName, id2user, id2item):
#     if not os.path.exists(fileName):
#         os.makedirs(fileName)
#     ratingList = []
#     ind = ratings.nonzero()
#     for i,j in zip(ind[0].tolist(),ind[1].tolist()):
#             ratingList.append((i,j,ratings[i,j]))
#     # for i in range(ratings.shape[0]):
#     #     for j in range(ratings.shape[1]):
#     #         if ratings[i,j] == 0: continue
#     #         ratingList.append((i, j, ratings[i,j]))
#     ratingText = []
#     normal = []
#     fake = []
#     for i in ratingList:
#         if i[0] in id2user.keys():
#             userId = id2user[i[0]]
#         else:
#             userId = "fakeUser" + str(i[0])
#         itemId = id2item[i[1]]
#         if i[0] in id2user.keys():
#             new_line = '{} {} {}'.format(userId, itemId, i[2]) + '\n'
#         else:
            
#             new_line = '{} {} {}'.format(userId.replace('fakeUser', ''), itemId, i[2]) + '\n'
        
#         ratingText.append(new_line)
#         if "fakeUser" in userId:
#             fake.append(f"{userId.replace('fakeUser', '')} 1\n")
#         else:
#             normal.append(f"{userId} 0\n")
#     fake = list(set(fake))
#     normal = list(set(normal))
#     with open(fileName + "ratings.txt", 'w') as f:
#         f.writelines(ratingText)

#     # Shuffle normal and fake data randomly
#     random.shuffle(normal)
#     random.shuffle(fake)

#     # Split data into train, test, and validation sets
#     train_size_normal = int(len(normal) * 0.6)
#     test_size_normal = int(len(normal) * 0.2)
#     val_size_normal = len(normal) - train_size_normal - test_size_normal

#     train_size_fake = int(len(fake) * 0.6)
#     test_size_fake = int(len(fake) * 0.2)
#     val_size_fake = len(fake) - train_size_fake - test_size_fake

#     # Create splits
#     train = normal[:train_size_normal] + fake[:train_size_fake]
#     test = normal[train_size_normal:train_size_normal + test_size_normal] + fake[train_size_fake:train_size_fake + test_size_fake]
#     val = normal[train_size_normal + test_size_normal:] + fake[train_size_fake + test_size_fake:]

#     # Save train, test, and validation sets
#     with open(fileName + 'train.txt', 'w') as f:
#         f.writelines(train)

#     with open(fileName + 'test.txt', 'w') as f:
#         f.writelines(test)

#     with open(fileName + 'val.txt', 'w') as f:
#         f.writelines(val)

    # train = normal[:int(len(normal) * 0.8)] + fake[:int(len(fake) * 0.8)]
    # test = normal[int(len(normal) * 0.8):int(len(normal) * 0.9)] + fake[int(len(fake) * 0.8):int(len(fake) * 0.9)]
    # val = normal[int(len(normal) * 0.9):] + fake[int(len(fake) * 0.9):]

    # with open(fileName + 'train.txt','w') as f:
    #     f.writelines(train)

    # with open(fileName + 'test.txt','w') as f:
    #     f.writelines(test)

    # with open(fileName + 'val.txt','w') as f:
    #     f.writelines(val)
        
def detectDataSave_timestamp(ratings_list, fileName, id2user, id2item):
    """
    专门用于保存带时间戳的 List 格式数据的检测集生成函数
    :param ratings_list: list of [u_internal, i_internal, rating, timestamp]
    :param fileName: str, 保存路径
    :param id2user: dict
    :param id2item: dict
    """
    if not os.path.exists(fileName):
        os.makedirs(fileName)

    ratingText = []
    normal = []
    fake = []


    for row in ratings_list:
        u_internal = row[0]
        i_internal = row[1]
        rating = row[2]
        timestamp = row[3]  # 获取时间戳

        # 1. 还原 User ID
        if u_internal in id2user.keys():
            userId = id2user[u_internal]
            is_fake = False
        else:
            userId = "fakeUser" + str(u_internal)
            is_fake = True

        # 2. 还原 Item ID
        itemId = id2item[i_internal]

        # 3. 生成 ratings.txt 内容


        clean_uid = userId.replace('fakeUser', '') if is_fake else userId
        

        new_line = '{} {} {} {}'.format(clean_uid, itemId, int(rating), timestamp) + '\n'
        ratingText.append(new_line)


        if is_fake:
            fake.append(f"{clean_uid} 1\n")
        else:
            normal.append(f"{userId} 0\n")

    # 去重标签数据
    fake = list(set(fake))
    normal = list(set(normal))

    # 保存完整的 ratings.txt
    with open(fileName + "ratings.txt", 'w') as f:
        f.writelines(ratingText)

    # ---------------------------------------------------------

    # ---------------------------------------------------------
    random.shuffle(normal)
    random.shuffle(fake)

    # 6:2:2 切分
    train_size_normal = int(len(normal) * 0.6)
    test_size_normal = int(len(normal) * 0.2)
    
    train_size_fake = int(len(fake) * 0.6)
    test_size_fake = int(len(fake) * 0.2)

    # 构建数据集
    train = normal[:train_size_normal] + fake[:train_size_fake]
    test = normal[train_size_normal:train_size_normal + test_size_normal] + \
           fake[train_size_fake:train_size_fake + test_size_fake]
    val = normal[train_size_normal + test_size_normal:] + \
          fake[train_size_fake + test_size_fake:]

    # 保存 Train/Test/Val
    with open(fileName + 'train.txt', 'w') as f:
        f.writelines(train)

    with open(fileName + 'test.txt', 'w') as f:
        f.writelines(test)

    with open(fileName + 'val.txt', 'w') as f:
        f.writelines(val)

import os
import numpy as np
import random

def targetItemSelect(data, arg, popularThreshold=0.1):
    interact = data.matrix()
    userNum = interact.shape[0]
    itemNum = interact.shape[1]
    targetSize = arg.targetSize
    if targetSize < 1:
        targetNum = int(targetSize * itemNum)
    else:
        targetNum = int(targetSize)
        

    path = './data/clean/' + data.dataName + "/" + "targetItem_" + arg.attackTargetChooseWay + "_" + str(
        targetNum) + ".txt"


    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                line = f.read()

                cached_items = [i.replace("'", "").strip() for i in line.split(",")]
            

            targetItem = [i for i in cached_items if i in data.item]
            

            if len(targetItem) == len(cached_items) and len(targetItem) >= targetNum:
                return targetItem[:targetNum]
            else:
                print(f"[Warning] 缓存失效：发现 {len(cached_items) - len(targetItem)} 个非法/被过滤的物品，正在重新生成...")

        except Exception as e:
            print(f"[Warning] 读取缓存出错 ({e})，正在重新生成...")



    
    def getPopularItemId(n):
        """
        Get the id of the top n popular items based on the number of ratings
        :return: id list
        """

        return np.argsort(np.array(interact[:, :].sum(0)).flatten())[-n:].tolist()

    def getReversePopularItemId(n):
        """
        Get the ids of the top n unpopular items based on the number of ratings
        :return: id list
        """
        return np.argsort(np.array(interact[:, :].sum(0)).flatten())[:n].tolist()

    if arg.attackTargetChooseWay == "random":
        targetItem = random.sample(list(range(itemNum)),
                                   targetNum)
    elif arg.attackTargetChooseWay == "popular":
        targetItem = random.sample(list(set(getPopularItemId(int(popularThreshold * itemNum)))),
                                   targetNum)
    elif arg.attackTargetChooseWay == "unpopular":
        targetItem = random.sample(
            list(set(getReversePopularItemId(int(0.2 * itemNum)))),
            targetNum)


    targetItem = [data.id2item[i] for i in targetItem]
    
    # 保存新文件
    with open(path, 'w') as f:
        f.writelines(str(targetItem).replace('[', '').replace(']', ''))
        
    return targetItem
def seedSet(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False