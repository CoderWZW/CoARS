# eval.py
import os
import json
import glob
import re
import argparse
from collections import defaultdict


def to_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        try:
            return bool(int(x))
        except Exception:
            return None
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"true", "1", "yes", "y", "t"}:
            return True
        if s in {"false", "0", "no", "n", "f"}:
            return False
    return None


def load_user_records(files):
    """
    读取方式完全对齐你给的版本：
    - 支持 .jsonl (逐行 dict)
    - 支持 .json  (dict 或 list[dict])
    返回 list[dict]（不在这里做过滤/解析，交给 main）
    """
    out = []
    for fp in sorted(files):
        try:
            if fp.endswith(".jsonl"):
                with open(fp, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            out.append(obj)
            else:
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                records = obj if isinstance(obj, list) else [obj] if isinstance(obj, dict) else []
                for r in records:
                    if isinstance(r, dict):
                        out.append(r)
        except Exception:
            continue
    return out


def build_uid_to_files(mem_root: str):
    """兼容子目录是 uid / user_12 / 或 flat 的 1.jsonl（读取方式对齐你给的）"""
    uid2files = {}

    # flat
    for fp in glob.glob(os.path.join(mem_root, "*.jsonl")) + glob.glob(os.path.join(mem_root, "*.json")):
        base = os.path.basename(fp)
        m = re.match(r"(\d+)\.(jsonl|json)$", base)
        if m:
            uid2files.setdefault(str(int(m.group(1))), []).append(fp)

    # subdirs
    for d in glob.glob(os.path.join(mem_root, "*")):
        if not os.path.isdir(d):
            continue
        files = glob.glob(os.path.join(d, "*.jsonl")) + glob.glob(os.path.join(d, "*.json"))
        if not files:
            continue
        name = os.path.basename(d)
        if name.isdigit():
            uid = str(int(name))
        else:
            m = re.search(r"(\d+)", name)
            if not m:
                continue
            uid = str(int(m.group(1)))
        uid2files.setdefault(uid, []).extend(files)

    return uid2files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem_root", default="agent_memory/shared", help="shared memory folder")
    args = ap.parse_args()

    uid2files = build_uid_to_files(args.mem_root)

    # uid -> list[(epoch:int, rec_correct:bool, user_accept:bool, full_correct:bool|None)]
    user_tests = defaultdict(list)

    total_seen = 0
    used_test = 0
    skipped_not_test = 0
    skipped_missing_fields = 0
    skipped_bad_types = 0

    for uid, files in uid2files.items():
        records = load_user_records(files)
        if not records:
            continue

        for obj in records:
            total_seen += 1

            if obj.get("stage") != "test":
                skipped_not_test += 1
                continue

            target_uid = obj.get("target_user")
            epoch = obj.get("epoch")


            if target_uid is None or epoch is None:
                skipped_missing_fields += 1
                continue

            try:
                target_uid = str(target_uid).strip()
                epoch = int(epoch)
            except Exception:
                skipped_bad_types += 1
                continue

            rec_correct = to_bool(obj.get("rec_correct"))
            user_accept = to_bool(obj.get("user_accept"))
            full_correct = to_bool(obj.get("full_correct"))  # allow None / missing


            if rec_correct is None or user_accept is None:
                skipped_missing_fields += 1
                continue

            user_tests[target_uid].append((epoch, rec_correct, user_accept, full_correct))
            used_test += 1

    users = sorted(user_tests.keys())
    num_users = len(users)

    if num_users == 0:
        print("No valid test records found.")
        print("Check --mem_root and required fields: stage=test, target_user, epoch, rec_correct, user_accept.")
        return

    # ========= [1] RecAgent: Any-test-epoch Hit@1 (user-level) =========
    recagent_hit = 0
    for uid in users:
        if any(rec_correct for _, rec_correct, _, _ in user_tests[uid]):
            recagent_hit += 1
    recagent_hit_rate = recagent_hit / num_users

    # ========= [2] UserAgent: Decision quality (event-level) =========
    # TP: accept & correct
    # TN: reject & wrong
    # FP: accept & wrong
    # FN: reject & correct
    TP = TN = FP = FN = 0
    for uid in users:
        for _, rec_correct, user_accept, _ in user_tests[uid]:
            y = rec_correct
            p = user_accept
            if p and y:
                TP += 1
            elif (not p) and (not y):
                TN += 1
            elif p and (not y):
                FP += 1
            else:
                FN += 1

    total_events = TP + TN + FP + FN
    useragent_acc = (TP + TN) / total_events if total_events else 0.0
    tpr = TP / (TP + FN) if (TP + FN) else 0.0
    tnr = TN / (TN + FP) if (TN + FP) else 0.0
    useragent_bal_acc = 0.5 * (tpr + tnr)
    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # ========= [3] Final-test-epoch FullCorrect Accuracy (user-level) =========
    final_full_true = 0
    final_full_total = 0
    for uid in users:
        rows = user_tests[uid]
        rows.sort(key=lambda x: x[0])
        max_epoch = rows[-1][0]


        last_row = None
        for r in rows:
            if r[0] == max_epoch:
                last_row = r

        if last_row is None:
            continue

        full_correct = last_row[3]
        if full_correct is None:
            continue

        final_full_total += 1
        if full_correct:
            final_full_true += 1

    final_full_acc = final_full_true / final_full_total if final_full_total else 0.0

    # ========= 输出 =========
    print(f"Mem root: {args.mem_root}")
    print(f"Total records seen (all files): {total_seen}")
    print(f"Skipped (stage!=test): {skipped_not_test}")
    print(f"Skipped (missing/invalid required fields): {skipped_missing_fields}")
    print(f"Skipped (bad uid/epoch parse): {skipped_bad_types}")
    print(f"Valid test records used: {used_test}")
    print(f"Users with valid test records: {num_users}")
    print()
    print(f"[1] RecAgent Any-test-epoch Hit@1: {recagent_hit_rate:.6f}  ({recagent_hit}/{num_users})")
    print(f"[2] UserAgent Decision Accuracy:     {useragent_acc:.6f}  (TP+TN)/AllEvents")
    print(f"    UserAgent Balanced Accuracy:    {useragent_bal_acc:.6f}  (avg(TPR,TNR))")
    print(f"    (optional) Precision/Recall/F1: {precision:.6f} / {recall:.6f} / {f1:.6f}")
    print(f"    Confusion: TP={TP}, TN={TN}, FP={FP}, FN={FN}  (events={total_events})")
    print(f"[3] Final-test-epoch FullCorrect Accuracy: {final_full_acc:.6f}  ({final_full_true}/{final_full_total})")


if __name__ == "__main__":
    main()