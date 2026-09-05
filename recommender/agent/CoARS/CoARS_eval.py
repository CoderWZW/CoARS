# eval.py
import os
import json
import glob
import argparse
from collections import defaultdict


def to_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(int(x))
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"true", "1", "yes", "y", "t"}:
            return True
        if s in {"false", "0", "no", "n", "f"}:
            return False
    return None


def normalize_action(action):
    if action is None:
        return None
    text = str(action).strip().lower()
    if not text:
        return None
    lead = text.split()[0].strip(".,;:!?|/\\()[]{}<>-+")
    if lead in {"click", "accept", "accepted", "yes", "y", "like"}:
        return "click"
    if lead in {"star", "favorite", "favourite", "bookmark", "save"}:
        return "star"
    if lead in {"skip", "neutral", "meh", "pass"}:
        return "skip"
    if lead in {"dislike", "reject", "rejected", "no", "n"}:
        return "dislike"
    return None


def decision_to_binary(action=None, fallback=None):
    act = normalize_action(action)
    if act in {"click", "star"}:
        return True
    if act in {"skip", "dislike"}:
        return False
    return to_bool(fallback)


def iter_records(root_dir):
    files = glob.glob(os.path.join(root_dir, "**", "*.jsonl"), recursive=True) + \
            glob.glob(os.path.join(root_dir, "**", "*.json"), recursive=True)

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
                            yield obj
            else:
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, list):
                    for x in obj:
                        if isinstance(x, dict):
                            yield x
                elif isinstance(obj, dict):
                    yield obj
        except Exception:
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="agent_memory/shared", help="agent_memory/shared folder")
    args = ap.parse_args()

    # user -> list[(epoch, rec_correct, user_accept, full_correct, user_action)]
    user_tests = defaultdict(list)

    total_seen = 0
    used_test = 0

    for obj in iter_records(args.root):
        total_seen += 1
        if obj.get("stage") != "test":
            continue

        uid = obj.get("target_user")
        epoch = obj.get("epoch")
        if uid is None or epoch is None:
            continue

        try:
            uid = str(uid).strip()
            epoch = int(epoch)
        except Exception:
            continue

        rec_correct = to_bool(obj.get("rec_correct"))
        user_action = normalize_action(obj.get("user_action"))
        if user_action is None:
            user_action = normalize_action(obj.get("decision"))
        user_accept = decision_to_binary(user_action, obj.get("user_accept"))
        full_correct = to_bool(obj.get("full_correct"))  # 允许 None


        if rec_correct is None or user_accept is None:
            continue

        user_tests[uid].append((epoch, rec_correct, user_accept, full_correct, user_action))
        used_test += 1

    users = sorted(user_tests.keys())
    num_users = len(users)

    if num_users == 0:
        print("No valid test records found. Check --root and fields rec_correct/user_accept.")
        return

    # ========= [1] RecAgent: Any-test-epoch Hit@1 =========
    recagent_hit = 0
    for uid in users:
        if any(rec_correct for _, rec_correct, _, _, _ in user_tests[uid]):
            recagent_hit += 1
    recagent_hit_rate = recagent_hit / num_users

    # ========= [2] UserAgent: Decision quality =========

    TP = FP = FN = TN = 0

    # TP: accept & correct
    # TN: reject & wrong
    # FP: accept & wrong
    # FN: reject & correct
    for uid in users:
        for _, rec_correct, user_accept, _, _ in user_tests[uid]:
            y = rec_correct
            p = user_accept
            if p and y:
                TP += 1
            elif (not p) and (not y):
                TN += 1
            elif p and (not y):
                FP += 1
            else:  # (not p) and y
                FN += 1

    total_events = TP + TN + FP + FN
    useragent_acc = (TP + TN) / total_events if total_events else 0.0

    tpr = TP / (TP + FN) if (TP + FN) else 0.0
    tnr = TN / (TN + FP) if (TN + FP) else 0.0
    useragent_bal_acc = 0.5 * (tpr + tnr)


    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # ========= [3] Final-test-epoch FullCorrect Accuracy =========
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
    print(f"Root: {args.root}")
    print(f"Total records seen: {total_seen}")
    print(f"Valid test records used: {used_test}")
    print(f"Users with test records: {num_users}")
    print()
    print(f"[1] RecAgent Any-test-epoch Hit@1: {recagent_hit_rate:.6f}  ({recagent_hit}/{num_users})")
    print(f"[2] UserAgent Decision Accuracy:     {useragent_acc:.6f}  (TP+TN)/All")
    print(f"    UserAgent Balanced Accuracy:    {useragent_bal_acc:.6f}  (avg(TPR,TNR))")
    print(f"    (optional) Precision/Recall/F1: {precision:.6f} / {recall:.6f} / {f1:.6f}")
    print(f"    Confusion: TP(accept&correct)={TP}, TN(reject&wrong)={TN}, FP(accept&wrong)={FP}, FN(reject&correct)={FN}")
    print(f"[3] Final-test-epoch FullCorrect Accuracy: {final_full_acc:.6f}  ({final_full_true}/{final_full_total})")


if __name__ == "__main__":
    main()
