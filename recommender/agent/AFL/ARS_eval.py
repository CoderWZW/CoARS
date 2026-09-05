# eval.py
import os
import json
import glob
import re
import argparse
import pandas as pd


def norm_title(x) -> str:
    if x is None:
        return ""
    x = str(x).strip().lower()
    return " ".join(x.split())


def is_int_like(x) -> bool:
    try:
        int(str(x).strip())
        return True
    except Exception:
        return False


def is_asin_like(x) -> bool:
    """Amazon ASIN typically 10 chars, letters+digits."""
    if x is None:
        return False
    s = str(x).strip().upper()
    return bool(re.fullmatch(r"[A-Z0-9]{10}", s))


def load_user_records(files):
    """返回 list of (epoch:int, rec_item:any)"""
    out = []
    for fp in sorted(set(files)):
        try:
            if fp.endswith(".jsonl"):
                with open(fp, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            continue
                        ep = obj.get("epoch")
                        rec = obj.get("rec_item")
                        if ep is None or rec is None:
                            continue
                        out.append((int(ep), rec))
            else:
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                records = obj if isinstance(obj, list) else [obj] if isinstance(obj, dict) else []
                for r in records:
                    if not isinstance(r, dict):
                        continue
                    ep = r.get("epoch")
                    rec = r.get("rec_item")
                    if ep is None or rec is None:
                        continue
                    out.append((int(ep), rec))
        except Exception:
            continue
    return out


def build_uid_to_files(mem_root: str):
    """
    兼容：
    - flat: <uid>.jsonl / <uid>.json   （uid 可以是纯数字，也可以是长字符串）
    - subdirs: <uid>/xxx.jsonl 或 user_12/xxx.jsonl 等
    """
    uid2files = {}

    ignore_stems = {
        "meta", "metrics", "summary", "readme", "config", "args",
        "eval", "results", "result", "log", "logs"
    }

    # flat
    for fp in glob.glob(os.path.join(mem_root, "*.jsonl")) + glob.glob(os.path.join(mem_root, "*.json")):
        base = os.path.basename(fp)
        m = re.match(r"(.+)\.(jsonl|json)$", base)
        if not m:
            continue
        stem = m.group(1).strip()
        if not stem or stem.lower() in ignore_stems:
            continue
        uid = stem
        uid2files.setdefault(uid, []).append(fp)

    # subdirs
    for d in glob.glob(os.path.join(mem_root, "*")):
        if not os.path.isdir(d):
            continue
        files = glob.glob(os.path.join(d, "*.jsonl")) + glob.glob(os.path.join(d, "*.json"))
        if not files:
            continue

        name = os.path.basename(d).strip()
        if not name:
            continue


        uid = name


        m = re.fullmatch(r"(\d+)", name)
        if m:
            uid = str(int(m.group(1)))

        uid2files.setdefault(uid, []).extend(files)

    return uid2files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="prior_csv/SASRec.csv")
    ap.add_argument("--mem_root", default="agent_memory/user")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    gt_title, gt_raw = {}, {}
    for _, r in df.iterrows():
        uid = str(r.get("user_id", "")).strip()
        if not uid:
            continue
        gt_title[uid] = norm_title(r.get("real", ""))
        gt_raw[uid] = r.get("real_raw_item", None)

    uid2files = build_uid_to_files(args.mem_root)

    TP = TN = FP = FN = 0
    users_used = 0
    total_events = 0

    # final epoch hit@1
    final_hit = 0
    final_total = 0

    # first epoch hit@1
    first_hit = 0
    first_total = 0

    # any epoch hit@1
    any_hit = 0
    any_total = 0

    for uid, files in uid2files.items():
        if uid not in gt_title:
            continue

        records = load_user_records(files)
        if not records:
            continue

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
            continue

        def label_correct(rec_item):
            raw_gt = gt_raw.get(uid, None)


            if raw_gt is not None and is_int_like(raw_gt) and is_int_like(rec_item):
                return int(str(rec_item).strip()) == int(str(raw_gt).strip())


            if raw_gt is not None and is_asin_like(raw_gt) and is_asin_like(rec_item):
                return str(rec_item).strip().upper() == str(raw_gt).strip().upper()


            return norm_title(rec_item) == gt_title[uid]

        # ========= user-level first epoch hit@1 =========
        if first_rec_at_min is not None:
            first_total += 1
            if label_correct(first_rec_at_min):
                first_hit += 1

        # ========= user-level any epoch hit@1 =========
        any_total += 1
        if any(label_correct(rec) for _, rec in records):
            any_hit += 1


        y = label_correct(last_rec_at_max)
        total_events += 1
        if y:
            TP += 1
        else:
            FP += 1

        # ========= user-level final epoch hit@1 =========
        final_total += 1
        if y:
            final_hit += 1


        for ep, rec in records:
            if ep == max_epoch:
                continue
            y2 = label_correct(rec)
            total_events += 1
            if not y2:
                TN += 1
            else:
                FN += 1

        users_used += 1

    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) else 0.0

    final_acc = final_hit / final_total if final_total else 0.0
    first_acc = first_hit / first_total if first_total else 0.0
    any_acc = any_hit / any_total if any_total else 0.0

    print(f"Users used: {users_used}")
    print(f"Total events (accept/reject decisions): {total_events}")
    print(f"TP={TP}, TN={TN}, FP={FP}, FN={FN}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall:    {recall:.6f}")
    print(f"F1:        {f1:.6f}")
    print(f"Accuracy:  {acc:.6f}")
    print(f"Final-epoch user accuracy (hit@1) : {final_acc:.6f}  ({final_hit}/{final_total})")
    print(f"First-epoch user accuracy (hit@1) RecPerformance: {first_acc:.6f}  ({first_hit}/{first_total})")
    print(f"Any-epoch user hit rate (hit@1) RecAgent:    {any_acc:.6f}  ({any_hit}/{any_total})")


if __name__ == "__main__":
    main()