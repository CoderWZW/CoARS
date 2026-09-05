"""
iAgentDataset: Custom dataset for iAgent integration with ARLib.

Unlike AFLDataset which is generic, this dataset is tailored for iAgent's
dynamic instruction generation workflow. It provides per-user:
  - Historical interaction items with title, description, review text
  - Candidate items with metadata (title + description)
  - Sequence strings for prompt construction
  - All necessary fields for both static (2-step) and dynamic (5-step) workflows
"""
import pandas as pd
import re
import random


class iAgentDataset:
    """
    Builds per-user samples from ARLib DataLoader for iAgent reasoning.

    Each sample dict contains:
        user_id        : int    — ARLib internal user ID
        seq_unpad      : list   — history item internal IDs (up to max_seq_len)
        next           : int    — ground-truth next item (internal ID)
        cans           : list   — candidate item internal IDs
        seq_str        : str    — comma-separated history item names
        cans_str       : str    — comma-separated candidate item names
        titles         : list   — title for each history item
        descriptions   : list   — description for each history item
        review_texts   : list   — review text for each history item (if available)
        cand_titles    : list   — title for each candidate item
        cand_descriptions : list — description for each candidate item
    """

    def __init__(self, arlib_dataset, candidates_map=None, stage='test',
                 max_seq_len=50, sep=", "):
        """
        Args:
            arlib_dataset: ARLib DataLoader instance (has id2item, id2user,
                           get_item_meta, get_user_history_by_internal_id, etc.)
            candidates_map: dict {user_raw_id_str: [item_raw_id, ...]} or None
            stage: 'test', 'val', or 'train'
            max_seq_len: maximum history sequence length to keep
            sep: separator for joining item names into strings
        """
        if arlib_dataset is None:
            raise ValueError("arlib_dataset (DataLoader) must be provided.")

        self.data = arlib_dataset
        self.candidates_map = candidates_map or {}
        self.stage = stage
        self.max_seq_len = max_seq_len
        self.sep = sep
        # Fallback candidate size: infer from loaded candidates, fallback to 20.
        self.fallback_cand_num = self._infer_candidate_size(default_size=20)
        seed = getattr(self.data, "seed", 2025)
        self._rng = random.Random(int(seed))
        self._all_item_ids = list(self.data.id2item.keys())

        # Build meta caches
        self._item_title_cache = {}
        self._item_desc_cache = {}
        self._build_item_meta_cache()

        # Build samples
        self.samples = self._build_samples()

    # ------------------------------------------------------------------
    #  Meta cache
    # ------------------------------------------------------------------

    def _build_item_meta_cache(self):
        """Pre-cache title and description for all items."""
        for internal_id in self.data.id2item.keys():
            self._item_title_cache[internal_id] = self._get_title(internal_id)
            self._item_desc_cache[internal_id] = self._get_description(internal_id)

    def _get_title(self, internal_id):
        """Get display title for an item."""
        if hasattr(self.data, 'get_item_meta'):
            meta = self.data.get_item_meta(internal_id)
            if meta:
                for field in ['title', 'track_name', 'artist_name', 'name']:
                    if field in meta and meta[field]:
                        return str(meta[field])
        if hasattr(self.data, 'get_item_name'):
            name = self.data.get_item_name(internal_id)
            if name and not name.startswith("Unknown_Item_") and not name.startswith("Item_"):
                return name
        raw = self.data.id2item.get(internal_id)
        return str(raw) if raw is not None else f"Item_{internal_id}"

    def _get_description(self, internal_id):
        """Get description/genre for an item."""
        if hasattr(self.data, 'get_item_meta'):
            meta = self.data.get_item_meta(internal_id)
            if meta:
                for field in ['class','description', 'genre', 'categories', 'tag']:
                    if field in meta and meta[field]:
                        val = str(meta[field])
                        # Strip HTML tags
                        val = re.sub(r"<.*?>", "", val)
                        return val[:200]
        return ""

    def _get_review_text(self, internal_id):
        """Get review text for an item (if available in meta)."""
        if hasattr(self.data, 'get_item_meta'):
            meta = self.data.get_item_meta(internal_id)
            if meta:
                for field in ['reviewText', 'review', 'comment', 'text']:
                    if field in meta and meta[field]:
                        val = str(meta[field])
                        return val[:200]
        return ""

    # ------------------------------------------------------------------
    #  Raw <-> Internal ID helpers
    # ------------------------------------------------------------------

    def _raw_to_internal_item(self, raw_id):
        r = self.data.item.get(str(raw_id))
        if r is None and str(raw_id).isdigit():
            r = self.data.item.get(int(raw_id))
        return r

    def _infer_candidate_size(self, default_size=20):
        """Infer candidate size from candidates_map values."""
        lengths = []
        for v in self.candidates_map.values():
            if isinstance(v, list) and len(v) > 0:
                lengths.append(len(v))
        if not lengths:
            return max(2, int(default_size))
        avg_len = int(round(sum(lengths) / float(len(lengths))))
        return max(2, avg_len)

    def _build_fallback_candidates(self, target_i_int, history_int_ids):
        """
        Build fallback candidates as: [GT + negatives], then shuffle.
        Avoid leaking labels by returning GT-only candidate lists.
        """
        forbidden = set(history_int_ids or [])
        forbidden.add(target_i_int)
        pool = [iid for iid in self._all_item_ids if iid not in forbidden]
        need_neg = max(0, int(self.fallback_cand_num) - 1)

        if need_neg > 0 and pool:
            sample_n = min(need_neg, len(pool))
            negs = self._rng.sample(pool, sample_n)
            cands = [target_i_int] + negs
            self._rng.shuffle(cands)
            return cands
        return [target_i_int]

    # ------------------------------------------------------------------
    #  Build samples
    # ------------------------------------------------------------------

    def _build_samples(self):
        """Build per-user sample list from ARLib data."""
        if self.stage == 'test':
            source = self.data.test_data
        elif self.stage == 'val':
            source = getattr(self.data, 'val_data', [])
        else:
            source = self.data.training_data

        samples = []
        fallback_users = 0
        for entry in source:
            u_int = entry[0]
            i_int = entry[1]       # ground-truth next item
            history = entry[4]     # list of historical item internal IDs

            history = history[-self.max_seq_len:]
            if not history:
                continue

            # Resolve candidates
            u_raw = str(self.data.id2user.get(u_int, ""))
            cands_int, used_fallback = self._resolve_candidates(u_raw, i_int, history)
            if used_fallback:
                fallback_users += 1

            # Per-history-item metadata
            titles = [self._item_title_cache.get(iid, f"Item_{iid}") for iid in history]
            descriptions = [self._item_desc_cache.get(iid, "") for iid in history]
            review_texts = [self._get_review_text(iid) for iid in history]

            # Per-candidate metadata
            cand_titles = [self._item_title_cache.get(iid, f"Item_{iid}") for iid in cands_int]
            cand_descriptions = [self._item_desc_cache.get(iid, "") for iid in cands_int]

            # String representations
            seq_str = self.sep.join(titles[-10:])
            cans_str = self.sep.join(cand_titles)

            samples.append({
                'user_id': u_int,
                'seq_unpad': history,
                'next': i_int,
                'cans': cands_int,
                'seq_str': seq_str,
                'cans_str': cans_str,
                'titles': titles,
                'descriptions': descriptions,
                'review_texts': review_texts,
                'cand_titles': cand_titles,
                'cand_descriptions': cand_descriptions,
            })

        print(f"[iAgentDataset] Built {len(samples)} samples from ARLib {self.stage} set.")
        if samples:
            ratio = fallback_users / float(len(samples))
            print(
                f"[iAgentDataset] Candidate fallback users: {fallback_users}/{len(samples)} "
                f"({ratio:.2%}), fallback_cand_num={self.fallback_cand_num}"
            )
        return samples

    def _resolve_candidates(self, u_raw, target_i_int, history_int_ids=None):
        """Resolve candidate internal IDs from candidates_map."""
        cands_int = []
        if u_raw in self.candidates_map:
            for c_raw in self.candidates_map[u_raw]:
                c_int = self._raw_to_internal_item(c_raw)
                if c_int is not None:
                    cands_int.append(c_int)

        # Dedupe while preserving order.
        dedup = []
        seen = set()
        for iid in cands_int:
            if iid not in seen:
                seen.add(iid)
                dedup.append(iid)
        cands_int = dedup

        # Ensure target is present if candidate list exists.
        if cands_int and target_i_int not in seen:
            cands_int.insert(0, target_i_int)

        # Fallback: if no candidates found, use GT + sampled negatives
        used_fallback = False
        if not cands_int:
            cands_int = self._build_fallback_candidates(target_i_int, history_int_ids)
            used_fallback = True

        return cands_int, used_fallback

    # ------------------------------------------------------------------
    #  Access interface
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def __iter__(self):
        return iter(self.samples)

    def get_by_user_raw(self, u_raw):
        """Look up sample by raw user ID. Returns dict or None."""
        u_raw_str = str(u_raw)
        for s in self.samples:
            uid = s['user_id']
            if str(self.data.id2user.get(uid, "")) == u_raw_str:
                return s
        return None

    def to_dict_by_user_raw(self):
        """Return {user_raw_str: sample_dict} for fast lookup."""
        result = {}
        for s in self.samples:
            uid = s['user_id']
            u_raw = self.data.id2user.get(uid)
            if u_raw is not None:
                result[str(u_raw)] = s
        return result

    def get_item_title(self, internal_id):
        return self._item_title_cache.get(internal_id, f"Item_{internal_id}")

    def get_item_description(self, internal_id):
        return self._item_desc_cache.get(internal_id, "")
