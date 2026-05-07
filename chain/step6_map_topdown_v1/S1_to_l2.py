import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path




def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=2)


def to_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except Exception:
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Map S1 summaries to L2 ids (top-down mapping)")
    parser.add_argument(
        "--s1-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json",
        help="Path to preprocessed S1 info json",
    )
    parser.add_argument(
        "--l2-brief-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json",
        help="Path to l2_brief_info.json (for l2 idx/id mapping)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_map_topdown\S1_to_l2",
        help="Output directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    s1_info = load_json(args.s1_path)
    l2_brief_info = load_json(args.l2_brief_path)

    if not isinstance(s1_info, list):
        raise TypeError("S1_info.json must be a list")
    if not isinstance(l2_brief_info, dict):
        raise TypeError("l2_brief_info.json must be a dict")

    l2_brief_mapping = l2_brief_info.get("l2_brief_mapping", {}) or {}
    # int idx(str) -> original l2 id(str)
    idx_to_l2id: Dict[int, str] = {}
    l2id_to_idx: Dict[str, int] = {}
    for k, v in l2_brief_mapping.items():
        k_int = to_int(k, default=-1)
        if k_int < 0:
            continue
        v_str = str(v)
        idx_to_l2id[k_int] = v_str
        if v_str not in l2id_to_idx:
            l2id_to_idx[v_str] = k_int

    s1_id_include_l2_id: Dict[int, List[str]] = {}
    s1_id_include_l2_idx: Dict[int, List[int]] = {}
    l2_id_in_s1_summary: Dict[str, List[int]] = defaultdict(list)
    l2_idx_in_s1_summary: Dict[int, List[int]] = defaultdict(list)

    for item in s1_info:
        if not isinstance(item, dict):
            continue

        s1_id = to_int(item.get("S1_id"), default=-1)
        if s1_id < 0:
            continue

        # 优先使用预处理后的 from_l2_id_map（最稳），回退到 from_l2_brief_caption_id + l2_brief_mapping
        from_l2_id_map = item.get("from_l2_id_map", {}) or {}
        l2_ids: List[str] = []

        if isinstance(from_l2_id_map, dict) and from_l2_id_map:
            l2_ids = [str(v) for _, v in from_l2_id_map.items() if str(v).strip()]
        else:
            raw_idx_list = item.get("from_l2_brief_caption_id", []) or []
            for raw_idx in raw_idx_list:
                idx = to_int(raw_idx, default=-1)
                if idx < 0:
                    continue
                l2_id = idx_to_l2id.get(idx)
                if l2_id:
                    l2_ids.append(l2_id)

        # 去重并按 l2 idx 排序，保证输出稳定
        l2_ids = list(set(l2_ids))
        l2_ids.sort(key=lambda x: l2id_to_idx.get(x, 10**9))

        l2_idxs: List[int] = []
        for l2_id in l2_ids:
            idx = l2id_to_idx.get(l2_id)
            if idx is not None:
                l2_idxs.append(idx)

        s1_id_include_l2_id[s1_id] = l2_ids
        s1_id_include_l2_idx[s1_id] = sorted(set(l2_idxs))

        for l2_id in l2_ids:
            l2_id_in_s1_summary[l2_id].append(s1_id)
        for idx in s1_id_include_l2_idx[s1_id]:
            l2_idx_in_s1_summary[idx].append(s1_id)

    # value 去重排序
    for k, v in l2_id_in_s1_summary.items():
        l2_id_in_s1_summary[k] = sorted(set(v))
    for k, v in l2_idx_in_s1_summary.items():
        l2_idx_in_s1_summary[k] = sorted(set(v))

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    dump_json(os.path.join(save_dir, "S1_id_include_l2_id.json"), s1_id_include_l2_id)
    dump_json(os.path.join(save_dir, "S1_id_include_l2_idx.json"), s1_id_include_l2_idx)
    dump_json(os.path.join(save_dir, "l2_id_in_S1_summary.json"), l2_id_in_s1_summary)
    dump_json(os.path.join(save_dir, "l2_idx_in_S1_summary.json"), l2_idx_in_s1_summary)

    print(f"done. num_s1={len(s1_id_include_l2_id)}")
    print(f"save_dir={args.save_dir}")


if __name__ == "__main__":
    main()
