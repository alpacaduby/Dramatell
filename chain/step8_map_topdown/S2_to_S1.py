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
    parser = argparse.ArgumentParser(description="Map S2 summaries to S1 ids (top-down mapping)")
    parser.add_argument(
        "--s2-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step0_preprocess_S2\S2_info.json",
        help="Path to preprocessed S2 info json",
    )
    parser.add_argument(
        "--s1-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json",
        help="Path to preprocessed S1 info json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step8_map_topdown\S2_to_S1",
        help="Output directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    s2_info = load_json(args.s2_path)
    s1_info = load_json(args.s1_path)

    # 建立 S1 id 到其在列表中索引的映射（用于排序）
    s1_id_to_idx = {}
    for idx, item in enumerate(s1_info):
        s1_id = item.get("S1_id")
        if s1_id is not None:
            s1_id_to_idx[str(s1_id)] = idx

    s2_id_include_s1_id = {}  # S2_id -> [S1_id, ...]
    s2_id_include_s1_idx = {} # S2_id -> [S1_idx, ...]
    s1_id_in_s2_summary = defaultdict(list)  # S1_id -> [S2_id, ...]
    s1_idx_in_s2_summary = defaultdict(list) # S1_idx -> [S2_id, ...]

    for item in s2_info:
        s2_id = str(item.get("causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step0_preprocess_S2\S2_info.json"))
        # 从 from_summary_S1_id_map 或 from_summary_S1_id_list 中获取 S1 IDs
        # preprocess_S2.py 中已经处理好了 S2_id 和相关的映射字段
        s1_ids = item.get("from_summary_S1_id_list", [])

        # 排序 S1 IDs
        s1_ids = list(set(s1_ids))
        s1_ids.sort(key=lambda x: s1_id_to_idx.get(x, 10**9))

        

        s2_id_include_s1_id[s2_id] = s1_ids
        

        for s1_id in s1_ids:
            s1_id_in_s2_summary[s1_id].append(s2_id)
        

    # value 去重排序
    for k, v in s1_id_in_s2_summary.items():
        s1_id_in_s2_summary[k] = sorted(set(v), key=lambda x: to_int(x))

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    dump_json(os.path.join(save_dir, "S2_id_include_S1_id.json"), s2_id_include_s1_id)
    
    dump_json(os.path.join(save_dir, "S1_id_in_S2_summary.json"), s1_id_in_s2_summary)
    

    print(f"done. num_s2={len(s2_id_include_s1_id)}")
    print(f"save_dir={args.save_dir}")


if __name__ == "__main__":
    main()
