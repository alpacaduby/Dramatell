import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Tuple

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))

from utils import get_long_path


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def ensure_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def collect_json_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    files = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if name.endswith(".json")
    ]
    return sorted(files, key=lambda x: numeric_sort_key(os.path.basename(x)))


def build_id_map(from_l2_brief_all_info: Dict[str, Any]) -> Dict[str, str]:
    id_map: Dict[str, str] = {}
    for key, value in from_l2_brief_all_info.items():
        group_inner_id = normalize_id(key)
        if not group_inner_id or not isinstance(value, dict):
            continue
        l2_id = normalize_id(value.get("l2_id"))
        if not l2_id:
            continue
        id_map[group_inner_id] = l2_id
    return id_map


def build_time_info(id_map: Dict[str, str], l2_time_map: Dict[str, Any]) -> Dict[str, Any]:
    time_info: Dict[str, Any] = {}
    for group_inner_id, l2_id in id_map.items():
        time_info[group_inner_id] = l2_time_map.get(l2_id, "")
    return time_info


def build_group_dict(file_path: str, l2_time_map: Dict[str, Any]) -> Dict[str, Any]:
    data = load_json(file_path)
    summary_s1 = ensure_dict(data.get("summary_S1"))

    title = ensure_list(summary_s1.get("summary_S1_title_list", []))
    related_captions = ensure_dict(summary_s1.get("from_l2_brief_caption", {}))
    related_key_info = ensure_dict(summary_s1.get("from_l2_brief_key_info", {}))
    from_l2_brief_all_info = ensure_dict(summary_s1.get("from_l2_brief_all_info", {}))
    id_map = build_id_map(from_l2_brief_all_info)
    time_info = build_time_info(id_map, l2_time_map)

    return {
        "title": title,
        "related_captions": related_captions,
        "related_key_info": related_key_info,
        "id_map": id_map,
        "time_info": time_info,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gather step3 summary S1 groups into one dict.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine"
            r"\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7_\v3\gpt-5.3-chat-latest"
        ),
        help="Directory containing per-group json files.",
    )
    parser.add_argument(
        "--l2-time-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l2_time.json"
        ),
        help="Path to l2_time.json.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step15_gather_group\S1_group\v1\group_info_event.json"
        ),
        help="Output json path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    json_files = collect_json_files(args.input_dir)
    if not json_files:
        raise FileNotFoundError(f"no json files found in input_dir: {args.input_dir}")

    l2_time_map = ensure_dict(load_json(args.l2_time_path))

    all_groups: Dict[str, Dict[str, Any]] = {}
    for idx, file_path in enumerate(json_files):
        all_groups[str(idx)] = build_group_dict(file_path, l2_time_map)
    
    out={
        'source_level':'l2',
        'content_type':'event',
        'group_info':all_groups,
        
    }

    dump_json(args.save_path, out)
    print(f"done. total_groups={len(out)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
