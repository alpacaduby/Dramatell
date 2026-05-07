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


def normalize_text(value: Any) -> str:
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
    raw = normalize_text(value)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, tuple(int(x) for x in nums)
    return 1, raw


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def build_l3_id_to_idx_map(l3_idx_list: List[Any]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for idx, item in enumerate(l3_idx_list):
        l3_id = normalize_text(item)
        if not l3_id or l3_id in mapping:
            continue
        mapping[l3_id] = idx
    return mapping


def get_sorted_unique_l3_ids(l3_ids: List[Any], l3_id_to_idx: Dict[str, int]) -> List[str]:
    normalized = [normalize_text(x) for x in l3_ids if normalize_text(x)]
    normalized = deduplicate_preserve_order(normalized)
    return sorted(normalized, key=lambda x: (0, l3_id_to_idx[x]) if x in l3_id_to_idx else (1, numeric_sort_key(x)))


def build_id_map(l3_ids: List[str], l3_id_to_idx: Dict[str, int]) -> Dict[str, str]:
    id_map: Dict[str, str] = {}
    for l3_id in l3_ids:
        if l3_id not in l3_id_to_idx:
            continue
        id_map[str(l3_id_to_idx[l3_id])] = l3_id
    return id_map


def build_related_captions(
    l3_ids: List[str],
    l3_detail_map: Dict[str, Any],
    l3_id_to_idx: Dict[str, int],
) -> Dict[str, str]:
    related_captions: Dict[str, str] = {}
    seen_caption = set()
    for l3_id in l3_ids:
        if l3_id not in l3_id_to_idx:
            continue
        caption = normalize_text(l3_detail_map.get(l3_id, ""))
        if not caption or caption in seen_caption:
            continue
        seen_caption.add(caption)
        related_captions[str(l3_id_to_idx[l3_id])] = caption
    return related_captions


def build_time_info(
    l3_ids: List[str],
    l3_time_map: Dict[str, Any],
    l3_id_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    time_info: Dict[str, Any] = {}
    for l3_id in l3_ids:
        if l3_id not in l3_id_to_idx:
            continue
        time_info[str(l3_id_to_idx[l3_id])] = l3_time_map.get(l3_id, "")
    return time_info


def build_group_info_item(
    item: Dict[str, Any],
    l3_detail_map: Dict[str, Any],
    l3_time_map: Dict[str, Any],
    l3_id_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    titles = ensure_list(item.get("titles", []))
    titles = [normalize_text(x) for x in titles if normalize_text(x)]

    related_l3_ids = get_sorted_unique_l3_ids(ensure_list(item.get("related_l3_ids", [])), l3_id_to_idx)

    return {
        "title": titles,
        "id_map": build_id_map(related_l3_ids, l3_id_to_idx),
        "related_captions": build_related_captions(related_l3_ids, l3_detail_map, l3_id_to_idx),
        "time_info": build_time_info(related_l3_ids, l3_time_map, l3_id_to_idx),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gather step13 S4 person groups into one dict.")
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v3_refine"
            r"\similar_title_l3_ids_person\gpt-5.3-chat-latest.json"
        ),
    )
    parser.add_argument(
        "--l3-detail-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l3_detail.json"
        ),
    )
    parser.add_argument(
        "--l3-time-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l3_time.json"
        ),
    )
    parser.add_argument(
        "--l3-idxlist-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l3_detail_idxlist.json"
        ),
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step15_gather_group\S4_person_group\v1\group_info.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_data = ensure_dict(load_json(args.input_path))
    final_similar_title_l3_ids = ensure_list(input_data.get("final_similar_title_l3_ids", []))
    l3_detail_map = ensure_dict(load_json(args.l3_detail_path))
    l3_time_map = ensure_dict(load_json(args.l3_time_path))
    l3_id_to_idx = build_l3_id_to_idx_map(ensure_list(load_json(args.l3_idxlist_path)))

    group_info: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(final_similar_title_l3_ids):
        if not isinstance(item, dict):
            continue
        group_info[str(idx)] = build_group_info_item(item, l3_detail_map, l3_time_map, l3_id_to_idx)

    output = {
        "source_level": "l3",
        "content_type": "person",
        "group_info": group_info,
    }

    dump_json(args.save_path, output)
    print(f"done. total_groups={len(group_info)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
