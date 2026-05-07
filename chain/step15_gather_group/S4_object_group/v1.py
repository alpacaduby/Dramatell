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


def build_l2_lookup_maps(l2_brief_json: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    l2_brief_info = ensure_dict(l2_brief_json.get("l2_brief_info", {}))
    l2_brief_mapping = ensure_dict(l2_brief_json.get("l2_brief_mapping", {}))

    l2_info_by_num_id: Dict[str, Dict[str, Any]] = {}
    num_to_orig_l2: Dict[str, str] = {}
    orig_l2_to_num: Dict[str, str] = {}

    for num_id, orig_l2_id in l2_brief_mapping.items():
        num_key = normalize_text(num_id)
        orig_key = normalize_text(orig_l2_id)
        if not num_key or not orig_key:
            continue
        info = l2_brief_info.get(num_key, {})
        if not isinstance(info, dict):
            info = {}
        l2_info_by_num_id[num_key] = info
        num_to_orig_l2[num_key] = orig_key
        orig_l2_to_num[orig_key] = num_key

    return l2_info_by_num_id, orig_l2_to_num, num_to_orig_l2


def get_sorted_unique_l2_ids(source_l2_id_list: List[Any]) -> List[str]:
    normalized = [normalize_text(x) for x in source_l2_id_list if normalize_text(x)]
    normalized = deduplicate_preserve_order(normalized)
    return sorted(normalized, key=numeric_sort_key)


def build_id_map(l2_ids: List[str], num_to_orig_l2: Dict[str, str]) -> Dict[str, str]:
    id_map: Dict[str, str] = {}
    for num_id in l2_ids:
        orig_l2_id = num_to_orig_l2.get(num_id, "")
        if not orig_l2_id:
            continue
        id_map[num_id] = orig_l2_id
    return id_map


def build_related_captions(
    l2_ids: List[str],
    l2_info_by_num_id: Dict[str, Dict[str, Any]],
) -> Dict[str, str]:
    related_captions: Dict[str, str] = {}
    seen_caption = set()
    for num_id in l2_ids:
        caption = normalize_text(ensure_dict(l2_info_by_num_id.get(num_id, {})).get("l2_brief_caption", ""))
        if not caption or caption in seen_caption:
            continue
        seen_caption.add(caption)
        related_captions[num_id] = caption
    return related_captions


def build_key_info(
    l2_ids: List[str],
    l2_info_by_num_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    key_info: Dict[str, Any] = {}
    seen_info = set()
    for num_id in l2_ids:
        implicit_info = ensure_dict(ensure_dict(l2_info_by_num_id.get(num_id, {})).get("l2_brief_implicit_info", {}))
        serialized = json.dumps(implicit_info, ensure_ascii=False, sort_keys=True)
        if not implicit_info or serialized in seen_info:
            continue
        seen_info.add(serialized)
        key_info[num_id] = implicit_info
    return key_info


def build_time_info(id_map: Dict[str, str], l2_time_map: Dict[str, Any]) -> Dict[str, Any]:
    time_info: Dict[str, Any] = {}
    for num_id, orig_l2_id in id_map.items():
        time_info[num_id] = l2_time_map.get(orig_l2_id, "")
    return time_info


def build_group_info_item(
    item: Dict[str, Any],
    l2_info_by_num_id: Dict[str, Dict[str, Any]],
    num_to_orig_l2: Dict[str, str],
    l2_time_map: Dict[str, Any],
) -> Dict[str, Any]:
    key_objects = [normalize_text(x) for x in ensure_list(item.get("same_meaning_objects", [])) if normalize_text(x)]
    key_objects = deduplicate_preserve_order(key_objects)

    source_l2_id_list = get_sorted_unique_l2_ids(ensure_list(item.get("source_l2_id_list", [])))
    id_map = build_id_map(source_l2_id_list, num_to_orig_l2)

    return {
        "key_objects": key_objects,
        "id_map": id_map,
        "related_captions": build_related_captions(source_l2_id_list, l2_info_by_num_id),
        "key_info": build_key_info(source_l2_id_list, l2_info_by_num_id),
        "time_info": build_time_info(id_map, l2_time_map),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gather step14 S4 object groups into one dict.")
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step2_same_obj\v1_multiprocess_refine"
            r"\claude-sonnet-4-6\same_key_object_groups.json"
        ),
    )
    parser.add_argument(
        "--l2-brief-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"
        ),
    )
    parser.add_argument(
        "--l2-time-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l2_time.json"
        ),
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step15_gather_group\S4_object_group\v1\group_info.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_data = ensure_dict(load_json(args.input_path))
    same_object_groups = ensure_list(input_data.get("same_object_groups", []))
    l2_brief_json = ensure_dict(load_json(args.l2_brief_info_path))
    l2_time_map = ensure_dict(load_json(args.l2_time_path))

    l2_info_by_num_id, _, num_to_orig_l2 = build_l2_lookup_maps(l2_brief_json)

    group_info: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(same_object_groups):
        if not isinstance(item, dict):
            continue
        group_info[str(idx)] = build_group_info_item(
            item=item,
            l2_info_by_num_id=l2_info_by_num_id,
            num_to_orig_l2=num_to_orig_l2,
            l2_time_map=l2_time_map,
        )

    output = {
        "source_level": "l2",
        "content_type": "object",
        "group_info": group_info,
    }

    dump_json(args.save_path, output)
    print(f"done. total_groups={len(group_info)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
