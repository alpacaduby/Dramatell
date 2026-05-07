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


def normalize_str(value: Any) -> str:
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
    raw = normalize_str(value)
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


def stable_json_key(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)


def collect_json_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"input dir not found: {input_dir}")
    files = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if name.endswith(".json")
    ]
    return sorted(files, key=lambda x: numeric_sort_key(os.path.basename(x)))


def build_s1_to_l2_map(raw: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for s1_id, value in ensure_dict(raw).items():
        l2_ids = [normalize_str(x) for x in ensure_list(value)]
        l2_ids = sorted({x for x in l2_ids if x}, key=numeric_sort_key)
        out[normalize_str(s1_id)] = l2_ids
    return out


def build_l2_brief_lookup(raw: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    l2_brief_info = ensure_dict(raw.get("l2_brief_info", {}))
    l2_brief_mapping = ensure_dict(raw.get("l2_brief_mapping", {}))

    lookup: Dict[str, Dict[str, Any]] = {}
    for inner_id, l2_id in l2_brief_mapping.items():
        inner_id = normalize_str(inner_id)
        l2_id = normalize_str(l2_id)
        if not inner_id or not l2_id:
            continue
        info = l2_brief_info.get(inner_id, {})
        if isinstance(info, dict):
            lookup[l2_id] = info
    return lookup


def build_l2_id_to_brief_idx_map(raw: Dict[str, Any]) -> Dict[str, str]:
    l2_brief_mapping = ensure_dict(raw.get("l2_brief_mapping", {}))
    mapping: Dict[str, str] = {}
    for brief_idx, l2_id in l2_brief_mapping.items():
        brief_idx = normalize_str(brief_idx)
        l2_id = normalize_str(l2_id)
        if not brief_idx or not l2_id:
            continue
        mapping[l2_id] = brief_idx
    return mapping


def deduplicate_sorted_l2_ids(l2_ids: List[str]) -> List[str]:
    return sorted({normalize_str(x) for x in l2_ids if normalize_str(x)}, key=numeric_sort_key)


def build_id_map(l2_ids: List[str], l2_id_to_brief_idx: Dict[str, str]) -> Dict[str, str]:
    id_map: Dict[str, str] = {}
    for l2_id in l2_ids:
        brief_idx = l2_id_to_brief_idx.get(l2_id)
        if not brief_idx:
            continue
        id_map[brief_idx] = l2_id
    return id_map


def build_related_captions(
    l2_ids: List[str],
    l2_brief_lookup: Dict[str, Dict[str, Any]],
    l2_id_to_brief_idx: Dict[str, str],
) -> Dict[str, str]:
    related_captions: Dict[str, str] = {}
    seen_caption = set()
    for l2_id in l2_ids:
        brief_idx = l2_id_to_brief_idx.get(l2_id)
        if not brief_idx:
            continue
        info = ensure_dict(l2_brief_lookup.get(l2_id, {}))
        caption = normalize_str(info.get("l2_brief_caption"))
        if not caption or caption in seen_caption:
            continue
        seen_caption.add(caption)
        related_captions[brief_idx] = caption
    return related_captions


def build_related_key_info(
    l2_ids: List[str],
    l2_brief_lookup: Dict[str, Dict[str, Any]],
    l2_id_to_brief_idx: Dict[str, str],
) -> Dict[str, Any]:
    implicit_info_list: List[Any] = []
    event_correlations_list: List[Any] = []
    key_objects_list: List[Any] = []
    possible_related_l2_id: List[str] = []

    seen_implicit = set()
    seen_event_corr = set()
    seen_key_objects = set()
    seen_possible_l2 = set()

    for l2_id in l2_ids:
        brief_idx = l2_id_to_brief_idx.get(l2_id)
        if not brief_idx:
            continue

        info = ensure_dict(l2_brief_lookup.get(l2_id, {}))
        implicit_info = info.get("l2_brief_implicit_info", {})
        implicit_dict = ensure_dict(implicit_info)

        implicit_text = normalize_str(implicit_dict.get("implicit_info"))
        if implicit_text and implicit_text not in seen_implicit:
            seen_implicit.add(implicit_text)
            implicit_info_list.append(implicit_text)

        event_corr = implicit_dict.get("event_correlations")
        event_corr_key = stable_json_key(event_corr)
        if event_corr and event_corr_key not in seen_event_corr:
            seen_event_corr.add(event_corr_key)
            event_correlations_list.append(event_corr)

        for key_obj in ensure_list(implicit_dict.get("key_objects", [])):
            key_obj_str = normalize_str(key_obj)
            if not key_obj_str or key_obj_str in seen_key_objects:
                continue
            seen_key_objects.add(key_obj_str)
            key_objects_list.append(key_obj_str)

        if l2_id not in seen_possible_l2:
            seen_possible_l2.add(l2_id)
            possible_related_l2_id.append(l2_id)

    return {
        "implicit_info": implicit_info_list,
        "event_correlations": event_correlations_list,
        "key_objects": key_objects_list,
        "possible_related_l2_id": possible_related_l2_id,
    }


def build_time_info(id_map: Dict[str, str], l2_time_map: Dict[str, Any]) -> Dict[str, Any]:
    time_info: Dict[str, Any] = {}
    for brief_idx, l2_id in id_map.items():
        time_info[brief_idx] = l2_time_map.get(l2_id, "")
    return time_info


def build_group_dict(
    file_path: str,
    s1_to_l2_map: Dict[str, List[str]],
    l2_brief_lookup: Dict[str, Dict[str, Any]],
    l2_id_to_brief_idx: Dict[str, str],
    l2_time_map: Dict[str, Any],
) -> Dict[str, Any]:
    data = load_json(file_path)

    summary_s2 = ensure_dict(data.get("summary_S2", {}))
    title = normalize_str(summary_s2.get("summary_S2_title"))
    from_s1_ids = [normalize_str(x) for x in ensure_list(summary_s2.get("from_summary_S1_id_list"))]
    from_s1_ids = [x for x in from_s1_ids if x]

    related_l2_ids: List[str] = []
    for s1_id in from_s1_ids:
        related_l2_ids.extend(s1_to_l2_map.get(s1_id, []))
    related_l2_ids = deduplicate_sorted_l2_ids(related_l2_ids)
    id_map = build_id_map(related_l2_ids, l2_id_to_brief_idx)

    return {
        "title": [title] if title else [],
        "id_map": id_map,
        "related_captions": build_related_captions(related_l2_ids, l2_brief_lookup, l2_id_to_brief_idx),
        "related_key_info": build_related_key_info(related_l2_ids, l2_brief_lookup, l2_id_to_brief_idx),
        "time_info": build_time_info(id_map, l2_time_map),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gather S2 group info from step4 summary outputs.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step4_summary_S1_to_S2\step3_summary\chunk_size_20000_overlap_2000\step2_sorted_by_first\step2_0.8"
            r"\v4_wo_merge_small_theme_refine\gpt-5.3-chat-latest"
        ),
        help="Directory containing per-group S2 json files.",
    )
    parser.add_argument(
        "--s1-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step8_map_topdown\S1_to_l2\S1_id_include_l2_id.json"
        ),
        help="Path to S1_id_include_l2_id.json.",
    )
    parser.add_argument(
        "--l2-brief-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"
        ),
        help="Path to l2_brief_info.json.",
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
            r"\step15_gather_group\S2_group\v1\group_info_event.json"
        ),
        help="Output json path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    json_files = collect_json_files(args.input_dir)
    s1_to_l2_map = build_s1_to_l2_map(ensure_dict(load_json(args.s1_to_l2_path)))
    l2_brief_raw = ensure_dict(load_json(args.l2_brief_path))
    l2_brief_lookup = build_l2_brief_lookup(l2_brief_raw)
    l2_id_to_brief_idx = build_l2_id_to_brief_idx_map(l2_brief_raw)
    l2_time_map = ensure_dict(load_json(args.l2_time_path))

    group_info: Dict[str, Dict[str, Any]] = {}
    for idx, file_path in enumerate(json_files):
        group_info[str(idx)] = build_group_dict(
            file_path=file_path,
            s1_to_l2_map=s1_to_l2_map,
            l2_brief_lookup=l2_brief_lookup,
            l2_id_to_brief_idx=l2_id_to_brief_idx,
            l2_time_map=l2_time_map,
        )

    out = {
        "source_level": "l2",
        "content_type": "event",
        "group_info": group_info,
    }

    dump_json(args.save_path, out)
    print(f"done. total_groups={len(group_info)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
