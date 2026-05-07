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


def collect_json_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    files = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if name.endswith(".json")
    ]
    return sorted(files, key=lambda x: numeric_sort_key(os.path.basename(x)))


def build_l2_brief_lookup(l2_brief_json: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    l2_brief_info = ensure_dict(l2_brief_json.get("l2_brief_info", {}))
    l2_brief_mapping = ensure_dict(l2_brief_json.get("l2_brief_mapping", {}))

    lookup: Dict[str, Dict[str, Any]] = {}
    for inner_id, l2_id in l2_brief_mapping.items():
        inner_id = normalize_id(inner_id)
        l2_id = normalize_id(l2_id)
        if not inner_id or not l2_id:
            continue
        info = l2_brief_info.get(inner_id, {})
        if isinstance(info, dict):
            lookup[l2_id] = info
    return lookup


def build_l2_id_to_brief_idx_map(l2_brief_json: Dict[str, Any]) -> Dict[str, str]:
    l2_brief_mapping = ensure_dict(l2_brief_json.get("l2_brief_mapping", {}))
    mapping: Dict[str, str] = {}
    for brief_idx, l2_id in l2_brief_mapping.items():
        brief_idx = normalize_id(brief_idx)
        l2_id = normalize_id(l2_id)
        if not brief_idx or not l2_id:
            continue
        mapping[l2_id] = brief_idx
    return mapping


def get_sorted_unique_s1_ids(from_summary_s2_id_list: List[Any], s2_to_s1_map: Dict[str, Any]) -> List[str]:
    merged_s1_ids: List[str] = []
    for s2_id in from_summary_s2_id_list:
        s2_key = normalize_id(s2_id)
        if not s2_key:
            continue
        s1_ids = ensure_list(s2_to_s1_map.get(s2_key, []))
        merged_s1_ids.extend(normalize_id(x) for x in s1_ids if normalize_id(x))

    merged_s1_ids = deduplicate_preserve_order(merged_s1_ids)
    merged_s1_ids = sorted(merged_s1_ids, key=numeric_sort_key)
    return merged_s1_ids


def get_sorted_unique_l2_ids(from_summary_s1_id_list: List[Any], s1_to_l2_map: Dict[str, Any]) -> List[str]:
    merged_l2_ids: List[str] = []
    for s1_id in from_summary_s1_id_list:
        s1_key = normalize_id(s1_id)
        if not s1_key:
            continue
        l2_ids = ensure_list(s1_to_l2_map.get(s1_key, []))
        merged_l2_ids.extend(normalize_id(x) for x in l2_ids if normalize_id(x))

    merged_l2_ids = deduplicate_preserve_order(merged_l2_ids)
    merged_l2_ids = sorted(merged_l2_ids, key=numeric_sort_key)
    return merged_l2_ids


def sort_l2_ids_by_l2_id(l2_ids: List[str]) -> List[str]:
    return sorted(l2_ids, key=numeric_sort_key)


def stable_json_key(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)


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
        caption = str(info.get("l2_brief_caption", "") or "").strip()
        if not caption or caption in seen_caption:
            continue
        seen_caption.add(caption)
        related_captions[brief_idx] = caption
    return related_captions


def build_key_info(
    l2_ids: List[str],
    l2_brief_lookup: Dict[str, Dict[str, Any]],
    l2_id_to_brief_idx: Dict[str, str],
) -> Dict[str, Any]:
    key_info: Dict[str, Any] = {}
    seen_implicit_info = set()
    for l2_id in l2_ids:
        brief_idx = l2_id_to_brief_idx.get(l2_id)
        if not brief_idx:
            continue
        info = ensure_dict(l2_brief_lookup.get(l2_id, {}))
        implicit_info = info.get("l2_brief_implicit_info", {})
        implicit_info_key = stable_json_key(implicit_info)
        if not implicit_info or implicit_info_key in seen_implicit_info:
            continue
        seen_implicit_info.add(implicit_info_key)
        key_info[brief_idx] = implicit_info
    return key_info


def build_time_info(
    l2_ids: List[str],
    l2_time_map: Dict[str, Any],
    l2_id_to_brief_idx: Dict[str, str],
) -> Dict[str, Any]:
    time_info: Dict[str, Any] = {}
    for l2_id in l2_ids:
        brief_idx = l2_id_to_brief_idx.get(l2_id)
        if not brief_idx:
            continue
        time_info[brief_idx] = l2_time_map.get(l2_id, "")
    return time_info


def build_group_dict(
    file_path: str,
    s2_to_s1_map: Dict[str, Any],
    s1_to_l2_map: Dict[str, Any],
    l2_brief_lookup: Dict[str, Dict[str, Any]],
    l2_id_to_brief_idx: Dict[str, str],
    l2_time_map: Dict[str, Any],
) -> Dict[str, Any]:
    data = load_json(file_path)
    summary_s3 = ensure_dict(data.get("summary_S3", {}))

    title = [str(summary_s3.get("summary_S3_title", "") or "").strip()]
    from_summary_s2_id_list = ensure_list(summary_s3.get("from_summary_S2_id_list", []))
    s1_ids = get_sorted_unique_s1_ids(from_summary_s2_id_list, s2_to_s1_map)
    l2_ids = get_sorted_unique_l2_ids(s1_ids, s1_to_l2_map)
    l2_ids = sort_l2_ids_by_l2_id(l2_ids)

    return {
        "title": title,
        "id_map": build_id_map(l2_ids, l2_id_to_brief_idx),
        "related_captions": build_related_captions(l2_ids, l2_brief_lookup, l2_id_to_brief_idx),
        "key_info": build_key_info(l2_ids, l2_brief_lookup, l2_id_to_brief_idx),
        "time_info": build_time_info(l2_ids, l2_time_map, l2_id_to_brief_idx),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gather step5 summary S3 groups into one dict by tracing S2 to l2.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step5_summary_S2_to_S3\step3_summary\v4_wo_merge_small_theme_refine\gpt-5.3-chat-latest"
        ),
    )
    parser.add_argument(
        "--s2-to-s1-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step8_map_topdown\S2_to_S1\S2_id_include_S1_id.json"
        ),
    )
    parser.add_argument(
        "--s1-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step8_map_topdown\S1_to_l2\S1_id_include_l2_id.json"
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
            r"\step15_gather_group\S3_group\v1\group_info_event.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    json_files = collect_json_files(args.input_dir)
    if not json_files:
        raise FileNotFoundError(f"no json files found in input_dir: {args.input_dir}")

    s2_to_s1_map = ensure_dict(load_json(args.s2_to_s1_path))
    s1_to_l2_map = ensure_dict(load_json(args.s1_to_l2_path))
    l2_brief_json = ensure_dict(load_json(args.l2_brief_info_path))
    l2_brief_lookup = build_l2_brief_lookup(l2_brief_json)
    l2_id_to_brief_idx = build_l2_id_to_brief_idx_map(l2_brief_json)
    l2_time_map = ensure_dict(load_json(args.l2_time_path))

    group_info: Dict[str, Dict[str, Any]] = {}
    for idx, file_path in enumerate(json_files):
        group_info[str(idx)] = build_group_dict(
            file_path=file_path,
            s2_to_s1_map=s2_to_s1_map,
            s1_to_l2_map=s1_to_l2_map,
            l2_brief_lookup=l2_brief_lookup,
            l2_id_to_brief_idx=l2_id_to_brief_idx,
            l2_time_map=l2_time_map,
        )
    
    related_captions_=[]
    for a in group_info.values():
        related_captions=a['related_captions']
        related_captions_.append(len(str(related_captions)))
    avg_related_captions_len=sum(related_captions_)/len(related_captions_)
    print(f"avg_related_captions_len: {avg_related_captions_len}")
    print(f"max_related_captions_len: {max(related_captions_)}")

    len_g=0
    for g in group_info.values():
        len_g+=len(g['related_captions'])
    print(f"avg_related_captions_len: {len_g/len(group_info)}")
    print(len(group_info))
    
    output = {
        "source_level": "l2",
        "content_type": "event",
        "group_info": group_info,
    }

    dump_json(args.save_path, output)
    print(f"done. total_groups={len(group_info)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
