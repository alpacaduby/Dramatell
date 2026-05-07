import argparse
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple


GROUP_FILE_PATTERN = re.compile(r"^group_(\d+)\.json$", re.IGNORECASE)


def get_long_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(get_long_path(parent), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect related S2 ids and map them to possible related l2 ids through S1."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step2_find_related_S2\v2_prevent_previous_title_personfirst\claude-sonnet-4-6"
        ),
        help="Input directory containing group_*.json files.",
    )
    parser.add_argument(
        "--input-dir",
        dest="input_path",
        type=str,
        help="Backward-compatible alias of --input-path.",
    )
    parser.add_argument(
        "--s2-to-s1-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step8_map_topdown\S2_to_S1\S2_id_include_S1_id.json"
        ),
        help="Path to S2_id_include_S1_id.json",
    )
    parser.add_argument(
        "--s1-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step8_map_topdown\S1_to_l2\S1_id_include_l2_idx.json"
        ),
        help="Path to S1_id_include_l2_idx.json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step12_find_related_l2_based_on_S2\step1_find_possible_related_l2_based_on_related_S2_id\v1"
        ),
        help="Output directory.",
    )
    return parser


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = str(value or "").strip()
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def ensure_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        out = [normalize_id(x) for x in values]
        return [x for x in out if x]
    if values is None:
        return []
    value = normalize_id(values)
    return [value] if value else []


def collect_group_files(input_dir: str) -> List[str]:
    group_files: List[str] = []
    for root, _, files in os.walk(get_long_path(input_dir)):
        for name in files:
            if GROUP_FILE_PATTERN.match(name):
                group_files.append(os.path.join(root, name))
    group_files.sort(
        key=lambda x: (
            numeric_sort_key(os.path.basename(os.path.dirname(x))),
            numeric_sort_key(os.path.basename(x)),
        )
    )
    return group_files


def build_source_key_from_group_path(group_path: str) -> str:
    model_name = os.path.basename(os.path.dirname(group_path))
    return f"{model_name}/{os.path.basename(group_path)}"


def deduplicate_group_lists(groups: List[List[str]]) -> List[List[str]]:
    deduplicated: List[List[str]] = []
    seen: Set[Tuple[str, ...]] = set()
    for group in groups:
        normalized_group = tuple(sorted({x for x in group if x}, key=numeric_sort_key))
        if not normalized_group or normalized_group in seen:
            continue
        seen.add(normalized_group)
        deduplicated.append(list(normalized_group))
    return deduplicated


def _parse_related_s2_id_list_field(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except Exception:
            out: List[Dict[str, Any]] = []
            for match in re.finditer(r'"caption_id"\s*:\s*\[(.*?)\]', text, flags=re.DOTALL):
                arr_raw = match.group(1)
                ids = re.findall(r'"([^"]+)"', arr_raw)
                ids = [x.strip() for x in ids if x.strip()]
                if ids:
                    out.append({"caption_id": ids})
            return out
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    return []


def extract_related_s2_groups(data: Dict[str, Any]) -> List[List[str]]:
    relation_groups: List[List[str]] = []

    relation_items = data.get("summary_S2_relation", [])
    if isinstance(relation_items, list):
        for item in relation_items:
            if not isinstance(item, dict):
                continue
            ids = ensure_str_list(item.get("related_summary_S2_id_list", []))
            ids = sorted(set(ids), key=numeric_sort_key)
            if ids:
                relation_groups.append(ids)

    if not relation_groups:
        top_level = data.get("related_summary_S2_id_list", [])
        if isinstance(top_level, list):
            if top_level and all(isinstance(x, dict) for x in top_level):
                ids: List[str] = []
                for item in top_level:
                    ids.extend(ensure_str_list(item.get("caption_id", [])))
                ids = sorted(set(ids), key=numeric_sort_key)
                if ids:
                    relation_groups.append(ids)
            else:
                ids = sorted(set(ensure_str_list(top_level)), key=numeric_sort_key)
                if ids:
                    relation_groups.append(ids)
        elif isinstance(top_level, str):
            for item in _parse_related_s2_id_list_field(top_level):
                ids = sorted(set(ensure_str_list(item.get("caption_id", []))), key=numeric_sort_key)
                if ids:
                    relation_groups.append(ids)

    return deduplicate_group_lists(relation_groups)


def collect_input_entries(input_path: str) -> List[Dict[str, Any]]:
    resolved = get_long_path(input_path)
    if not os.path.isdir(resolved):
        raise FileNotFoundError(f"input path must be a directory: {input_path}")

    entries: List[Dict[str, Any]] = []
    for group_path in collect_group_files(input_path):
        data = load_json(group_path)
        if not isinstance(data, dict):
            continue
        entries.append(
            {
                "entry_type": "group_json",
                "entry_path": group_path,
                "entry_name": build_source_key_from_group_path(group_path),
                "model_name": os.path.basename(os.path.dirname(group_path)),
                "related_s2_groups": extract_related_s2_groups(data),
            }
        )
    return entries


def load_mapping_as_str_lists(path: str) -> Dict[str, List[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"mapping must be dict: {path}")

    out: Dict[str, List[str]] = {}
    for key, value in raw.items():
        out[str(key)] = ensure_str_list(value)
    return out


def main() -> None:
    args = build_parser().parse_args()

    input_entries = collect_input_entries(args.input_path)
    if not input_entries:
        raise FileNotFoundError(f"no valid input entry found in: {args.input_path}")

    s2_to_s1 = load_mapping_as_str_lists(args.s2_to_s1_path)
    s1_to_l2 = load_mapping_as_str_lists(args.s1_to_l2_path)

    unique_s2_ids: Set[str] = set()
    unique_s1_ids: Set[str] = set()
    unique_l2_ids: Set[str] = set()

    file_results: List[Dict[str, Any]] = []
    per_related_group_results: List[Dict[str, Any]] = []
    missing_s2_ids: Set[str] = set()
    missing_s1_ids: Set[str] = set()
    s2_source_files: Dict[str, List[str]] = defaultdict(list)
    s1_source_s2_ids: Dict[str, List[str]] = defaultdict(list)

    for entry in input_entries:
        related_s2_groups = entry["related_s2_groups"]
        current_s2_ids: Set[str] = set()
        current_s1_ids: Set[str] = set()
        current_l2_ids: Set[str] = set()

        for rel_idx, related_s2_ids in enumerate(related_s2_groups):
            current_s2_ids.update(related_s2_ids)
            unique_s2_ids.update(related_s2_ids)

            group_s1_ids: Set[str] = set()
            group_l2_ids: Set[str] = set()

            for s2_id in related_s2_ids:
                s2_source_files[s2_id].append(entry["entry_name"])

                mapped_s1_ids = s2_to_s1.get(s2_id, [])
                if not mapped_s1_ids:
                    missing_s2_ids.add(s2_id)
                    continue

                for s1_id in mapped_s1_ids:
                    group_s1_ids.add(s1_id)
                    current_s1_ids.add(s1_id)
                    unique_s1_ids.add(s1_id)
                    s1_source_s2_ids[s1_id].append(s2_id)

                    mapped_l2_ids = s1_to_l2.get(s1_id, [])
                    if not mapped_l2_ids:
                        missing_s1_ids.add(s1_id)
                        continue

                    for l2_id in mapped_l2_ids:
                        group_l2_ids.add(l2_id)
                        current_l2_ids.add(l2_id)
                        unique_l2_ids.add(l2_id)

            per_related_group_results.append(
                {
                    "source_type": entry["entry_type"],
                    "source_path": entry["entry_path"],
                    "source_name": entry["entry_name"],
                    "related_group_index": rel_idx,
                    "related_S2_id_list": sorted(set(related_s2_ids), key=numeric_sort_key),
                    "len_related_S2_id_list": len(related_s2_ids),
                    "possible_related_S1_id_list": sorted(group_s1_ids, key=numeric_sort_key),
                    "len_possible_related_S1_id_list": len(group_s1_ids),
                    "possible_related_l2_id_list": sorted(group_l2_ids, key=numeric_sort_key),
                    "len_possible_related_l2_id_list": len(group_l2_ids),
                }
            )

        file_results.append(
            {
                "source_type": entry["entry_type"],
                "source_path": entry["entry_path"],
                "source_name": entry["entry_name"],
                "model_name": entry["model_name"],
                "related_S2_id_list": sorted(current_s2_ids, key=numeric_sort_key),
                "len_related_S2_id_list": len(current_s2_ids),
                "possible_related_S1_id_list": sorted(current_s1_ids, key=numeric_sort_key),
                "len_possible_related_S1_id_list": len(current_s1_ids),
                "possible_related_l2_id_list": sorted(current_l2_ids, key=numeric_sort_key),
                "len_possible_related_l2_id_list": len(current_l2_ids),
                "num_related_S2_groups": len(related_s2_groups),
            }
        )

    merged_s2_to_s1: Dict[str, List[str]] = {}
    merged_s2_to_l2: Dict[str, List[str]] = {}
    for s2_id in sorted(unique_s2_ids, key=numeric_sort_key):
        s1_ids = sorted(set(s2_to_s1.get(s2_id, [])), key=numeric_sort_key)
        l2_ids: Set[str] = set()
        for s1_id in s1_ids:
            l2_ids.update(s1_to_l2.get(s1_id, []))
        merged_s2_to_s1[s2_id] = s1_ids
        merged_s2_to_l2[s2_id] = sorted(l2_ids, key=numeric_sort_key)

    merged_output = {
        "all_related_S2_id_list": sorted(unique_s2_ids, key=numeric_sort_key),
        "len_all_related_S2_id_list": len(unique_s2_ids),
        "all_possible_related_S1_id_list": sorted(unique_s1_ids, key=numeric_sort_key),
        "len_all_possible_related_S1_id_list": len(unique_s1_ids),
        "all_possible_related_l2_id_list": sorted(unique_l2_ids, key=numeric_sort_key),
        "len_all_possible_related_l2_id_list": len(unique_l2_ids),
        "all_related_S2_to_S1": merged_s2_to_s1,
        "all_related_S2_to_l2": merged_s2_to_l2,
        "per_related_S2_group_result": per_related_group_results,
        "per_input_result": file_results,
        "step12_find_possible_related_l2_info": {
            "input_path": args.input_path,
            "s2_to_s1_path": args.s2_to_s1_path,
            "s1_to_l2_path": args.s1_to_l2_path,
            "num_input_entries": len(file_results),
            "num_related_S2_groups": len(per_related_group_results),
            "missing_s2_ids": sorted(missing_s2_ids, key=numeric_sort_key),
            "missing_s1_ids": sorted(missing_s1_ids, key=numeric_sort_key),
        },
    }

    check_info = {
        "num_input_entries": len(file_results),
        "num_related_S2_groups": len(per_related_group_results),
        "num_unique_related_S2": len(unique_s2_ids),
        "num_unique_related_S1": len(unique_s1_ids),
        "num_unique_related_l2": len(unique_l2_ids),
        "missing_s2_ids": sorted(missing_s2_ids, key=numeric_sort_key),
        "missing_s1_ids": sorted(missing_s1_ids, key=numeric_sort_key),
        "s2_source_files": {
            s2_id: sorted(set(paths))
            for s2_id, paths in sorted(s2_source_files.items(), key=lambda x: numeric_sort_key(x[0]))
        },
        "s1_source_s2_ids": {
            s1_id: sorted(set(s2_ids), key=numeric_sort_key)
            for s1_id, s2_ids in sorted(s1_source_s2_ids.items(), key=lambda x: numeric_sort_key(x[0]))
        },
    }

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    dump_json(os.path.join(save_dir, "possible_related_l2_based_on_related_S2_id.json"), merged_output)
    dump_json(os.path.join(save_dir, "possible_related_l2_based_on_related_S2_id_check_info.json"), check_info)

    print(f"done. num_input_entries={len(file_results)}")
    print(f"num_unique_related_S2={len(unique_s2_ids)}")
    print(f"num_unique_related_S1={len(unique_s1_ids)}")
    print(f"num_unique_related_l2={len(unique_l2_ids)}")
    print(f"save_dir={args.save_dir}")


if __name__ == "__main__":
    main()
