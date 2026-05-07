import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import get_long_path


GROUP_FILE_PATTERN = re.compile(r"^group_(\d+)\.json$", re.IGNORECASE)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect all related_S4_id_list and map them to possible related l2 ids."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step2_merge_group\chunk_size_40000_overlap_10000\v3\step2_sorted_by_first\step2_0.7_1.7_0.8\merged_related_S4_info.json"
        ),
        help="Input directory containing group_*.json files, or merged json file.",
    )
    parser.add_argument(
        "--input-dir",
        dest="input_path",
        type=str,
        help="Backward-compatible alias of --input-path.",
    )
    parser.add_argument(
        "--s4-to-s3-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step8_map_topdown\S4_to_S3\S4_id_include_S3_id.json"
        ),
    )
    parser.add_argument(
        "--s3-to-s2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step8_map_topdown\S3_to_S2\S3_id_include_S2_id.json"
        ),
    )
    parser.add_argument(
        "--s2-to-s1-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step8_map_topdown\S2_to_S1\S2_id_include_S1_id.json"
        ),
    )
    parser.add_argument(
        "--s1-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step8_map_topdown\S1_to_l2\S1_id_include_l2_idx.json"
        ),
        help="Path to S1_id_include_l2_idx.json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge"
        ),
        help="Output directory",
    )
    return parser


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = str(value or "").strip()
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def normalize_caption_id(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    match = re.fullmatch(r"group_(\d+)", raw, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return raw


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


def ensure_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        return [str(x).strip() for x in values if str(x).strip()]
    if values is None:
        return []
    value = str(values).strip()
    return [value] if value else []


def _parse_related_s4_id_list_field(raw: Any) -> List[Dict[str, Any]]:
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


def extract_s4_ids_from_any_field(raw: Any) -> List[str]:
    if isinstance(raw, dict):
        candidate_keys = ["related_S4_id_list", "caption_id", "merged_ids"]
        for key in candidate_keys:
            nested_ids = extract_s4_ids_from_any_field(raw.get(key))
            if nested_ids:
                return nested_ids

    if isinstance(raw, list):
        ids: List[str] = []
        for item in raw:
            ids.extend(extract_s4_ids_from_any_field(item))
        if ids:
            return sorted(set(ids), key=numeric_sort_key)

    ids: List[str] = []
    for caption_id in ensure_str_list(raw):
        normalized_id = normalize_caption_id(caption_id)
        if normalized_id:
            ids.append(normalized_id)
    if ids:
        return sorted(set(ids), key=numeric_sort_key)
    return []


def extract_related_s4_groups(data: Dict[str, Any]) -> List[List[str]]:
    relation_groups: List[List[str]] = []

    relation_items = data.get("S4_relation", [])
    if isinstance(relation_items, list):
        for item in relation_items:
            if not isinstance(item, dict):
                continue
            ids = []
            for caption_id in ensure_str_list(item.get("related_S4_id_list", [])):
                normalized_id = normalize_caption_id(caption_id)
                if normalized_id:
                    ids.append(normalized_id)
            ids = sorted(set(ids), key=numeric_sort_key)
            if ids:
                relation_groups.append(ids)

    if not relation_groups:
        top_level_items = _parse_related_s4_id_list_field(data.get("related_S4_id_list"))
        for item in top_level_items:
            ids = []
            for caption_id in ensure_str_list(item.get("caption_id", [])):
                normalized_id = normalize_caption_id(caption_id)
                if normalized_id:
                    ids.append(normalized_id)
            ids = sorted(set(ids), key=numeric_sort_key)
            if ids:
                relation_groups.append(ids)

    return relation_groups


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


def extract_related_s4_groups_from_merged_item(item: Dict[str, Any]) -> List[List[str]]:
    relation_groups: List[List[str]] = []

    for key in ("related_S4_id_list", "source_items", "merged_ids"):
        ids = extract_s4_ids_from_any_field(item.get(key))
        if ids:
            relation_groups.append(ids)

    source_groups = item.get("source_related_S4_groups", [])
    if isinstance(source_groups, list):
        for source_item in source_groups:
            if not isinstance(source_item, dict):
                continue
            nested_group = source_item.get("related_S4_group")
            if isinstance(nested_group, dict):
                nested_groups = extract_related_s4_groups(nested_group)
                if nested_groups:
                    relation_groups.extend(nested_groups)
                    continue
            ids = [normalize_caption_id(x) for x in ensure_str_list(source_item.get("related_S4_id_list", []))]
            ids = sorted({x for x in ids if x}, key=numeric_sort_key)
            if ids:
                relation_groups.append(ids)

    return deduplicate_group_lists(relation_groups)


def collect_input_entries(input_path: str) -> List[Dict[str, Any]]:
    resolved_input_path = get_long_path(input_path)
    if os.path.isdir(resolved_input_path):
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
                    "related_s4_groups": extract_related_s4_groups(data),
                }
            )
        return entries

    if not os.path.isfile(resolved_input_path):
        raise FileNotFoundError(f"input path not found: {input_path}")

    raw = load_json(input_path)
    if not isinstance(raw, list):
        raise TypeError(f"merged input json must be a list: {input_path}")

    entries: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        merge_group_index = item.get("merge_group_index", idx)
        entries.append(
            {
                "entry_type": "merged_json",
                "entry_path": input_path,
                "entry_name": f"merge_group_{merge_group_index}",
                "model_name": "merged_related_S4_group",
                "related_s4_groups": extract_related_s4_groups_from_merged_item(item),
                "merge_group_index": merge_group_index,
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

    s4_to_s3 = load_mapping_as_str_lists(args.s4_to_s3_path)
    s3_to_s2 = load_mapping_as_str_lists(args.s3_to_s2_path)
    s2_to_s1 = load_mapping_as_str_lists(args.s2_to_s1_path)
    s1_to_l2 = load_mapping_as_str_lists(args.s1_to_l2_path)

    unique_s4_ids: Set[str] = set()
    unique_s3_ids: Set[str] = set()
    unique_s2_ids: Set[str] = set()
    unique_s1_ids: Set[str] = set()
    unique_l2_ids: Set[str] = set()

    file_results: List[Dict[str, Any]] = []
    per_related_group_results: List[Dict[str, Any]] = []
    missing_s4_ids: Set[str] = set()
    missing_s3_ids: Set[str] = set()
    missing_s2_ids: Set[str] = set()
    missing_s1_ids: Set[str] = set()
    s4_source_files: Dict[str, List[str]] = defaultdict(list)

    for entry in input_entries:
        related_s4_groups = entry["related_s4_groups"]
        current_s4_ids: Set[str] = set()
        current_s3_ids: Set[str] = set()
        current_s2_ids: Set[str] = set()
        current_s1_ids: Set[str] = set()
        current_l2_ids: Set[str] = set()

        for rel_idx, related_s4_ids in enumerate(related_s4_groups):
            current_s4_ids.update(related_s4_ids)
            unique_s4_ids.update(related_s4_ids)

            group_s3_ids: Set[str] = set()
            group_s2_ids: Set[str] = set()
            group_s1_ids: Set[str] = set()
            group_l2_ids: Set[str] = set()

            for s4_id in related_s4_ids:
                s4_source_files[s4_id].append(entry["entry_name"])
                mapped_s3_ids = s4_to_s3.get(s4_id, [])
                if not mapped_s3_ids:
                    missing_s4_ids.add(s4_id)
                    continue

                for s3_id in mapped_s3_ids:
                    group_s3_ids.add(s3_id)
                    current_s3_ids.add(s3_id)
                    unique_s3_ids.add(s3_id)

                    mapped_s2_ids = s3_to_s2.get(s3_id, [])
                    if not mapped_s2_ids:
                        missing_s3_ids.add(s3_id)
                        continue

                    for s2_id in mapped_s2_ids:
                        group_s2_ids.add(s2_id)
                        current_s2_ids.add(s2_id)
                        unique_s2_ids.add(s2_id)

                        mapped_s1_ids = s2_to_s1.get(s2_id, [])
                        if not mapped_s1_ids:
                            missing_s2_ids.add(s2_id)
                            continue

                        for s1_id in mapped_s1_ids:
                            group_s1_ids.add(s1_id)
                            current_s1_ids.add(s1_id)
                            unique_s1_ids.add(s1_id)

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
                    "related_S4_id_list": related_s4_ids,
                    "len_related_S4_id_list": len(related_s4_ids),
                    "possible_related_S3_id_list": sorted(group_s3_ids, key=numeric_sort_key),
                    "len_possible_related_S3_id_list": len(group_s3_ids),
                    "possible_related_S2_id_list": sorted(group_s2_ids, key=numeric_sort_key),
                    "len_possible_related_S2_id_list": len(group_s2_ids),
                    "possible_related_S1_id_list": sorted(group_s1_ids, key=numeric_sort_key),
                    "len_possible_related_S1_id_list": len(group_s1_ids),
                    "possible_related_l2_id_list": sorted(group_l2_ids, key=numeric_sort_key),
                    "len_possible_related_l2_id_list": len(group_l2_ids),
                }
            )

        file_result = {
            "source_type": entry["entry_type"],
            "source_path": entry["entry_path"],
            "source_name": entry["entry_name"],
            "model_name": entry["model_name"],
            "related_S4_id_list": sorted(current_s4_ids, key=numeric_sort_key),
            "len_related_S4_id_list": len(current_s4_ids),
            "possible_related_S3_id_list": sorted(current_s3_ids, key=numeric_sort_key),
            "len_possible_related_S3_id_list": len(current_s3_ids),
            "possible_related_S2_id_list": sorted(current_s2_ids, key=numeric_sort_key),
            "len_possible_related_S2_id_list": len(current_s2_ids),
            "possible_related_S1_id_list": sorted(current_s1_ids, key=numeric_sort_key),
            "len_possible_related_S1_id_list": len(current_s1_ids),
            "possible_related_l2_id_list": sorted(current_l2_ids, key=numeric_sort_key),
            "len_possible_related_l2_id_list": len(current_l2_ids),
            "num_related_S4_groups": len(related_s4_groups),
        }
        if "merge_group_index" in entry:
            file_result["merge_group_index"] = entry["merge_group_index"]
        file_results.append(file_result)

    merged_s4_to_s3: Dict[str, List[str]] = {}
    merged_s4_to_s2: Dict[str, List[str]] = {}
    merged_s4_to_s1: Dict[str, List[str]] = {}
    merged_s4_to_l2: Dict[str, List[str]] = {}
    for s4_id in sorted(unique_s4_ids, key=numeric_sort_key):
        s3_ids = sorted(set(s4_to_s3.get(s4_id, [])), key=numeric_sort_key)
        s2_ids: Set[str] = set()
        s1_ids: Set[str] = set()
        l2_ids: Set[str] = set()
        for s3_id in s3_ids:
            s2_ids.update(s3_to_s2.get(s3_id, []))
        for s2_id in s2_ids:
            s1_ids.update(s2_to_s1.get(s2_id, []))
        for s1_id in s1_ids:
            l2_ids.update(s1_to_l2.get(s1_id, []))
        merged_s4_to_s3[s4_id] = s3_ids
        merged_s4_to_s2[s4_id] = sorted(s2_ids, key=numeric_sort_key)
        merged_s4_to_s1[s4_id] = sorted(s1_ids, key=numeric_sort_key)
        merged_s4_to_l2[s4_id] = sorted(l2_ids, key=numeric_sort_key)

    merged_output = {
        "all_related_S4_id_list": sorted(unique_s4_ids, key=numeric_sort_key),
        "len_all_related_S4_id_list": len(unique_s4_ids),
        "all_possible_related_S3_id_list": sorted(unique_s3_ids, key=numeric_sort_key),
        "len_all_possible_related_S3_id_list": len(unique_s3_ids),
        "all_possible_related_S2_id_list": sorted(unique_s2_ids, key=numeric_sort_key),
        "len_all_possible_related_S2_id_list": len(unique_s2_ids),
        "all_possible_related_S1_id_list": sorted(unique_s1_ids, key=numeric_sort_key),
        "len_all_possible_related_S1_id_list": len(unique_s1_ids),
        "all_possible_related_l2_id_list": sorted(unique_l2_ids, key=numeric_sort_key),
        "len_all_possible_related_l2_id_list": len(unique_l2_ids),
        "all_related_S4_to_S3": merged_s4_to_s3,
        "all_related_S4_to_S2": merged_s4_to_s2,
        "all_related_S4_to_S1": merged_s4_to_s1,
        "all_related_S4_to_l2": merged_s4_to_l2,
        "per_related_S4_group_result": per_related_group_results,
        "per_input_result": file_results,
        "step13_find_possible_related_l2_info": {
            "input_path": args.input_path,
            "s4_to_s3_path": args.s4_to_s3_path,
            "s3_to_s2_path": args.s3_to_s2_path,
            "s2_to_s1_path": args.s2_to_s1_path,
            "s1_to_l2_path": args.s1_to_l2_path,
            "num_input_entries": len(file_results),
            "num_related_S4_groups": len(per_related_group_results),
            "missing_s4_ids": sorted(missing_s4_ids, key=numeric_sort_key),
            "missing_s3_ids": sorted(missing_s3_ids, key=numeric_sort_key),
            "missing_s2_ids": sorted(missing_s2_ids, key=numeric_sort_key),
            "missing_s1_ids": sorted(missing_s1_ids, key=numeric_sort_key),
        },
    }

    check_info = {
        "num_input_entries": len(file_results),
        "num_related_S4_groups": len(per_related_group_results),
        "num_unique_related_S4": len(unique_s4_ids),
        "num_unique_related_S3": len(unique_s3_ids),
        "num_unique_related_S2": len(unique_s2_ids),
        "num_unique_related_S1": len(unique_s1_ids),
        "num_unique_related_l2": len(unique_l2_ids),
        "missing_s4_ids": sorted(missing_s4_ids, key=numeric_sort_key),
        "missing_s3_ids": sorted(missing_s3_ids, key=numeric_sort_key),
        "missing_s2_ids": sorted(missing_s2_ids, key=numeric_sort_key),
        "missing_s1_ids": sorted(missing_s1_ids, key=numeric_sort_key),
        "s4_source_files": {
            s4_id: sorted(set(paths))
            for s4_id, paths in sorted(s4_source_files.items(), key=lambda x: numeric_sort_key(x[0]))
        },
    }

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    dump_json(os.path.join(save_dir, "possible_related_l2_based_on_related_S4_id.json"), merged_output)
    dump_json(os.path.join(save_dir, "possible_related_l2_based_on_related_S4_id_check_info.json"), check_info)

    print(f"done. num_input_entries={len(file_results)}")
    print(f"num_unique_related_S4={len(unique_s4_ids)}")
    print(f"num_unique_related_l2={len(unique_l2_ids)}")
    print(f"save_dir={args.save_dir}")


if __name__ == "__main__":
    main()
