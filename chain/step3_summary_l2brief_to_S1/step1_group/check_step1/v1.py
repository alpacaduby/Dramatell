import argparse
import copy
import json
import os
import subprocess
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Set, Tuple

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0)))))

from utils import get_long_path


UPSTREAM_GROUP_MARKER = "分组上游"


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(normalize_text(item) for item in value)
    if isinstance(value, dict):
        return "\n".join(f"{k}: {normalize_text(v)}" for k, v in value.items())
    return str(value)


def list_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for root, _, names in os.walk(get_long_path(input_dir)):
        for name in names:
            if name.endswith(".json"):
                files.append(os.path.join(root, name))
    return sorted(files)


def contains_error_marker(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    if "connection error" in lowered:
        return True
    if "error code" in lowered:
        return True
    if UPSTREAM_GROUP_MARKER in text:
        return True
    return False


def split_dict_v3(data: Dict[int, Dict[str, Any]], chunk_num: int) -> List[Dict[int, Dict[str, Any]]]:
    if chunk_num <= 0:
        raise ValueError("chunk_num must be greater than 0")

    items = list(data.items())
    if not items:
        return []

    if chunk_num >= len(items):
        return [dict(items)]

    result: List[Dict[int, Dict[str, Any]]] = []
    for idx in range(0, len(items), chunk_num):
        result.append(dict(items[idx : idx + chunk_num]))
    return result


def merge_similar_lists(input_list: List[List[int]], threshold: float = 0.5) -> List[List[int]]:
    merged_groups: List[Set[int]] = []
    for target_list in input_list:
        target_set = set(target_list)
        if not target_set:
            continue

        merged = False
        for idx, existing in enumerate(merged_groups):
            union = existing | target_set
            if not union:
                continue
            similarity = len(existing & target_set) / len(union)
            if similarity > threshold:
                merged_groups[idx] = union
                merged = True
                break

        if not merged:
            merged_groups.append(set(target_set))

    return [sorted(group) for group in merged_groups]


def merge_smaller_group(groups: List[List[int]]) -> List[List[int]]:
    merged_groups: List[List[int]] = []
    group_sets = [set(group) for group in groups]
    for i, current_ids in enumerate(group_sets):
        is_subset = False
        for j, other_ids in enumerate(group_sets):
            if i == j:
                continue
            if current_ids.issubset(other_ids):
                is_subset = True
                break
        if not is_subset:
            merged_groups.append(sorted(current_ids))
    return merged_groups


def expand_batch_with_related_ids(
    batch: Dict[int, Dict[str, Any]],
    all_items: Dict[int, Dict[str, Any]],
    reverse_mapping: Dict[str, int],
) -> Dict[int, Dict[str, Any]]:
    expanded_batch = copy.deepcopy(batch)
    current_items = list(expanded_batch.items())
    for _, item in current_items:
        possible_related_ids = item.get("possible_related_l2_id", [])
        possible_related_int_ids: List[int] = []
        for related_l2_id in possible_related_ids:
            related_int_id = reverse_mapping.get(str(related_l2_id))
            if related_int_id is None:
                continue
            possible_related_int_ids.append(related_int_id)
            if related_int_id not in expanded_batch and related_int_id in all_items:
                expanded_batch[related_int_id] = copy.deepcopy(all_items[related_int_id])
        item["possible_related_l2_id_int"] = sorted(set(possible_related_int_ids))
    return {k: expanded_batch[k] for k in sorted(expanded_batch)}


def normalize_int_key_dict(data: Dict[Any, Any]) -> Dict[int, Any]:
    result: Dict[int, Any] = {}
    for key, value in data.items():
        result[int(key)] = value
    return result


def normalize_str_value_dict(data: Dict[Any, Any]) -> Dict[int, str]:
    result: Dict[int, str] = {}
    for key, value in data.items():
        result[int(key)] = str(value)
    return result


def build_expected_batch_names(
    l2_brief_path: str,
    chunk_num: int,
    similar_threshold: float,
) -> List[str]:
    l2_info = load_json(l2_brief_path)
    process_l2_info_list = normalize_int_key_dict(l2_info["l2_brief_info_for_prompt"])
    key_int_id_value_l2_id_dict = normalize_str_value_dict(l2_info["l2_brief_mapping"])
    reverse_mapping = {v: k for k, v in key_int_id_value_l2_id_dict.items()}

    initial_batches = split_dict_v3(process_l2_info_list, chunk_num=chunk_num)
    expanded_batches = [
        expand_batch_with_related_ids(
            batch=batch,
            all_items=process_l2_info_list,
            reverse_mapping=reverse_mapping,
        )
        for batch in initial_batches
    ]
    batch_id_groups = [list(batch.keys()) for batch in expanded_batches]
    merged_id_groups = merge_similar_lists(batch_id_groups, threshold=similar_threshold)
    merged_id_groups = merge_smaller_group(merged_id_groups)
    return [f"batch_{idx}.json" for idx, _ in enumerate(merged_id_groups)]


def build_missing_file_items(expected_names: List[str], input_dir: str) -> List[Dict[str, str]]:
    existing_names = {os.path.basename(path) for path in list_json_files(input_dir)}
    missing_names = [name for name in expected_names if name not in existing_names]
    return [
        {
            "path": os.path.join(input_dir, name),
            "reason": "missing_output_file",
            "error_text": "",
        }
        for name in missing_names
    ]


def parse_int_list(values: Any) -> Tuple[List[int], List[Any]]:
    parsed: List[int] = []
    bad_values: List[Any] = []

    if not isinstance(values, list):
        values = [values]

    for value in values:
        try:
            parsed.append(int(value))
        except (TypeError, ValueError):
            bad_values.append(value)
    return parsed, bad_values


def validate_batch_file(path: str) -> Tuple[str, str]:
    data = load_json(path)
    if not isinstance(data, dict):
        return "invalid_top_level", "top-level json must be object"

    error_text = normalize_text(
        {
            "error": data.get("error", ""),
            "raw_model_output": data.get("raw_model_output", ""),
            "related_l2_id_list": data.get("related_l2_id_list", ""),
            "summary_S1": data.get("summary_S1", ""),
        }
    )
    if contains_error_marker(error_text):
        return "contains_error_marker", error_text

    related_items = data.get("related_l2_id_list")
    summary_items = data.get("summary_S1")
    input_info = data.get("input_info_summary_S1")

    if not isinstance(input_info, dict):
        return "missing_input_info_summary_S1", ""
    if not isinstance(related_items, list) or not related_items:
        return "invalid_related_l2_id_list", normalize_text(related_items)
    if not isinstance(summary_items, list) or len(summary_items) != len(related_items):
        return "invalid_summary_S1", normalize_text(summary_items)

    l2_brief_info_part = input_info.get("l2_brief_info_part", {})
    mapping_part = input_info.get("key_int_id_value_l2_id_dict_part", {})
    if not isinstance(l2_brief_info_part, dict) or not l2_brief_info_part:
        return "invalid_l2_brief_info_part", ""
    if not isinstance(mapping_part, dict) or not mapping_part:
        return "invalid_key_mapping_part", ""

    allowed_caption_ids = {int(key) for key in l2_brief_info_part.keys()}
    covered_caption_ids: Set[int] = set()

    for item in related_items:
        if not isinstance(item, dict):
            return "invalid_group_item", normalize_text(item)

        title = normalize_text(item.get("title", "")).strip()
        summary_brief = normalize_text(item.get("summary_brief", "")).strip()
        if not title:
            return "empty_title", normalize_text(item)
        if not summary_brief:
            return "empty_summary_brief", normalize_text(item)

        caption_ids, bad_values = parse_int_list(item.get("caption_id", []))
        if bad_values:
            return "invalid_caption_id_value", normalize_text(bad_values)
        if not caption_ids:
            return "empty_caption_id", normalize_text(item)

        invalid_ids = sorted(set(caption_ids) - allowed_caption_ids)
        if invalid_ids:
            return "caption_id_out_of_current_batch", normalize_text(invalid_ids)

        covered_caption_ids.update(caption_ids)

    missing_covered_ids = sorted(allowed_caption_ids - covered_caption_ids)
    if missing_covered_ids:
        return "missing_caption_ids_in_groups", normalize_text(missing_covered_ids)

    for item in summary_items:
        if not isinstance(item, dict):
            return "invalid_decorated_summary_item", normalize_text(item)
        decorated_ids, bad_values = parse_int_list(item.get("from_l2_brief_caption_id", []))
        if bad_values:
            return "invalid_decorated_caption_id_value", normalize_text(bad_values)
        if decorated_ids:
            invalid_ids = sorted(set(decorated_ids) - allowed_caption_ids)
            if invalid_ids:
                return "decorated_caption_id_out_of_current_batch", normalize_text(invalid_ids)

    return "", ""


def find_bad_files(input_dir: str) -> List[Dict[str, str]]:
    bad_files: List[Dict[str, str]] = []
    for path in list_json_files(input_dir):
        try:
            reason, error_text = validate_batch_file(path)
        except Exception as e:
            bad_files.append(
                {
                    "path": path,
                    "reason": f"json_load_or_validate_error: {e}",
                    "error_text": "",
                }
            )
            continue

        if reason:
            bad_files.append(
                {
                    "path": path,
                    "reason": reason,
                    "error_text": error_text,
                }
            )
    return bad_files


def delete_files(items: List[Dict[str, str]]) -> None:
    for item in items:
        path = item["path"]
        if os.path.exists(get_long_path(path)):
            os.remove(get_long_path(path))


def rerun_bat(root_dir: str, bat_path: str) -> int:
    full_bat_path = bat_path
    if not os.path.isabs(full_bat_path):
        full_bat_path = os.path.join(root_dir, bat_path)

    if not os.path.exists(get_long_path(full_bat_path)):
        raise FileNotFoundError(f"rerun bat not found: {full_bat_path}")

    completed = subprocess.run(
        ["cmd", "/c", full_bat_path],
        cwd=get_long_path(root_dir),
        check=False,
    )
    return int(completed.returncode)


def print_bad_files(round_idx: int, bad_files: List[Dict[str, str]]) -> None:
    print(f"[round {round_idx}] bad_file_count={len(bad_files)}")
    for item in bad_files:
        print(f"delete_or_missing: {item['path']} | reason={item['reason']}")


def build_report(
    input_dir: str,
    l2_brief_path: str,
    bad_files: List[Dict[str, str]],
    total_file_count: int,
    expected_file_count: int,
    rerun_count: int,
) -> Dict[str, Any]:
    unique_error_texts = sorted(
        {
            item.get("error_text", "").strip()
            for item in bad_files
            if str(item.get("error_text", "")).strip()
        }
    )
    return {
        "input_dir": input_dir,
        "l2_brief_path": l2_brief_path,
        "total_file_count": total_file_count,
        "expected_file_count": expected_file_count,
        "bad_file_count": len(bad_files),
        "rerun_count": rerun_count,
        "bad_ratio": (len(bad_files) / expected_file_count) if expected_file_count else 0.0,
        "bad_files": bad_files,
        "unique_error_texts": unique_error_texts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check step3 step1 outputs, delete bad files, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025"
            r"\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog"
            r"\chunk_num_2\merge_similar_thresh_0.7\gpt-5.3-chat-latest"
        ),
    )
    parser.add_argument(
        "--l2-brief-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025"
            r"\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"
        ),
    )
    parser.add_argument(
        "--chunk-num",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--similar-threshold",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\renshijian\step3\step1\find_related_l2_overlap_woPossibleRelatedId_complete.bat",
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=None,
        help="repo root; if omitted, infer from current file",
    )
    parser.add_argument(
        "--max-rerun-times",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default=os.path.join(papth0, "last_check_report.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir
    if root_dir is None:
        root_dir = os.path.abspath(os.path.join(papth0, "..", "..", "..", "..", ".."))

    input_dir = get_long_path(args.input_dir)
    l2_brief_path = get_long_path(args.l2_brief_path)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")
    if not os.path.isfile(l2_brief_path):
        raise FileNotFoundError(f"l2 brief path not found: {args.l2_brief_path}")

    expected_names = build_expected_batch_names(
        args.l2_brief_path,
        chunk_num=args.chunk_num,
        similar_threshold=args.similar_threshold,
    )

    dump_json(
        args.report_path,
        {
            "input_dir": args.input_dir,
            "l2_brief_path": args.l2_brief_path,
            "total_file_count": len(list_json_files(args.input_dir)),
            "expected_file_count": len(expected_names),
            "bad_file_count": 0,
            "rerun_count": 0,
            "bad_ratio": 0.0,
            "bad_files": [],
            "unique_error_texts": [],
        },
    )

    rerun_count = 0
    total_deleted = 0

    while True:
        round_idx = rerun_count + 1
        bad_files = find_bad_files(args.input_dir)
        missing_items = build_missing_file_items(expected_names, args.input_dir)
        all_bad_files = bad_files + missing_items
        total_file_count = len(list_json_files(args.input_dir))

        if not all_bad_files:
            dump_json(
                args.report_path,
                build_report(
                    args.input_dir,
                    args.l2_brief_path,
                    all_bad_files,
                    total_file_count,
                    len(expected_names),
                    rerun_count,
                ),
            )
            print(
                f"check clean: input_dir={args.input_dir}, total_deleted={total_deleted}, "
                f"rerun_count={rerun_count}"
            )
            return

        print_bad_files(round_idx, all_bad_files)
        delete_files(bad_files)
        total_deleted += len(bad_files)

        if rerun_count >= args.max_rerun_times:
            bad_files = find_bad_files(args.input_dir)
            missing_items = build_missing_file_items(expected_names, args.input_dir)
            all_bad_files = bad_files + missing_items
            total_file_count = len(list_json_files(args.input_dir))
            report = build_report(
                args.input_dir,
                args.l2_brief_path,
                all_bad_files,
                total_file_count,
                len(expected_names),
                rerun_count,
            )
            dump_json(args.report_path, report)

            print(f"dirty_summary: {report['bad_file_count']}/{report['expected_file_count']}")
            if report["unique_error_texts"]:
                print("dirty_errors:")
                for idx, error_text in enumerate(report["unique_error_texts"], start=1):
                    print(f"[{idx}] {error_text}")

            if report["bad_file_count"] <= (report["expected_file_count"] / 2):
                print("dirty files remain but ratio is not more than half, continue to next step.")
                raise SystemExit(0)

            print(
                "check failed: bad files were deleted or missing but rerun quota is exhausted. "
                f"total_deleted={total_deleted}, rerun_count={rerun_count}"
            )
            raise SystemExit(3)

        rerun_count += 1
        print(f"rerun producer bat: {args.rerun_bat} | rerun_count={rerun_count}")
        return_code = rerun_bat(root_dir, args.rerun_bat)
        if return_code != 0:
            print(f"rerun failed: return_code={return_code}")
            raise SystemExit(return_code)


if __name__ == "__main__":
    main()
