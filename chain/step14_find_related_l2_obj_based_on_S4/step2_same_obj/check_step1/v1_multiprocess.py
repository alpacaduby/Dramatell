import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

papth0 = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(papth0)
sys.path.append(papth0)
sys.path.append(parent_dir)
sys.path.append(os.path.dirname(parent_dir))
sys.path.append(os.path.dirname(os.path.dirname(parent_dir)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(parent_dir))))

from utils import get_long_path
from v1_multiprocess import (
    build_object_info_map,
    build_prompt_input,
    build_singleton_groups,
    chunk_object_info_map,
    ensure_str_list,
    merge_chunk_group_results,
    normalize_text,
    sort_object_info_map,
    validate_and_normalize_groups,
)


ERROR_MARKERS = [
    "connection error",
    "error code",
    "api request failed",
    "traceback",
]


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def contains_error_marker(value: Any) -> bool:
    text = normalize_text(value).lower()
    if not text:
        return False
    return any(marker in text for marker in ERROR_MARKERS)


def validate_attempt_info(attempt_info: Any) -> str:
    if not isinstance(attempt_info, dict):
        return "invalid_attempt_info"

    bool_fields = [
        "main_call_success",
        "main_parse_success",
        "main_validate_success",
        "format_fix_triggered",
        "format_fix_call_success",
        "format_fix_parse_success",
        "format_fix_validate_success",
        "final_success",
        "fallback_to_singleton",
    ]
    for field in bool_fields:
        if not is_bool(attempt_info.get(field)):
            return f"invalid_attempt_info_{field}"

    if not isinstance(attempt_info.get("main_model", ""), str) or not attempt_info.get("main_model", "").strip():
        return "invalid_attempt_info_main_model"
    if not isinstance(attempt_info.get("format_fix_model", ""), str) or not attempt_info.get("format_fix_model", "").strip():
        return "invalid_attempt_info_format_fix_model"

    error_messages = attempt_info.get("error_messages", [])
    if not isinstance(error_messages, list) or not all(isinstance(x, str) for x in error_messages):
        return "invalid_attempt_info_error_messages"

    return ""


def validate_chunk_output(
    chunk_output: Any,
    chunk_index: int,
    chunk_map: Dict[str, Dict[str, Any]],
) -> str:
    if not isinstance(chunk_output, dict):
        return "invalid_batch_output_row"
    if chunk_output.get("chunk_index") != chunk_index:
        return "chunk_index_mismatch"
    if chunk_output.get("object_count") != len(chunk_map):
        return "chunk_object_count_mismatch"
    if not is_int(chunk_output.get("prompt_len")):
        return "invalid_chunk_prompt_len"

    error = chunk_output.get("error")
    if error is not None and not isinstance(error, str):
        return "invalid_chunk_error"
    if contains_error_marker(error):
        return "chunk_error_contains_error_marker"

    raw_model_output = chunk_output.get("raw_model_output")
    if raw_model_output is not None and not isinstance(raw_model_output, str):
        return "invalid_chunk_raw_model_output"
    if contains_error_marker(raw_model_output):
        return "chunk_raw_model_output_contains_error_marker"

    attempt_info = chunk_output.get("attempt_info")
    reason = validate_attempt_info(attempt_info)
    if reason:
        return reason

    grouped_objects = chunk_output.get("grouped_objects")
    if not isinstance(grouped_objects, list):
        return "invalid_chunk_grouped_objects"

    try:
        normalized_groups = validate_and_normalize_groups(grouped_objects, chunk_map)
    except Exception as exc:
        return f"invalid_chunk_grouped_objects: {exc}"

    if attempt_info.get("fallback_to_singleton"):
        singleton_groups = build_singleton_groups(chunk_map)
        if normalized_groups != singleton_groups:
            return "chunk_fallback_singleton_mismatch"
        return "chunk_fallback_to_singleton"

    if not attempt_info.get("final_success"):
        return "chunk_final_success_false"
    if error not in (None, ""):
        return "unexpected_non_empty_chunk_error"
    if raw_model_output in (None, ""):
        return "missing_chunk_raw_model_output"

    return ""


def validate_output_file(input_path: str, output_path: str) -> str:
    input_data = load_json(input_path)
    if not isinstance(input_data, dict):
        return "invalid_input_json"

    data = load_json(output_path)
    if not isinstance(data, dict):
        return "invalid_output_top_level"

    meta = data.get("meta")
    object_info_map = data.get("object_info_map")
    same_object_groups = data.get("same_object_groups")
    multi_object_groups = data.get("multi_object_groups")
    singleton_groups = data.get("singleton_groups")
    input_info = data.get("step14_step2_same_obj_input_info")
    error_value = data.get("error")

    if not isinstance(meta, dict):
        return "invalid_meta"
    if not isinstance(object_info_map, dict):
        return "invalid_object_info_map"
    if not isinstance(same_object_groups, list):
        return "invalid_same_object_groups"
    if not isinstance(multi_object_groups, list):
        return "invalid_multi_object_groups"
    if not isinstance(singleton_groups, list):
        return "invalid_singleton_groups"
    if not isinstance(input_info, dict):
        return "invalid_step14_step2_same_obj_input_info"
    if error_value is not None and not isinstance(error_value, str):
        return "invalid_error_field"
    if contains_error_marker(error_value):
        return "error_contains_error_marker"
    if normalize_text(error_value):
        return "non_empty_error"

    expected_object_info_map = sort_object_info_map(build_object_info_map(input_data))
    if object_info_map != expected_object_info_map:
        return "object_info_map_mismatch_with_input"

    expected_prompt_input = build_prompt_input(expected_object_info_map)
    if input_info.get("prompt_input") != expected_prompt_input:
        return "prompt_input_mismatch"

    prompt = input_info.get("prompt")
    prompt_len = input_info.get("prompt_len")
    raw_model_output = input_info.get("raw_model_output")
    batch_outputs = input_info.get("batch_outputs")

    if not isinstance(prompt, str):
        return "invalid_prompt"
    if not is_int(prompt_len):
        return "invalid_prompt_len"
    if prompt_len != len(prompt):
        return "prompt_len_mismatch"
    if raw_model_output is not None and not isinstance(raw_model_output, str):
        return "invalid_raw_model_output"
    if raw_model_output not in (None, ""):
        return "unexpected_non_empty_top_level_raw_model_output"
    if not isinstance(batch_outputs, list):
        return "invalid_batch_outputs"

    try:
        normalized_groups = validate_and_normalize_groups(same_object_groups, expected_object_info_map)
    except Exception as exc:
        return f"invalid_same_object_groups: {exc}"

    batch_size = meta.get("batch_size")
    batch_overlap = meta.get("batch_overlap")
    if not is_int(batch_size):
        return "invalid_meta_batch_size"
    if not is_int(batch_overlap):
        return "invalid_meta_batch_overlap"

    try:
        chunk_maps = chunk_object_info_map(expected_object_info_map, batch_size, batch_overlap)
    except Exception as exc:
        return f"invalid_chunk_config: {exc}"

    if len(batch_outputs) != len(chunk_maps):
        return "batch_output_count_mismatch"

    chunk_group_lists: List[List[Dict[str, Any]]] = []
    for chunk_index, chunk_map in enumerate(chunk_maps):
        reason = validate_chunk_output(batch_outputs[chunk_index], chunk_index, chunk_map)
        if reason:
            return reason
        chunk_group_lists.append(batch_outputs[chunk_index]["grouped_objects"])

    merged_groups = merge_chunk_group_results(chunk_group_lists, expected_object_info_map)
    if normalized_groups != merged_groups:
        return "same_object_groups_mismatch_with_batch_outputs"

    expected_multi = [x for x in normalized_groups if len(x.get("same_meaning_objects", [])) > 1]
    expected_singleton = [x for x in normalized_groups if len(x.get("same_meaning_objects", [])) == 1]
    if multi_object_groups != expected_multi:
        return "multi_object_groups_mismatch"
    if singleton_groups != expected_singleton:
        return "singleton_groups_mismatch"

    if not isinstance(meta.get("input_path"), str) or normalize_text(meta.get("input_path")) != normalize_text(input_path):
        return "meta_input_path_mismatch"
    if not isinstance(meta.get("save_path"), str) or os.path.basename(normalize_text(meta.get("save_path"))) != "same_key_object_groups.json":
        return "invalid_meta_save_path"
    if not isinstance(meta.get("model"), str) or not meta.get("model", "").strip():
        return "invalid_meta_model"
    if not isinstance(meta.get("format_fix_model"), str) or not meta.get("format_fix_model", "").strip():
        return "invalid_meta_format_fix_model"
    if not isinstance(meta.get("process_mode"), str) or not meta.get("process_mode", "").strip():
        return "invalid_meta_process_mode"
    if not is_int(meta.get("object_count")):
        return "invalid_meta_object_count"
    if not is_int(meta.get("multi_object_group_count")):
        return "invalid_meta_multi_object_group_count"
    if not is_int(meta.get("singleton_group_count")):
        return "invalid_meta_singleton_group_count"
    if not is_int(meta.get("group_count")):
        return "invalid_meta_group_count"
    if not is_int(meta.get("max_prompt_len")):
        return "invalid_meta_max_prompt_len"
    if not is_int(meta.get("pool_size")):
        return "invalid_meta_pool_size"
    if not is_int(meta.get("chunk_count")):
        return "invalid_meta_chunk_count"
    if not is_int(meta.get("chunk_main_success_count")):
        return "invalid_meta_chunk_main_success_count"
    if not is_int(meta.get("chunk_format_fix_success_count")):
        return "invalid_meta_chunk_format_fix_success_count"
    if not is_int(meta.get("chunk_fallback_singleton_count")):
        return "invalid_meta_chunk_fallback_singleton_count"

    if meta.get("object_count") != len(expected_object_info_map):
        return "meta_object_count_mismatch"
    if meta.get("multi_object_group_count") != len(expected_multi):
        return "meta_multi_object_group_count_mismatch"
    if meta.get("singleton_group_count") != len(expected_singleton):
        return "meta_singleton_group_count_mismatch"
    if meta.get("group_count") != len(normalized_groups):
        return "meta_group_count_mismatch"
    if meta.get("chunk_count") != len(batch_outputs):
        return "meta_chunk_count_mismatch"

    chunk_main_success_count = sum(
        1 for x in batch_outputs if x.get("attempt_info", {}).get("main_validate_success")
    )
    chunk_format_fix_success_count = sum(
        1 for x in batch_outputs if x.get("attempt_info", {}).get("format_fix_validate_success")
    )
    chunk_fallback_singleton_count = sum(
        1 for x in batch_outputs if x.get("attempt_info", {}).get("fallback_to_singleton")
    )
    if meta.get("chunk_main_success_count") != chunk_main_success_count:
        return "meta_chunk_main_success_count_mismatch"
    if meta.get("chunk_format_fix_success_count") != chunk_format_fix_success_count:
        return "meta_chunk_format_fix_success_count_mismatch"
    if meta.get("chunk_fallback_singleton_count") != chunk_fallback_singleton_count:
        return "meta_chunk_fallback_singleton_count_mismatch"

    return ""


def find_bad_files(input_path: str, output_path: str) -> List[Dict[str, str]]:
    if not os.path.exists(get_long_path(output_path)):
        return [{"path": output_path, "reason": "missing_output_file", "error_text": ""}]

    try:
        reason = validate_output_file(input_path, output_path)
    except Exception as exc:
        return [{"path": output_path, "reason": f"json_load_or_validate_error: {exc}", "error_text": ""}]

    if reason:
        return [{"path": output_path, "reason": reason, "error_text": ""}]
    return []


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
    input_path: str,
    output_path: str,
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
        "input_path": input_path,
        "output_path": output_path,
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
        description="Check step14 step2_same_obj v1_multiprocess output, delete bad output, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step1_obj_in_l2_title\v1\key_object_in_l2_title.json"
        ),
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step2_same_obj\v1_multiprocess\claude-sonnet-4-6\same_key_object_groups.json"
        ),
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\zhenhuanzhuan\step14\step2\v1.bat",
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=None,
        help="repo root; if omitted, infer from current file",
    )
    parser.add_argument("--max-rerun-times", type=int, default=1)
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

    input_path = get_long_path(args.input_path)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"input path not found: {args.input_path}")

    dump_json(
        args.report_path,
        {
            "input_path": args.input_path,
            "output_path": args.output_path,
            "total_file_count": 1 if os.path.exists(get_long_path(args.output_path)) else 0,
            "expected_file_count": 1,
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
        bad_files = find_bad_files(args.input_path, args.output_path)

        if not bad_files:
            dump_json(
                args.report_path,
                build_report(args.input_path, args.output_path, bad_files, 1, 1, rerun_count),
            )
            print(
                f"check clean: output_path={args.output_path}, total_deleted={total_deleted}, "
                f"rerun_count={rerun_count}"
            )
            return

        print_bad_files(round_idx, bad_files)
        deleted_now = sum(1 for item in bad_files if os.path.exists(get_long_path(item["path"])))
        delete_files(bad_files)
        total_deleted += deleted_now

        if rerun_count >= args.max_rerun_times:
            bad_files = find_bad_files(args.input_path, args.output_path)
            report = build_report(
                args.input_path,
                args.output_path,
                bad_files,
                1 if os.path.exists(get_long_path(args.output_path)) else 0,
                1,
                rerun_count,
            )
            dump_json(args.report_path, report)

            print(f"dirty_summary: {report['bad_file_count']}/{report['expected_file_count']}")
            if report["bad_file_count"] <= (report["expected_file_count"] / 2):
                print("dirty files remain but ratio is not more than half, continue to next step.")
                raise SystemExit(0)

            print(
                "check failed: bad output was deleted or missing but rerun quota is exhausted. "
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
