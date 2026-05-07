import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Set

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0)))))

from utils import get_long_path


UPSTREAM_GROUP_MARKER = "\u5206\u7ec4\u4e0a\u6e38"
GROUP_FILE_RE = re.compile(r"^group_(\d+)\.json$", re.IGNORECASE)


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


def parse_expected_ids(input_path: str) -> List[str]:
    data = load_json(input_path)
    if not isinstance(data, list):
        raise TypeError(f"input file must be list: {input_path}")
    return [str(idx) for idx, _ in enumerate(data)]


def collect_existing_ids(input_dir: str) -> List[str]:
    ids: List[str] = []
    for path in list_json_files(input_dir):
        match = GROUP_FILE_RE.match(os.path.basename(path))
        if match:
            ids.append(match.group(1))
    return sorted(set(ids), key=lambda x: int(x))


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


def is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def is_int_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, int) for x in value)


def validate_merged_item(item: Any) -> str:
    if not isinstance(item, dict):
        return "merged_item_not_dict"

    merged_title = normalize_text(item.get("merged_title", "")).strip()
    from_title_id = item.get("from_title_id", [])
    from_title_item = item.get("from_title_item", [])
    from_l2_id_list = item.get("from_l2_id_list", [])
    from_l2_caption = item.get("from_l2_caption", {})

    if not merged_title:
        return "empty_merged_title"
    if contains_error_marker(merged_title):
        return "merged_title_contains_error_marker"
    if not is_int_list(from_title_id) or not from_title_id:
        return "invalid_from_title_id"
    if not isinstance(from_title_item, list):
        return "invalid_from_title_item"
    if not is_str_list(from_l2_id_list):
        return "invalid_from_l2_id_list"
    if not isinstance(from_l2_caption, dict):
        return "invalid_from_l2_caption"

    for title_item in from_title_item:
        if not isinstance(title_item, dict):
            return "invalid_from_title_item_row"
        if not isinstance(title_item.get("title_id"), int):
            return "invalid_from_title_item_title_id"
        if not normalize_text(title_item.get("title", "")).strip():
            return "empty_from_title_item_title"
        if not is_str_list(title_item.get("from_l2_id_list", [])):
            return "invalid_from_title_item_from_l2_id_list"

    for k, v in from_l2_caption.items():
        if not str(k).strip():
            return "empty_from_l2_caption_key"
        if not isinstance(v, str):
            return "invalid_from_l2_caption_value"

    return ""


def validate_group_file(path: str) -> str:
    data = load_json(path)
    if not isinstance(data, dict):
        return "invalid_top_level"

    match = GROUP_FILE_RE.match(os.path.basename(path))
    if not match:
        return "invalid_file_name"
    file_group_idx = int(match.group(1))

    group_index = data.get("group_index")
    related_s4_id_list = data.get("related_S4_id_list", [])
    possible_related_l2_id_list = data.get("possible_related_l2_id_list", [])
    missing_related_s4_id_list = data.get("missing_related_S4_id_list", [])
    previous_title_list = data.get("previous_title_list", [])
    previous_title_item = data.get("previous_title_item", [])
    merged_previous_title_list = data.get("merged_previous_title_list", [])
    input_info = data.get("step13_step1_3_input_info_brief_title")
    error_value = data.get("error")
    raw_model_output = data.get("raw_model_output")
    parsed_model_output = data.get("parsed_model_output")
    is_skipped = data.get("is_skipped")
    skip_reason = data.get("skip_reason")

    if group_index != file_group_idx:
        return "group_index_mismatch"
    if not is_str_list(related_s4_id_list):
        return "invalid_related_S4_id_list"
    if not is_str_list(possible_related_l2_id_list):
        return "invalid_possible_related_l2_id_list"
    if not is_str_list(missing_related_s4_id_list):
        return "invalid_missing_related_S4_id_list"
    if not is_str_list(previous_title_list):
        return "invalid_previous_title_list"
    if not isinstance(previous_title_item, list):
        return "invalid_previous_title_item"
    if not isinstance(merged_previous_title_list, list):
        return "invalid_merged_previous_title_list"
    if not isinstance(input_info, dict):
        return "missing_step13_step1_3_input_info_brief_title"
    if not isinstance(is_skipped, bool):
        return "invalid_is_skipped"
    if error_value is not None and not isinstance(error_value, str):
        return "invalid_error_field"
    if raw_model_output is not None and not isinstance(raw_model_output, str):
        return "invalid_raw_model_output"

    if contains_error_marker(normalize_text(raw_model_output)):
        return "raw_model_output_contains_error_marker"
    if contains_error_marker(normalize_text(parsed_model_output)):
        return "parsed_model_output_contains_error_marker"
    if contains_error_marker(normalize_text(error_value)):
        return "error_contains_error_marker"

    if normalize_text(error_value).strip():
        return "non_empty_error"

    prompt = input_info.get("prompt", "")
    prompt_len = input_info.get("prompt_len")
    max_prompt_len = input_info.get("max_prompt_len")
    model = input_info.get("model", "")

    if not isinstance(prompt, str):
        return "invalid_prompt"
    if not isinstance(prompt_len, int):
        return "invalid_prompt_len"
    if not isinstance(max_prompt_len, int):
        return "invalid_max_prompt_len"
    if not isinstance(model, str) or not model.strip():
        return "invalid_model"

    for row in previous_title_item:
        if not isinstance(row, dict):
            return "invalid_previous_title_item_row"
        if not isinstance(row.get("title_id"), int):
            return "invalid_previous_title_item_title_id"
        if not normalize_text(row.get("title", "")).strip():
            return "empty_previous_title_item_title"
        if not is_str_list(row.get("from_l2_id_list", [])):
            return "invalid_previous_title_item_from_l2_id_list"

    if is_skipped:
        if not normalize_text(skip_reason).strip():
            return "missing_skip_reason"
    else:
        if skip_reason not in (None, ""):
            return "unexpected_skip_reason"
        if raw_model_output in (None, ""):
            return "missing_raw_model_output"

    for item in merged_previous_title_list:
        reason = validate_merged_item(item)
        if reason:
            return reason

    return ""


def find_bad_files(input_dir: str) -> List[Dict[str, str]]:
    bad_files: List[Dict[str, str]] = []

    for path in list_json_files(input_dir):
        try:
            reason = validate_group_file(path)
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
                    "error_text": "",
                }
            )

    return bad_files


def build_missing_file_items(expected_ids: List[str], existing_ids: List[str], input_dir: str) -> List[Dict[str, str]]:
    expected_set: Set[str] = set(expected_ids)
    existing_set: Set[str] = set(existing_ids)
    missing_ids = sorted(expected_set - existing_set, key=lambda x: int(x))
    return [
        {
            "path": os.path.join(input_dir, f"group_{idx}.json"),
            "reason": "missing_output_file",
            "error_text": "",
        }
        for idx in missing_ids
    ]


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
    input_path: str,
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
        "input_path": input_path,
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
        description="Check step13 step1_3 brief_title outputs, delete bad files, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_3_brief_title\v1\gpt-5.3-chat-latest"
        ),
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step7_find_related_S4\step2_merge_group\chunk_size_40000_overlap_10000\v3\step2_sorted_by_first\step2_0.7_1.7_0.8"
            r"\merged_related_S4_info.json"
        ),
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\zhenhuanzhuan\step13\step1_4\v1.bat",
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
    input_path = get_long_path(args.input_path)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"input path not found: {args.input_path}")

    expected_ids = parse_expected_ids(args.input_path)
    dump_json(
        args.report_path,
        {
            "input_dir": args.input_dir,
            "input_path": args.input_path,
            "total_file_count": len(list_json_files(args.input_dir)),
            "expected_file_count": len(expected_ids),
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
        existing_ids = collect_existing_ids(args.input_dir)
        bad_files = find_bad_files(args.input_dir)
        missing_items = build_missing_file_items(expected_ids, existing_ids, args.input_dir)
        all_bad_files = bad_files + missing_items

        if not all_bad_files:
            dump_json(
                args.report_path,
                build_report(args.input_dir, args.input_path, all_bad_files, len(existing_ids), len(expected_ids), rerun_count),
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
            existing_ids = collect_existing_ids(args.input_dir)
            bad_files = find_bad_files(args.input_dir)
            missing_items = build_missing_file_items(expected_ids, existing_ids, args.input_dir)
            all_bad_files = bad_files + missing_items
            report = build_report(
                args.input_dir,
                args.input_path,
                all_bad_files,
                len(existing_ids),
                len(expected_ids),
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
