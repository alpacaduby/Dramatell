import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0)))))

from utils import get_long_path


UPSTREAM_GROUP_MARKER = "\u5206\u7ec4\u4e0a\u6e38"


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


def id_sort_key(value: str) -> Tuple[int, Any]:
    text = normalize_text(value).strip()
    if text.isdigit():
        return 0, int(text)
    nums = re.findall(r"\d+", text)
    if nums:
        return 1, int(nums[-1]), text
    return 2, text


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        raw_list = values
    elif values in (None, ""):
        raw_list = []
    else:
        raw_list = [values]

    out: List[str] = []
    seen: Set[str] = set()
    for value in raw_list:
        text = normalize_text(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return sorted(out, key=id_sort_key)


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def collect_group_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    files: List[str] = []
    for cur_root, _, names in os.walk(root):
        for name in names:
            if name.startswith("group_") and name.endswith(".json"):
                files.append(os.path.join(cur_root, name))
    return sorted(files)


def extract_related_l3_items(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)
    related_l3_id_list = data.get("related_l3_id_list", [])
    if not isinstance(related_l3_id_list, list):
        return []

    out: List[Dict[str, Any]] = []
    for item in related_l3_id_list:
        if not isinstance(item, dict):
            continue

        title = normalize_text(item.get("title", "")).strip()
        caption_id = normalize_id_list(item.get("caption_id", []))
        summary_brief = normalize_text(item.get("summary_brief", "")).strip()
        if not title:
            continue

        out.append(
            {
                "title": title,
                "caption_id": caption_id,
                "summary_brief": summary_brief,
            }
        )
    return out


def merge_exact_title_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for item in items:
        title = item["title"]
        bucket = grouped.setdefault(
            title,
            {
                "title": title,
                "caption_id_set": set(),
                "summary_brief_list": [],
                "source_item_count": 0,
            },
        )
        bucket["caption_id_set"].update(item.get("caption_id", []))
        summary_brief = normalize_text(item.get("summary_brief", "")).strip()
        if summary_brief:
            bucket["summary_brief_list"].append(summary_brief)
        bucket["source_item_count"] += 1

    merged: List[Dict[str, Any]] = []
    for title, bucket in grouped.items():
        merged.append(
            {
                "title": title,
                "caption_id": sorted(bucket["caption_id_set"], key=id_sort_key),
                "summary_brief_list": deduplicate_preserve_order(bucket["summary_brief_list"]),
                "source_item_count": bucket["source_item_count"],
            }
        )
    merged.sort(key=lambda x: x["title"])
    return merged


def build_expected_stats(input_dir: str) -> Dict[str, Any]:
    group_files = collect_group_files(input_dir)
    all_items: List[Dict[str, Any]] = []
    for path in group_files:
        all_items.extend(extract_related_l3_items(path))

    if not group_files:
        raise ValueError(f"no group_*.json found under: {input_dir}")
    if not all_items:
        raise ValueError("no valid related_l3_id_list items found")

    exact_merged_items = merge_exact_title_items(all_items)
    exact_title_map = {
        item["title"]: {
            "caption_id": item["caption_id"],
            "summary_brief_list": item["summary_brief_list"],
            "source_item_count": item["source_item_count"],
        }
        for item in exact_merged_items
    }
    exact_title_set = set(exact_title_map.keys())
    all_caption_ids = sorted(
        {caption_id for item in exact_merged_items for caption_id in item["caption_id"]},
        key=id_sort_key,
    )
    return {
        "group_files": group_files,
        "raw_item_count": len(all_items),
        "exact_merged_items": exact_merged_items,
        "exact_title_map": exact_title_map,
        "exact_title_set": exact_title_set,
        "all_caption_ids": all_caption_ids,
    }


def validate_meta(meta: Any, expected_input_dir: str, expected_output_path: str, expected_stats: Dict[str, Any]) -> str:
    if not isinstance(meta, dict):
        return "invalid_meta"

    required_int_fields = {
        "group_file_count": len(expected_stats["group_files"]),
        "raw_item_count": expected_stats["raw_item_count"],
        "exact_title_count": len(expected_stats["exact_merged_items"]),
        "batch_size": -1,
    }
    for key, expected_value in required_int_fields.items():
        if meta.get(key) != expected_value:
            return f"meta_{key}_mismatch"

    if normalize_text(meta.get("input_dir", "")).strip() != expected_input_dir:
        return "meta_input_dir_mismatch"
    meta_save_path = normalize_text(meta.get("save_path", "")).strip()
    if not meta_save_path:
        return "meta_save_path_empty"
    if os.path.basename(meta_save_path) != os.path.basename(expected_output_path):
        return "meta_save_path_basename_mismatch"
    if not normalize_text(meta.get("model", "")).strip():
        return "meta_model_empty"
    if not isinstance(meta.get("disable_llm", None), bool):
        return "meta_disable_llm_invalid"
    if meta.get("batch_mode") != "all_in_one":
        return "meta_batch_mode_invalid"
    return ""


def validate_input_snapshot(snapshot: Any, expected_stats: Dict[str, Any]) -> str:
    if not isinstance(snapshot, dict):
        return "invalid_input_snapshot"

    exact_items = snapshot.get("exact_merged_items")
    if not isinstance(exact_items, list):
        return "invalid_input_snapshot_exact_merged_items"
    if len(exact_items) != len(expected_stats["exact_merged_items"]):
        return "input_snapshot_exact_title_count_mismatch"

    seen_titles: Set[str] = set()
    for item in exact_items:
        if not isinstance(item, dict):
            return "input_snapshot_item_not_dict"
        title = normalize_text(item.get("title", "")).strip()
        if not title:
            return "input_snapshot_empty_title"
        if title in seen_titles:
            return "input_snapshot_duplicate_title"
        seen_titles.add(title)

        if title not in expected_stats["exact_title_map"]:
            return "input_snapshot_unknown_title"

        expected_item = expected_stats["exact_title_map"][title]
        caption_id = normalize_id_list(item.get("caption_id", []))
        if caption_id != expected_item["caption_id"]:
            return "input_snapshot_caption_id_mismatch"

        summary_brief_list = item.get("summary_brief_list", [])
        if not isinstance(summary_brief_list, list):
            return "input_snapshot_invalid_summary_brief_list"
        normalized_summary_brief_list = [
            normalize_text(x).strip() for x in summary_brief_list if normalize_text(x).strip()
        ]
        if normalized_summary_brief_list != expected_item["summary_brief_list"]:
            return "input_snapshot_summary_brief_list_mismatch"

        source_item_count = item.get("source_item_count")
        if source_item_count != expected_item["source_item_count"]:
            return "input_snapshot_source_item_count_mismatch"

    return ""


def validate_parse_status(parse_status: Any, disable_llm: bool) -> str:
    if not isinstance(parse_status, dict):
        return "invalid_parse_status"
    if not isinstance(parse_status.get("json_parse_success", None), bool):
        return "invalid_json_parse_success"
    if not isinstance(parse_status.get("validation_success", None), bool):
        return "invalid_validation_success"
    if disable_llm:
        if not parse_status.get("json_parse_success", False):
            return "disable_llm_json_parse_success_false"
        if not parse_status.get("validation_success", False):
            return "disable_llm_validation_success_false"
    return ""


def validate_llm_result_debug(debug_info: Any, disable_llm: bool) -> str:
    if not isinstance(debug_info, dict):
        return "invalid_llm_result_debug"

    reason = validate_parse_status(debug_info.get("parse_status"), disable_llm)
    if reason:
        return reason

    parse_error = debug_info.get("parse_error")
    validation_error = debug_info.get("validation_error")
    if disable_llm:
        if parse_error not in (None, ""):
            return "disable_llm_parse_error_not_empty"
        if validation_error not in (None, ""):
            return "disable_llm_validation_error_not_empty"
    else:
        if debug_info["parse_status"].get("json_parse_success") is not True:
            return "json_parse_success_false"
        if debug_info["parse_status"].get("validation_success") is not True:
            return "validation_success_false"
        if parse_error not in (None, ""):
            return "parse_error_not_empty"
        if validation_error not in (None, ""):
            return "validation_error_not_empty"

    for key in ("raw_model_output", "json_payload_candidate", "parsed_model_output", "validation_debug"):
        if contains_error_marker(normalize_text(debug_info.get(key))):
            return f"{key}_contains_error_marker"
    return ""


def validate_batch_outputs(batch_outputs: Any, exact_title_count: int) -> str:
    if not isinstance(batch_outputs, list) or len(batch_outputs) != 1:
        return "invalid_batch_outputs"

    batch_output = batch_outputs[0]
    if not isinstance(batch_output, dict):
        return "invalid_batch_output_item"

    if batch_output.get("batch_index") != 0:
        return "batch_index_invalid"
    if batch_output.get("batch_mode") != "all_in_one":
        return "batch_mode_invalid"
    if batch_output.get("batch_size") != -1:
        return "batch_size_invalid"
    if batch_output.get("actual_batch_item_count") != exact_title_count:
        return "actual_batch_item_count_mismatch"
    if not isinstance(batch_output.get("prompt_len"), int):
        return "prompt_len_invalid"

    parse_status = batch_output.get("parse_status")
    if not isinstance(parse_status, dict):
        return "batch_output_parse_status_invalid"
    for key in ("json_parse_success", "validation_success"):
        if not isinstance(parse_status.get(key, None), bool):
            return f"batch_output_{key}_invalid"

    for key in (
        "raw_model_output",
        "json_payload_candidate",
        "parsed_model_output",
        "parse_error",
        "validation_error",
        "validation_debug",
        "title_groups",
        "similar_title_l3_ids",
        "prompt",
    ):
        if contains_error_marker(normalize_text(batch_output.get(key))):
            return f"batch_output_{key}_contains_error_marker"

    if not isinstance(batch_output.get("title_groups"), list):
        return "batch_output_title_groups_invalid"
    if not isinstance(batch_output.get("similar_title_l3_ids"), list):
        return "batch_output_similar_title_l3_ids_invalid"
    return ""


def validate_final_outputs(
    data: Dict[str, Any],
    expected_stats: Dict[str, Any],
) -> str:
    final_groups = data.get("final_title_groups")
    final_similar = data.get("final_similar_title_l3_ids")
    if not isinstance(final_groups, list):
        return "invalid_final_title_groups"
    if not isinstance(final_similar, list):
        return "invalid_final_similar_title_l3_ids"
    if len(final_groups) != len(final_similar):
        return "final_group_count_mismatch"

    covered_titles: Set[str] = set()
    covered_caption_ids: Set[str] = set()

    for idx, group in enumerate(final_groups):
        if not isinstance(group, list) or not group:
            return "invalid_final_title_group_item"
        if idx >= len(final_similar):
            return "missing_final_similar_group_item"
        similar_item = final_similar[idx]
        if not isinstance(similar_item, dict):
            return "invalid_final_similar_group_dict"

        titles = similar_item.get("titles")
        related_l3_ids = similar_item.get("related_l3_ids")
        if not isinstance(titles, list) or not titles:
            return "invalid_final_similar_titles"
        if not isinstance(related_l3_ids, list):
            return "invalid_final_similar_related_l3_ids"

        normalized_group_titles = [normalize_text(x).strip() for x in group]
        normalized_similar_titles = [normalize_text(x).strip() for x in titles]
        if any(not x for x in normalized_group_titles):
            return "empty_final_group_title"
        if normalized_group_titles != normalized_similar_titles:
            return "final_group_titles_mismatch"

        expected_caption_ids: List[str] = []
        for title in normalized_group_titles:
            if title in covered_titles:
                return "duplicate_title_across_final_groups"
            covered_titles.add(title)
            if title not in expected_stats["exact_title_map"]:
                return "unknown_title_in_final_groups"
            expected_caption_ids.extend(expected_stats["exact_title_map"][title]["caption_id"])

        expected_caption_ids = deduplicate_preserve_order(expected_caption_ids)
        normalized_related_l3_ids = []
        seen_caption_ids: Set[str] = set()
        for value in related_l3_ids:
            text = normalize_text(value).strip()
            if not text:
                return "empty_related_l3_id"
            if text in seen_caption_ids:
                continue
            seen_caption_ids.add(text)
            normalized_related_l3_ids.append(text)

        if normalized_related_l3_ids != expected_caption_ids:
            return "related_l3_ids_mismatch"

        for caption_id in normalized_related_l3_ids:
            if caption_id not in expected_stats["all_caption_ids"]:
                return "unknown_related_l3_id"
            covered_caption_ids.add(caption_id)

    if covered_titles != expected_stats["exact_title_set"]:
        return "final_groups_do_not_cover_all_titles"
    if covered_caption_ids != set(expected_stats["all_caption_ids"]):
        return "final_groups_do_not_cover_all_caption_ids"
    return ""


def build_bad_file_item(path: str, reason: str, error_text: str = "") -> Dict[str, str]:
    return {
        "path": path,
        "reason": reason,
        "error_text": error_text,
    }


def validate_output_file(output_path: str, input_dir: str) -> Tuple[str, str]:
    expected_stats = build_expected_stats(input_dir)
    data = load_json(output_path)
    if not isinstance(data, dict):
        return "invalid_top_level", "top-level json must be object"

    meta = data.get("meta")
    expected_output_path = output_path.replace("/", "\\")
    reason = validate_meta(meta, input_dir, expected_output_path, expected_stats)
    if reason:
        return reason, ""

    reason = validate_input_snapshot(data.get("input_snapshot"), expected_stats)
    if reason:
        return reason, ""

    disable_llm = bool(meta.get("disable_llm", False))

    reason = validate_llm_result_debug(data.get("llm_result_debug"), disable_llm)
    if reason:
        return reason, normalize_text(data.get("llm_result_debug"))

    reason = validate_batch_outputs(data.get("batch_outputs"), len(expected_stats["exact_merged_items"]))
    if reason:
        return reason, normalize_text(data.get("batch_outputs"))

    reason = validate_final_outputs(data, expected_stats)
    if reason:
        return reason, ""

    return "", ""


def delete_file(path: str) -> None:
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
    output_path: str,
    bad_files: List[Dict[str, str]],
    output_exists: bool,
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
        "output_path": output_path,
        "total_file_count": 1 if output_exists else 0,
        "expected_file_count": 1,
        "bad_file_count": len(bad_files),
        "rerun_count": rerun_count,
        "bad_ratio": float(len(bad_files)),
        "bad_files": bad_files,
        "unique_error_texts": unique_error_texts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check step13 step1_8 merged person relation output, delete bad file, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_2_find_related_l3\v1_short_with_brief_title_personfirst_refine\gemini-3.1-pro-preview"
        ),
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v3\similar_title_l3_ids_person\gpt-5.3-chat-latest.json"
        ),
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\zhenhuanzhuan\step13\step1_8\v1.bat",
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


def collect_bad_files(output_path: str, input_dir: str) -> List[Dict[str, str]]:
    if not os.path.exists(get_long_path(output_path)):
        return [build_bad_file_item(output_path, "missing_output_file", "")]

    try:
        reason, error_text = validate_output_file(output_path, input_dir)
    except Exception as exc:
        return [build_bad_file_item(output_path, f"json_load_or_validate_error: {exc}", "")]

    if reason:
        return [build_bad_file_item(output_path, reason, error_text)]
    return []


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir
    if root_dir is None:
        root_dir = os.path.abspath(os.path.join(papth0, "..", "..", "..", "..", ".."))

    if not os.path.isdir(get_long_path(args.input_dir)):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")

    dump_json(
        args.report_path,
        {
            "input_dir": args.input_dir,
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
        bad_files = collect_bad_files(args.output_path, args.input_dir)

        if not bad_files:
            dump_json(
                args.report_path,
                build_report(
                    args.input_dir,
                    args.output_path,
                    bad_files,
                    os.path.exists(get_long_path(args.output_path)),
                    rerun_count,
                ),
            )
            print(
                f"check clean: output_path={args.output_path}, total_deleted={total_deleted}, "
                f"rerun_count={rerun_count}"
            )
            return

        print_bad_files(round_idx, bad_files)
        for item in bad_files:
            if item["reason"] != "missing_output_file":
                delete_file(item["path"])
                total_deleted += 1

        if rerun_count >= args.max_rerun_times:
            bad_files = collect_bad_files(args.output_path, args.input_dir)
            report = build_report(
                args.input_dir,
                args.output_path,
                bad_files,
                os.path.exists(get_long_path(args.output_path)),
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
                "check failed: bad file was deleted or missing but rerun quota is exhausted. "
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
