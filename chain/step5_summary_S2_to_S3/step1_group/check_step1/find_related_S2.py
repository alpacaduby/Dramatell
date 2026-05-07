import argparse
import copy
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Set, Tuple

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


def load_summary_s2_from_dir(input_dir: str) -> Dict[int, Dict[str, Any]]:
    result: Dict[int, Dict[str, Any]] = {}
    for path in list_json_files(input_dir):
        name = os.path.splitext(os.path.basename(path))[0]
        if not name.isdigit():
            continue

        idx = int(name)
        data = load_json(path)
        summary_s2 = data.get("summary_S2", {}) if isinstance(data, dict) else {}
        if not isinstance(summary_s2, dict):
            summary_s2 = {}

        keywords = summary_s2.get("summary_S2_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        result[idx] = {
            "summary_S2_title": summary_s2.get("summary_S2_title", ""),
            "summary_S2_caption": summary_s2.get("summary_S2_caption", ""),
            "summary_S2_keywords": keywords,
            "from_file": path,
        }
    return {k: result[k] for k in sorted(result)}


def split_dict_v2(
    data: Dict[int, Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> List[Dict[int, Dict[str, Any]]]:
    result: List[Dict[int, Dict[str, Any]]] = []
    current_chunk: List[Tuple[int, Dict[str, Any]]] = []
    current_length = 0

    def get_overlap_elements(
        chunk: List[Tuple[int, Dict[str, Any]]],
        max_overlap: int,
    ) -> Tuple[List[Tuple[int, Dict[str, Any]]], int]:
        reversed_chunk = list(reversed(chunk))
        total = 0
        overlap_elements: List[Tuple[int, Dict[str, Any]]] = []
        for item in reversed_chunk:
            item_value = copy.deepcopy(item[1])
            item_value.pop("from_file", None)
            item_len = len(str(item_value))
            if total + item_len > max_overlap:
                break
            overlap_elements.append(item)
            total += item_len
        return list(reversed(overlap_elements)), total

    for key, value in data.items():
        value2 = copy.deepcopy(value)
        value2.pop("from_file", None)
        item_length = len(str(value2))
        if current_chunk and current_length + item_length > chunk_size:
            result.append(dict(current_chunk))
            overlap_elements, overlap_len = get_overlap_elements(current_chunk, overlap)
            current_chunk = overlap_elements
            current_length = overlap_len

        current_chunk.append((key, value))
        current_length += item_length

    if current_chunk:
        result.append(dict(current_chunk))

    return result


def build_expected_batch_names(
    input_path: str,
    chunk_size: int,
    overlap: int,
) -> List[str]:
    summary_s2_all = load_summary_s2_from_dir(input_path)
    batches = split_dict_v2(summary_s2_all, chunk_size=chunk_size, overlap=overlap)
    return [f"batch_{idx}.json" for idx, _ in enumerate(batches)]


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
            "related_summary_S2_id_list": data.get("related_summary_S2_id_list", ""),
            "summary_S2_relation": data.get("summary_S2_relation", ""),
        }
    )
    if contains_error_marker(error_text):
        return "contains_error_marker", error_text

    related_items = data.get("related_summary_S2_id_list")
    relation_output = data.get("summary_S2_relation")
    input_info = data.get("step5_input_info_summary_S2_relation")

    if not isinstance(input_info, dict):
        return "missing_step5_input_info_summary_S2_relation", ""
    if not isinstance(related_items, list) or not related_items:
        return "invalid_related_summary_S2_id_list", normalize_text(related_items)
    if not isinstance(relation_output, list) or len(relation_output) != len(related_items):
        return "invalid_summary_S2_relation", normalize_text(relation_output)

    batch_ids = input_info.get("batch_summary_S2_ids", [])
    batch_info = input_info.get("batch_summary_S2_info", {})
    if not isinstance(batch_ids, list) or not batch_ids:
        return "invalid_batch_summary_S2_ids", normalize_text(batch_ids)
    if not isinstance(batch_info, dict) or not batch_info:
        return "invalid_batch_summary_S2_info", ""

    allowed_ids = {int(idx) for idx in batch_ids}
    covered_ids: Set[int] = set()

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

        invalid_ids = sorted(set(caption_ids) - allowed_ids)
        if invalid_ids:
            return "caption_id_out_of_current_batch", normalize_text(invalid_ids)

        covered_ids.update(caption_ids)

    missing_covered_ids = sorted(allowed_ids - covered_ids)
    if missing_covered_ids:
        return "missing_caption_ids_in_groups", normalize_text(missing_covered_ids)

    for item in relation_output:
        if not isinstance(item, dict):
            return "invalid_relation_output_item", normalize_text(item)

        relation_ids, bad_values = parse_int_list(item.get("related_summary_S2_id_list", []))
        if bad_values:
            return "invalid_related_summary_S2_id_value", normalize_text(bad_values)
        if not relation_ids:
            return "empty_related_summary_S2_id_list", normalize_text(item)

        invalid_ids = sorted(set(relation_ids) - allowed_ids)
        if invalid_ids:
            return "related_summary_S2_id_out_of_current_batch", normalize_text(invalid_ids)

        tmp_title = normalize_text(item.get("summary_S3_title(tmp)", "")).strip()
        tmp_caption = normalize_text(item.get("summary_S3_caption(tmp)", "")).strip()
        if not tmp_title:
            return "empty_summary_S3_title_tmp", normalize_text(item)
        if not tmp_caption:
            return "empty_summary_S3_caption_tmp", normalize_text(item)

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
        description="Check step5 step1 outputs, delete bad files, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step5_summary_S2_to_S3\step1_group\find_related_summary_S2\chunk_size_40000_overlap_2000"
            r"\gemini-3.1-pro-preview"
        ),
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step4_summary_S1_to_S2\step3_summary\chunk_size_20000_overlap_2000\step2_sorted_by_first\step2_0.8"
            r"\v4_wo_merge_small_theme_refine\gpt-5.3-chat-latest"
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=40000)
    parser.add_argument("--overlap", type=int, default=2000)
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\zhenhuanzhuan\step5\step1\find_related_S2.bat",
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

    input_dir = get_long_path(args.input_dir)
    input_path = get_long_path(args.input_path)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")
    if not os.path.isdir(input_path):
        raise FileNotFoundError(f"input path not found: {args.input_path}")

    expected_names = build_expected_batch_names(
        args.input_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    dump_json(
        args.report_path,
        {
            "input_dir": args.input_dir,
            "input_path": args.input_path,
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
                    args.input_path,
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
                args.input_path,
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
