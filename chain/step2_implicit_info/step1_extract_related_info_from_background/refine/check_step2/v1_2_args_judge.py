import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple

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


def list_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for root, _, names in os.walk(get_long_path(input_dir)):
        for name in names:
            if name.endswith(".json"):
                files.append(os.path.join(root, name))
    return sorted(files)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(normalize_text(item) for item in value)
    if isinstance(value, dict):
        return "\n".join(normalize_text(v) for v in value.values())
    return str(value)


def contains_error_marker(text: str) -> bool:
    if not text:
        return False
    low_text = text.lower()
    if "connection error" in low_text:
        return True
    if "error code" in low_text:
        return True
    if UPSTREAM_GROUP_MARKER in text:
        return True
    return False


def get_expected_background_info(data: Dict[str, Any]) -> Tuple[List[str], Dict[str, str], str]:
    info = data.get("l2_brief_related_background_info_input_info", {})
    if not isinstance(info, dict):
        return [], {}, "missing_input_info"

    background_tag = str(info.get("background_tag", "")).strip().lower()
    if background_tag == "l4":
        id_list = info.get("l4_background_id_list", [])
        bg_map = info.get("l4_detail_background", {})
    else:
        id_list = info.get("l3_background_id_list", [])
        bg_map = info.get("l3_detail_background", {})

    if not isinstance(id_list, list):
        return [], {}, "invalid_background_id_list"
    if not isinstance(bg_map, dict):
        return [], {}, "invalid_background_map"

    normalized_id_list = [str(item).strip() for item in id_list if str(item).strip()]
    normalized_bg_map = {str(k).strip(): str(v) for k, v in bg_map.items() if str(k).strip()}
    return normalized_id_list, normalized_bg_map, ""


def validate_related_info_list(data: Dict[str, Any], field_name: str) -> Tuple[bool, str, str]:
    if not isinstance(data, dict):
        return False, "root_not_dict", ""

    value = data.get(field_name, None)
    if value is None:
        return False, "missing_field", ""

    normalized_value = normalize_text(value)
    if contains_error_marker(normalized_value):
        return False, "contains_error_marker", normalized_value

    if not isinstance(value, list):
        return False, f"field_not_list:{type(value).__name__}", normalized_value

    expected_ids, background_map, error_reason = get_expected_background_info(data)
    if error_reason:
        return False, error_reason, ""

    expected_id_set = set(expected_ids)

    for index, item in enumerate(value):
        prefix = f"item_{index}"
        if not isinstance(item, dict):
            return False, f"{prefix}_not_dict", repr(item)

        for required_key in ("background_id", "related_info", "background_caption"):
            if required_key not in item:
                return False, f"{prefix}_missing_{required_key}", normalize_text(item)

        background_id = str(item.get("background_id", "")).strip()
        related_info = item.get("related_info", "")
        background_caption = item.get("background_caption", "")

        if not background_id:
            return False, f"{prefix}_empty_background_id", normalize_text(item)
        if background_id not in expected_id_set:
            return False, f"{prefix}_background_id_not_in_list", normalize_text(item)
        if not isinstance(related_info, str) or not related_info.strip():
            return False, f"{prefix}_invalid_related_info", normalize_text(item)
        if not isinstance(background_caption, str) or not background_caption.strip():
            return False, f"{prefix}_invalid_background_caption", normalize_text(item)

        expected_caption = str(background_map.get(background_id, "")).strip()
        if not expected_caption:
            return False, f"{prefix}_background_caption_source_missing", normalize_text(item)
        if background_caption.strip() != expected_caption:
            return False, f"{prefix}_background_caption_mismatch", normalize_text(item)

    return True, "", ""


def find_bad_files(input_dir: str, field_name: str) -> List[Dict[str, str]]:
    bad_files: List[Dict[str, str]] = []
    for path in list_json_files(input_dir):
        try:
            data = load_json(path)
        except Exception as e:
            bad_files.append(
                {
                    "path": path,
                    "reason": f"json_load_error: {e}",
                    "error_text": "",
                }
            )
            continue

        is_valid, reason, error_text = validate_related_info_list(data, field_name)
        if is_valid:
            continue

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
        os.remove(get_long_path(item["path"]))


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
        print(f"delete: {item['path']} | reason={item['reason']}")


def build_report(
    input_dir: str,
    bad_files: List[Dict[str, str]],
    total_file_count: int,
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
        "total_file_count": total_file_count,
        "bad_file_count": len(bad_files),
        "rerun_count": rerun_count,
        "bad_ratio": (len(bad_files) / total_file_count) if total_file_count else 0.0,
        "bad_files": bad_files,
        "unique_error_texts": unique_error_texts,
    }


def save_report(report_path: str, report: Dict[str, Any]) -> None:
    os.makedirs(get_long_path(os.path.dirname(report_path)), exist_ok=True)
    with open(get_long_path(report_path), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check refined step2 step1_2 outputs, delete bad files, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-sonnet-4-6"
        ),
    )
    parser.add_argument(
        "--field-name",
        type=str,
        default="l2_brief_related_background_info",
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\zhenhuanzhuan\step2\step1_2\v1_2_zhenhuanzhuan_retry2.bat",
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
        root_dir = os.path.abspath(os.path.join(papth0, "..", "..", "..", "..", "..", ".."))

    input_dir = get_long_path(args.input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")

    save_report(
        args.report_path,
        {
            "input_dir": args.input_dir,
            "total_file_count": len(list_json_files(args.input_dir)),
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
        total_file_count = len(list_json_files(args.input_dir))
        bad_files = find_bad_files(args.input_dir, args.field_name)

        if not bad_files:
            save_report(
                args.report_path,
                build_report(args.input_dir, bad_files, total_file_count, rerun_count),
            )
            print(
                f"check clean: input_dir={args.input_dir}, total_deleted={total_deleted}, "
                f"rerun_count={rerun_count}"
            )
            return

        print_bad_files(round_idx, bad_files)
        delete_files(bad_files)
        total_deleted += len(bad_files)

        if rerun_count >= args.max_rerun_times:
            total_file_count = len(list_json_files(args.input_dir))
            bad_files = find_bad_files(args.input_dir, args.field_name)
            report = build_report(args.input_dir, bad_files, total_file_count, rerun_count)
            save_report(args.report_path, report)

            print(
                f"dirty_summary: {report['bad_file_count']}/{report['total_file_count']}"
            )
            if report["unique_error_texts"]:
                print("dirty_errors:")
                for idx, error_text in enumerate(report["unique_error_texts"], start=1):
                    print(f"[{idx}] {error_text}")

            if report["bad_file_count"] <= (report["total_file_count"] / 2):
                print("dirty files remain but ratio is not more than half, continue to next step.")
                raise SystemExit(0)

            print(
                "check failed: bad files were deleted but rerun quota is exhausted. "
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
