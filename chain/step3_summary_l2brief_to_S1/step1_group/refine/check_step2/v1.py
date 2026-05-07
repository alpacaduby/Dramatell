import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0)))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))))

from utils import get_long_path


UPSTREAM_GROUP_MARKER = "\u5206\u7ec4\u4e0a\u6e38"
REFINE_INFO_KEY = "step3_summary_l2brief_to_S1_step1_group_output_refine_info"


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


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


def is_valid_related_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    title = normalize_text(item.get("title", ""))
    summary_brief = normalize_text(item.get("summary_brief", ""))
    caption_id = item.get("caption_id", [])
    if not title:
        return False
    if not isinstance(caption_id, list):
        return False
    if contains_error_marker(title) or contains_error_marker(summary_brief):
        return False
    return True


def is_valid_summary_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    title = normalize_text(item.get("title(tmp)", ""))
    caption = normalize_text(item.get("summary_S1_caption_brief(tmp)", ""))
    ids = item.get("from_l2_brief_caption_id", [])
    all_info = item.get("from_l2_brief_all_info", {})
    if not title:
        return False
    if not isinstance(ids, list):
        return False
    if not isinstance(all_info, dict):
        return False
    if contains_error_marker(title) or contains_error_marker(caption):
        return False
    return True


def find_bad_files(input_dir: str) -> List[Dict[str, str]]:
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

        if not isinstance(data, dict):
            bad_files.append({"path": path, "reason": "root_not_dict", "error_text": normalize_text(data)})
            continue

        refine_info = data.get(REFINE_INFO_KEY, {})
        related_l2_id_list = data.get("related_l2_id_list", [])
        summary_s1 = data.get("summary_S1", [])
        raw_model_output = normalize_text(data.get("raw_model_output", ""))

        reason = ""
        error_text = ""

        if not isinstance(refine_info, dict) or not bool(refine_info.get("success", False)):
            reason = "refine_not_success"
            error_text = normalize_text(refine_info)
        elif not isinstance(related_l2_id_list, list):
            reason = "related_l2_id_list_not_list"
            error_text = normalize_text(related_l2_id_list)
        elif not isinstance(summary_s1, list):
            reason = "summary_S1_not_list"
            error_text = normalize_text(summary_s1)
        elif any(not is_valid_related_item(item) for item in related_l2_id_list):
            reason = "invalid_related_l2_item"
            error_text = normalize_text(related_l2_id_list)
        elif any(not is_valid_summary_item(item) for item in summary_s1):
            reason = "invalid_summary_S1_item"
            error_text = normalize_text(summary_s1)
        elif len(summary_s1) != len(related_l2_id_list):
            reason = "summary_and_related_len_mismatch"
            error_text = f"summary_len={len(summary_s1)}, related_len={len(related_l2_id_list)}"
        elif contains_error_marker(raw_model_output):
            reason = "raw_model_output_contains_error_marker"
            error_text = raw_model_output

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
        description="Check step3 step1 refine outputs, delete bad files, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025"
            r"\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine"
            r"\chunk_num_2\merge_similar_thresh_0.7"
        ),
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\renshijian\step3\step1_2\refine.bat",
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
        bad_files = find_bad_files(args.input_dir)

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
            bad_files = find_bad_files(args.input_dir)
            report = build_report(args.input_dir, bad_files, total_file_count, rerun_count)
            save_report(args.report_path, report)

            print(f"dirty_summary: {report['bad_file_count']}/{report['total_file_count']}")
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
