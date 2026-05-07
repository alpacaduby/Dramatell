import argparse
import copy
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


def parse_s4_index(s4_id: str) -> Tuple[int, Any]:
    raw = str(s4_id or "")
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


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


def list_input_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for entry in os.scandir(get_long_path(input_dir)):
        if not entry.is_file():
            continue
        if not entry.name.endswith(".json"):
            continue
        if entry.name.endswith("_stats.json"):
            continue
        files.append(entry.path)
    files.sort(key=lambda x: parse_s4_index(os.path.splitext(os.path.basename(x))[0]))
    return files


def load_summary_s4_items(input_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for json_path in list_input_json_files(input_dir):
        data = load_json(json_path)
        if not isinstance(data, dict):
            continue

        s4_id = os.path.splitext(os.path.basename(json_path))[0]
        s4_caption = data.get("summary_S4", "")
        if s4_caption is None:
            s4_caption = ""
        if not isinstance(s4_caption, str):
            s4_caption = str(s4_caption)

        s3_info = data.get("S3", {})
        if not isinstance(s3_info, dict):
            s3_info = {}

        items.append(
            {
                "S4_id": s4_id,
                "S4_caption": s4_caption,
                "from_summary_S3_title": s3_info.get("summary_S3_title", ""),
                "from_summary_S3_caption": s3_info.get("summary_S3_caption", ""),
                "from_S3_keywords": s3_info.get("summary_S3_keywords", {}),
                "source_json_path": json_path,
            }
        )

    if not items:
        raise ValueError(f"no valid step6 summary json files found in input directory: {input_dir}")
    return items


def resolve_model_input_path(input_path: str, model: str, selected_models: List[str]) -> str:
    normalized_models = [str(x).strip() for x in (selected_models or []) if str(x).strip()]
    candidates: List[str] = []

    for candidate_model in normalized_models:
        suffix = "\\" + candidate_model
        if input_path.endswith(suffix):
            candidates.append(input_path[: -len(suffix)] + "\\" + model)
            break

    candidates.append(os.path.join(input_path, model))
    candidates.append(input_path)

    seen = set()
    for candidate in candidates:
        candidate_abs = os.path.abspath(candidate)
        if candidate_abs in seen:
            continue
        seen.add(candidate_abs)
        if os.path.isdir(get_long_path(candidate)) or os.path.isfile(get_long_path(candidate)):
            return candidate

    raise FileNotFoundError(f"input path not found for model={model}: {input_path}")


def split_by_caption_length(
    items: List[Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = []
    current_group: List[Dict[str, Any]] = []
    current_len = 0

    def item_len(x: Dict[str, Any]) -> int:
        return len(str(x.get("S4_caption", "")))

    def calc_overlap_slice(group: List[Dict[str, Any]], max_overlap: int) -> Tuple[List[Dict[str, Any]], int]:
        if max_overlap <= 0 or not group:
            return [], 0
        picked: List[Dict[str, Any]] = []
        total = 0
        for it in reversed(group):
            l = item_len(it)
            if total + l > max_overlap:
                break
            picked.append(it)
            total += l
        picked.reverse()
        return picked, total

    for item in items:
        l = item_len(item)
        if current_group and current_len + l > chunk_size:
            groups.append(current_group)
            overlap_group, overlap_len = calc_overlap_slice(current_group, overlap)
            current_group = overlap_group
            current_len = overlap_len

        current_group.append(item)
        current_len += l

    if current_group:
        groups.append(current_group)

    return groups


def build_expected_group_map(
    input_path: str,
    selected_models: List[str],
    chunk_size: int,
    overlap: int,
    batch_limit: Optional[int],
) -> Dict[str, Dict[str, Any]]:
    expected: Dict[str, Dict[str, Any]] = {}
    for model in selected_models:
        model_input_path = resolve_model_input_path(input_path, model, selected_models)
        items = load_summary_s4_items(model_input_path)
        groups = split_by_caption_length(items, chunk_size=chunk_size, overlap=overlap)
        if batch_limit is not None:
            groups = groups[:batch_limit]

        model_expected: Dict[str, Any] = {}
        for idx, group_items in enumerate(groups):
            model_expected[f"group_{idx}.json"] = {
                "group_index": idx,
                "group_items": copy.deepcopy(group_items),
                "group_ids": [str(item.get("S4_id", "")) for item in group_items],
                "group_size": len(group_items),
                "group_total_caption_len": sum(len(str(item.get("S4_caption", ""))) for item in group_items),
                "chunk_size": chunk_size,
                "overlap": overlap,
                "input_path": model_input_path,
            }
        expected[model] = model_expected
    return expected


def parse_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        return [str(v).strip() for v in values if str(v).strip()]
    if values is None:
        return []
    value = str(values).strip()
    return [value] if value else []


def validate_group_file(path: str, expected_info: Dict[str, Any], model: str) -> Tuple[str, str]:
    data = load_json(path)
    if not isinstance(data, dict):
        return "invalid_top_level", "top-level json must be object"

    raw_error_text = normalize_text(
        {
            "error": data.get("error", ""),
            "raw_model_output": data.get("raw_model_output", ""),
            "related_S4_id_list": data.get("related_S4_id_list", ""),
            "S4_relation": data.get("S4_relation", ""),
        }
    )
    if contains_error_marker(raw_error_text):
        return "contains_error_marker", raw_error_text

    if data.get("error"):
        return "llm_error_not_empty", normalize_text(data.get("error"))

    group_index = data.get("group_index")
    if group_index != expected_info["group_index"]:
        return "group_index_mismatch", normalize_text(group_index)

    s4_id_list = parse_str_list(data.get("S4_id_list", []))
    if s4_id_list != expected_info["group_ids"]:
        return "S4_id_list_mismatch", normalize_text(s4_id_list)

    if data.get("group_size") != expected_info["group_size"]:
        return "group_size_mismatch", normalize_text(data.get("group_size"))

    if data.get("group_total_caption_len") != expected_info["group_total_caption_len"]:
        return "group_total_caption_len_mismatch", normalize_text(data.get("group_total_caption_len"))

    s4_info_list = data.get("S4_info_list")
    if not isinstance(s4_info_list, list):
        return "invalid_S4_info_list", normalize_text(s4_info_list)
    actual_info_ids = [str(item.get("S4_id", "")).strip() for item in s4_info_list if isinstance(item, dict)]
    if actual_info_ids != expected_info["group_ids"]:
        return "S4_info_list_mismatch", normalize_text(actual_info_ids)

    group_meta = data.get("step7_step1_group_info")
    if not isinstance(group_meta, dict):
        return "invalid_step7_step1_group_info", normalize_text(group_meta)
    if group_meta.get("chunk_size") != expected_info["chunk_size"]:
        return "group_info_chunk_size_mismatch", normalize_text(group_meta)
    if group_meta.get("overlap") != expected_info["overlap"]:
        return "group_info_overlap_mismatch", normalize_text(group_meta)

    llm_meta = data.get("step7_step1_llm_group_info")
    if not isinstance(llm_meta, dict):
        return "invalid_step7_step1_llm_group_info", normalize_text(llm_meta)
    if str(llm_meta.get("model", "")).strip() != model:
        return "llm_group_model_mismatch", normalize_text(llm_meta.get("model"))

    batch_ids = parse_str_list(llm_meta.get("batch_S4_ids", []))
    if batch_ids != expected_info["group_ids"]:
        return "batch_S4_ids_mismatch", normalize_text(batch_ids)

    related_raw = data.get("related_S4_id_list")
    relations = data.get("S4_relation")
    if not isinstance(related_raw, list):
        return "invalid_related_S4_id_list", normalize_text(related_raw)
    if not isinstance(relations, list):
        return "invalid_S4_relation", normalize_text(relations)
    if not relations:
        return "empty_S4_relation", ""

    expected_id_set: Set[str] = set(expected_info["group_ids"])
    covered_ids: Set[str] = set()

    for item in relations:
        if not isinstance(item, dict):
            return "invalid_S4_relation_item", normalize_text(item)

        relation_ids = parse_str_list(item.get("related_S4_id_list", []))
        if not relation_ids:
            return "empty_related_S4_id_list", normalize_text(item)

        invalid_ids = sorted(set(relation_ids) - expected_id_set, key=parse_s4_index)
        if invalid_ids:
            return "related_S4_id_out_of_current_group", normalize_text(invalid_ids)

        title = normalize_text(item.get("title(tmp)", "")).strip()
        caption = normalize_text(item.get("summary_S5_caption(tmp)", "")).strip()
        if not title:
            return "empty_title_tmp", normalize_text(item)
        if not caption:
            return "empty_summary_S5_caption_tmp", normalize_text(item)

        for field_name in ("from_S4_caption", "from_S4_keywords", "from_S3_title", "from_S3_caption"):
            field_value = item.get(field_name)
            if not isinstance(field_value, dict):
                return f"invalid_{field_name}", normalize_text(field_value)
            field_keys = sorted({str(k).strip() for k in field_value.keys() if str(k).strip()}, key=parse_s4_index)
            if field_keys != sorted(set(relation_ids), key=parse_s4_index):
                return f"{field_name}_keys_mismatch", normalize_text(field_keys)

        covered_ids.update(relation_ids)

    missing_ids = sorted(expected_id_set - covered_ids, key=parse_s4_index)
    if missing_ids:
        return "missing_S4_ids_in_relations", normalize_text(missing_ids)

    return "", ""


def find_bad_files(input_dir: str, expected_map: Dict[str, Dict[str, Any]], chunk_size: int, overlap: int) -> List[Dict[str, str]]:
    bad_files: List[Dict[str, str]] = []
    chunk_root = os.path.join(input_dir, f"chunk_size_{chunk_size}_overlap_{overlap}")

    for model, expected_files in expected_map.items():
        model_dir = os.path.join(chunk_root, model)
        if not os.path.isdir(get_long_path(model_dir)):
            continue
        for name in os.listdir(get_long_path(model_dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(model_dir, name)
            expected_info = expected_files.get(name)
            if expected_info is None:
                bad_files.append(
                    {
                        "path": path,
                        "reason": "unexpected_output_file",
                        "error_text": "",
                    }
                )
                continue

            try:
                reason, error_text = validate_group_file(path, expected_info, model)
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


def build_missing_file_items(
    input_dir: str,
    expected_map: Dict[str, Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> List[Dict[str, str]]:
    chunk_root = os.path.join(input_dir, f"chunk_size_{chunk_size}_overlap_{overlap}")
    missing: List[Dict[str, str]] = []
    for model, expected_files in expected_map.items():
        model_dir = os.path.join(chunk_root, model)
        existing_names = set()
        if os.path.isdir(get_long_path(model_dir)):
            existing_names = {name for name in os.listdir(get_long_path(model_dir)) if name.endswith(".json")}
        for name in expected_files:
            if name not in existing_names:
                missing.append(
                    {
                        "path": os.path.join(model_dir, name),
                        "reason": "missing_output_file",
                        "error_text": "",
                    }
                )
    return missing


def count_existing_json_files(input_dir: str, chunk_size: int, overlap: int, selected_models: List[str]) -> int:
    chunk_root = os.path.join(input_dir, f"chunk_size_{chunk_size}_overlap_{overlap}")
    total = 0
    for model in selected_models:
        model_dir = os.path.join(chunk_root, model)
        if not os.path.isdir(get_long_path(model_dir)):
            continue
        total += len([name for name in os.listdir(get_long_path(model_dir)) if name.endswith(".json")])
    return total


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
    selected_models: List[str],
    chunk_size: int,
    overlap: int,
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
        "selected_models": selected_models,
        "chunk_size": chunk_size,
        "overlap": overlap,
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
        description="Check step7 step1 outputs, delete bad files, and rerun the producer bat if needed."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step7_find_related_S4\step1_group"
        ),
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step6_summary_S3_to_S4\step1_summary\target_total_chars_60000_refine\gpt-5.3-chat-latest"
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=30000)
    parser.add_argument("--overlap", type=int, default=10000)
    parser.add_argument("--batch-limit", type=int, default=10)
    parser.add_argument(
        "--selected-models",
        type=str,
        nargs="+",
        default=["gpt-5.3-chat-latest", "gemini-3.1-pro-preview", "claude-sonnet-4-6"],
    )
    parser.add_argument(
        "--rerun-bat",
        type=str,
        default=r"causal_chain\test_v6\run_v2\zhenhuanzhuan\step7\step1\find_related_S4_multiprocess3.bat",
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

    selected_models = [str(x).strip() for x in (args.selected_models or []) if str(x).strip()]
    if not selected_models:
        raise ValueError("selected_models is empty")

    if not os.path.isdir(get_long_path(args.input_dir)):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")
    if not (os.path.isdir(get_long_path(args.input_path)) or os.path.isfile(get_long_path(args.input_path))):
        raise FileNotFoundError(f"input path not found: {args.input_path}")

    expected_map = build_expected_group_map(
        args.input_path,
        selected_models=selected_models,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_limit=args.batch_limit,
    )
    expected_file_count = sum(len(model_expected) for model_expected in expected_map.values())

    dump_json(
        args.report_path,
        {
            "input_dir": args.input_dir,
            "input_path": args.input_path,
            "selected_models": selected_models,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "total_file_count": count_existing_json_files(args.input_dir, args.chunk_size, args.overlap, selected_models),
            "expected_file_count": expected_file_count,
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
        bad_files = find_bad_files(args.input_dir, expected_map, args.chunk_size, args.overlap)
        missing_items = build_missing_file_items(args.input_dir, expected_map, args.chunk_size, args.overlap)
        all_bad_files = bad_files + missing_items
        total_file_count = count_existing_json_files(args.input_dir, args.chunk_size, args.overlap, selected_models)

        if not all_bad_files:
            dump_json(
                args.report_path,
                build_report(
                    args.input_dir,
                    args.input_path,
                    all_bad_files,
                    total_file_count,
                    expected_file_count,
                    rerun_count,
                    selected_models,
                    args.chunk_size,
                    args.overlap,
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
            bad_files = find_bad_files(args.input_dir, expected_map, args.chunk_size, args.overlap)
            missing_items = build_missing_file_items(args.input_dir, expected_map, args.chunk_size, args.overlap)
            all_bad_files = bad_files + missing_items
            total_file_count = count_existing_json_files(args.input_dir, args.chunk_size, args.overlap, selected_models)
            report = build_report(
                args.input_dir,
                args.input_path,
                all_bad_files,
                total_file_count,
                expected_file_count,
                rerun_count,
                selected_models,
                args.chunk_size,
                args.overlap,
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
