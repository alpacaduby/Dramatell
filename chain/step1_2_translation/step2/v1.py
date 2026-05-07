import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import get_long_path

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
)


DEFAULT_BASE_DIR = (
    r"causal_chain\test_v6\result\breaking_bad_hierarchical_caption_Hiera_0205_3API_briefadaptlength_20260212"
    r"\step1_data_process"
)

DEFAULT_TRANSLATION_DIR = (
    r"causal_chain\test_v6\result\breaking_bad_hierarchical_caption_Hiera_0205_3API_briefadaptlength_20260212"
    r"\step1_2_translation\v1"
)

DEFAULT_OUTPUT_DIR = (
    r"causal_chain\test_v6\result\breaking_bad_hierarchical_caption_Hiera_0205_3API_briefadaptlength_20260212"
    r"\step1_2_translation\step2\v1"
)

DEFAULT_INPUT_NAMES = ["l4_detail", "l3_detail", "l3_brief", "l2_brief", "l4_brief"]


def resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def try_load_json(path: str) -> Optional[Any]:
    if not os.path.exists(get_long_path(path)):
        return None
    return load_json(path)


def dump_json(path: str, data: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(get_long_path(parent), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def list_json_basenames(dir_path: str) -> List[str]:
    if not os.path.isdir(get_long_path(dir_path)):
        return []
    names: List[str] = []
    for name in os.listdir(get_long_path(dir_path)):
        if name.lower().endswith(".json"):
            names.append(os.path.splitext(name)[0])
    return sorted(set(names))


def discover_input_names(model_root: str, explicit_names: List[str]) -> List[str]:
    if explicit_names:
        return explicit_names

    names: List[str] = []

    summary_path = os.path.join(model_root, "summary.json")
    summary = try_load_json(summary_path)
    if isinstance(summary, dict):
        processed_files = summary.get("processed_files", [])
        if isinstance(processed_files, list):
            for item in processed_files:
                if isinstance(item, dict):
                    input_name = item.get("input_name")
                    if isinstance(input_name, str) and input_name:
                        names.append(input_name)

    names.extend(list_json_basenames(os.path.join(model_root, "merged")))

    items_root = os.path.join(model_root, "items")
    if os.path.isdir(get_long_path(items_root)):
        for name in os.listdir(get_long_path(items_root)):
            full_path = os.path.join(items_root, name)
            if os.path.isdir(get_long_path(full_path)):
                names.append(name)

    if not names:
        names = list(DEFAULT_INPUT_NAMES)

    return sorted(set(names))


def ensure_dict_str_key(data: Any, path: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise TypeError(f"json must be dict: {path}")
    result: Dict[str, Any] = {}
    for key, value in data.items():
        result[str(key)] = value
    return result


def collect_from_items(items_dir: str) -> Dict[str, Any]:
    if not os.path.isdir(get_long_path(items_dir)):
        return {}

    result: Dict[str, Any] = {}
    for name in sorted(os.listdir(get_long_path(items_dir))):
        if not name.lower().endswith(".json"):
            continue
        path = os.path.join(items_dir, name)
        data = try_load_json(path)
        if not isinstance(data, dict):
            continue
        item_key = data.get("item_key")
        translated_value = data.get("translated_value")
        if isinstance(item_key, str) and item_key:
            result[item_key] = translated_value
        else:
            fallback_key = os.path.splitext(name)[0]
            result[fallback_key] = translated_value
    return result


def reorder_by_reference(data: Dict[str, Any], reference_path: str) -> Dict[str, Any]:
    reference = try_load_json(reference_path)
    if not isinstance(reference, dict):
        return data

    ordered: Dict[str, Any] = {}
    for key in reference.keys():
        key_str = str(key)
        if key_str in data:
            ordered[key_str] = data[key_str]

    for key, value in data.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def build_cn_input_for_file(name: str, model_root: str, reference_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    merged_path = os.path.join(model_root, "merged", f"{name}.json")
    items_dir = os.path.join(model_root, "items", name)
    reference_path = os.path.join(reference_dir, f"{name}.json")

    merged_data = try_load_json(merged_path)
    source_mode = "merged"

    if merged_data is None:
        merged_data = collect_from_items(items_dir)
        source_mode = "items"

    data_dict = ensure_dict_str_key(merged_data, merged_path if source_mode == "merged" else items_dir)
    data_dict = reorder_by_reference(data_dict, reference_path)

    file_meta = {
        "name": name,
        "source_mode": source_mode,
        "source_path": merged_path if source_mode == "merged" else items_dir,
        "reference_path": reference_path,
        "item_count": len(data_dict),
    }
    return data_dict, file_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reformat translated outputs into original input form (idx -> cn_text)."
    )
    parser.add_argument(
        "--translation-dir",
        type=str,
        default=DEFAULT_TRANSLATION_DIR,
        help="Root dir of step1 translation outputs. Usually ...\\step1_2_translation\\v1",
    )
    parser.add_argument(
        "--model-root",
        type=str,
        default="",
        help="If provided, use this absolute/relative path directly as source model directory.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5.4-mini",
        help="Model folder name under translation-dir. Ignored when --model-root is set.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Root dir to save reformatted json files.",
    )
    parser.add_argument(
        "--reference-dir",
        type=str,
        default=DEFAULT_BASE_DIR,
        help="Original step1_data_process dir for key ordering alignment.",
    )
    parser.add_argument(
        "--input-names",
        nargs="*",
        default=[],
        help="File basenames to process, e.g. l2_brief l3_brief. Default: auto detect.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output json files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    translation_dir = resolve_path(args.translation_dir)
    reference_dir = resolve_path(args.reference_dir)
    output_dir = resolve_path(args.output_dir)
    model_root = resolve_path(args.model_root) if args.model_root else os.path.join(translation_dir, args.model)
    model_tag = os.path.basename(model_root.rstrip("\\/")) or args.model

    if not os.path.isdir(get_long_path(model_root)):
        raise FileNotFoundError(f"model_root not found: {model_root}")

    input_names = discover_input_names(model_root, args.input_names)
    save_root = os.path.join(output_dir, model_tag)
    os.makedirs(get_long_path(save_root), exist_ok=True)

    summary: Dict[str, Any] = {
        "model_root": model_root,
        "save_root": save_root,
        "input_names": input_names,
        "processed_files": [],
        "skipped_files": [],
    }

    for name in input_names:
        save_path = os.path.join(save_root, f"{name}.json")
        if os.path.exists(get_long_path(save_path)) and not args.overwrite:
            summary["skipped_files"].append(
                {"name": name, "save_path": save_path, "reason": "exists and overwrite is false"}
            )
            continue

        data, file_meta = build_cn_input_for_file(name, model_root, reference_dir)
        dump_json(save_path, data)

        file_meta["save_path"] = save_path
        summary["processed_files"].append(file_meta)
        print(f"saved: {save_path}  item_count={file_meta['item_count']}  source={file_meta['source_mode']}")

    summary["message"] = "step2 reformat finished."
    dump_json(os.path.join(save_root, "summary.json"), summary)
    print(summary["message"])
    print(f"processed_file_count={len(summary['processed_files'])}")
    print(f"skipped_file_count={len(summary['skipped_files'])}")
    print(f"save_root={save_root}")


if __name__ == "__main__":
    main()
