import argparse
import json
import os
import sys
from typing import List, Set, Tuple


def get_long_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path


def load_l2_ids(path: str) -> List[str]:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        data = json.load(fr)

    if not isinstance(data, list):
        raise ValueError(f"l2 id file is not a list: {path}")

    return [str(item).strip() for item in data if str(item).strip()]


def collect_json_stems(input_dir: str) -> Tuple[List[str], List[str]]:
    stems: List[str] = []
    non_json_files: List[str] = []

    for name in os.listdir(get_long_path(input_dir)):
        full_path = os.path.join(input_dir, name)
        if not os.path.isfile(get_long_path(full_path)):
            continue

        if name.endswith(".json"):
            stems.append(os.path.splitext(name)[0])
        else:
            non_json_files.append(name)

    stems.sort()
    non_json_files.sort()
    return stems, non_json_files


def compare_ids(expected_ids: List[str], existing_ids: List[str]) -> Tuple[List[str], List[str]]:
    expected_set: Set[str] = set(expected_ids)
    existing_set: Set[str] = set(existing_ids)

    missing_ids = sorted(expected_set - existing_set)
    extra_ids = sorted(existing_set - expected_set)
    return missing_ids, extra_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查目录中的 json 文件名是否包含 l2_detail_idxlist.json 中的所有 l2_id。"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine\l3\gpt-5.3-chat-latest"
        ),
        help="待检查的 json 文件目录。",
    )
    parser.add_argument(
        "--l2-id-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l2_detail_idxlist.json"
        ),
        help="l2_id 列表文件路径。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.isdir(get_long_path(args.input_dir)):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")
    if not os.path.isfile(get_long_path(args.l2_id_path)):
        raise FileNotFoundError(f"l2 id file not found: {args.l2_id_path}")

    expected_ids = load_l2_ids(args.l2_id_path)
    existing_ids, non_json_files = collect_json_stems(args.input_dir)
    missing_ids, extra_ids = compare_ids(expected_ids, existing_ids)

    print(f"input_dir: {args.input_dir}")
    print(f"l2_id_path: {args.l2_id_path}")
    print(f"expected_l2_id_count: {len(expected_ids)}")
    print(f"json_file_count: {len(existing_ids)}")
    print(f"non_json_file_count: {len(non_json_files)}")
    print(f"missing_l2_id_count: {len(missing_ids)}")
    print(f"extra_json_name_count: {len(extra_ids)}")

    if non_json_files:
        print("non_json_files:")
        for name in non_json_files:
            print(name)

    if missing_ids:
        print("missing_l2_ids:")
        for item in missing_ids:
            print(item)
    else:
        print("all l2_ids are present.")

    if extra_ids:
        print("extra_json_names:")
        for item in extra_ids:
            print(item)

    if missing_ids:
        sys.exit(2)


if __name__ == "__main__":
    main()
