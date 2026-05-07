import argparse
import json
import os
from typing import Any, Dict, List


DEFAULT_INPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary3_refine\step1_chunk_size_30000_overlap_0\merge\gpt-5.3-chat-latest"
)


def get_long_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(normalize_text(item) for item in value)
    if isinstance(value, dict):
        return "".join(normalize_text(v) for v in value.values())
    return str(value)


def count_chars(value: Any) -> int:
    text = normalize_text(value)
    return sum(1 for ch in text if not ch.isspace())


def count_one_file(path: str) -> Dict[str, int]:
    data = load_json(path)
    merged_summary_s2 = data.get("merged_summary_S2", {})
    summary_s2_caption = merged_summary_s2.get("summary_S2_caption", "")
    summary_s2_keywords = merged_summary_s2.get("summary_S2_keywords", {})
    implicit_info = summary_s2_keywords.get("implicit_info", "")
    key_objects = summary_s2_keywords.get("key_objects", [])

    caption_count = count_chars(summary_s2_caption)
    implicit_count = count_chars(implicit_info)
    key_objects_count = count_chars(key_objects)

    return {
        "summary_S2_caption": caption_count,
        "implicit_info": implicit_count,
        "key_objects": key_objects_count,
        "total": caption_count + implicit_count + key_objects_count,
    }


def find_group_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for name in os.listdir(get_long_path(input_dir)):
        if name.startswith("group") and name.endswith(".json"):
            files.append(os.path.join(input_dir, name))
    files.sort()
    return files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="统计 group*.json 中 summary_S2_caption、implicit_info、key_objects 的总字数。"
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help="待统计的目录，默认使用脚本内置目录。",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    group_files = find_group_files(input_dir)

    if not group_files:
        raise FileNotFoundError(f"未找到 group*.json 文件: {input_dir}")

    grand_total = 0
    for path in group_files:
        result = count_one_file(path)
        grand_total += result["total"]
        print(
            f"{os.path.basename(path)}: "
            f"summary_S2_caption={result['summary_S2_caption']}, "
            f"implicit_info={result['implicit_info']}, "
            f"key_objects={result['key_objects']}, "
            f"total={result['total']}"
        )

    print()
    print(f"group开头的json文件数量: {len(group_files)}")
    print(f'所有文件中 "summary_S2_caption" + "implicit_info" + "key_objects" 总字数: {grand_total}')


if __name__ == "__main__":
    main()
