from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Iterable

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import get_long_path

BRACKET_NUM_PATTERN = re.compile(r"\[\s*([\"']?[0-9]+[\"']?(?:\s*,\s*[\"']?[0-9]+[\"']?)*)\s*\]")

DEFAULT_INPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group_tmp\chunk_size_30000_overlap_10000\gpt-5.3-chat-latest"
)

DEFAULT_SAVE_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step2_extract_l2_id_from_related_S4_tmp\v1\chunk_size_30000_overlap_10000\gpt-5.3-chat-latest"
)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
        f.write("\n")


def iter_texts(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        yield node
        return

    if isinstance(node, dict):
        for value in node.values():
            yield from iter_texts(value)
        return

    if isinstance(node, list):
        for item in node:
            yield from iter_texts(item)


def extract_sorted_l2_ids(from_s4_caption: Any) -> list[int]:
    collected: set[int] = set()

    for text in iter_texts(from_s4_caption):
        for match in BRACKET_NUM_PATTERN.findall(text):
            for token in match.split(","):
                token = token.strip().strip("\"'")
                if token:
                    collected.add(int(token))

    return sorted(collected)


def process_file(file_path: str, save_dir: str) -> bool:
    data = load_json(file_path)

    s4_relation = data.get("S4_relation")
    if not isinstance(s4_relation, list):
        return False

    changed = False
    for relation_item in s4_relation:
        if not isinstance(relation_item, dict):
            continue

        ids = extract_sorted_l2_ids(relation_item.get("from_S4_caption"))
        if relation_item.get("from_S4_l2_id") != ids:
            relation_item["from_S4_l2_id"] = ids
            changed = True

    save_path = os.path.join(save_dir, os.path.basename(file_path))
    dump_json(save_path, data)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract sorted l2 ids from `S4_relation.from_S4_caption` into `from_S4_l2_id`."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing group_*.json files.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=DEFAULT_SAVE_DIR,
        help="Directory to save processed group_*.json files.",
    )
    args = parser.parse_args()

    input_dir = get_long_path(args.input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    json_files = sorted(
        os.path.join(input_dir, name)
        for name in os.listdir(input_dir)
        if name.endswith(".json")
    )
    if not json_files:
        print(f"No json files found under: {input_dir}")
        return

    changed_count = 0
    for file_path in json_files:
        if process_file(file_path, save_dir):
            changed_count += 1

    print(f"Processed {len(json_files)} files, updated {changed_count} files.")
    print(f"save_dir={save_dir}")


if __name__ == "__main__":
    main()
