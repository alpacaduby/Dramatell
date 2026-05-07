from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import get_long_path

DEFAULT_INPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step2_extract_l2_id_from_related_S4_tmp\v1\chunk_size_30000_overlap_10000\gpt-5.3-chat-latest"
)

DEFAULT_OUTPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step3_merge_l2_id_from_related_S4_tmp\v1"
)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)
        fw.write("\n")


def normalize_int_list(value: Any) -> List[int]:
    if not isinstance(value, list):
        return []
    normalized: List[int] = []
    for item in value:
        try:
            normalized.append(int(item))
        except Exception:
            continue
    return sorted(set(normalized))


def take_tail_two_thirds(values: List[int]) -> List[int]:
    if not values:
        return []
    keep_num = max(1, math.ceil(len(values) * 2 / 3))
    return values[-keep_num:]


def take_head_two_thirds(values: List[int]) -> List[int]:
    if not values:
        return []
    keep_num = max(1, math.ceil(len(values) * 2 / 3))
    return values[:keep_num]


def should_merge_lists(a: List[int], b: List[int], threshold: float) -> bool:
    if not a or not b:
        return False

    a = sorted(set(a))
    b = sorted(set(b))
    if a[0] > b[0]:
        a, b = b, a

    if b[-1] <= a[-1]:
        return False

    a_tail = take_tail_two_thirds(a)
    b_head = take_head_two_thirds(b)
    base = min(len(a_tail), len(b_head))
    if base == 0:
        return False

    overlap = len(set(a_tail) & set(b_head))
    ratio = overlap / base
    return ratio > threshold


def collect_candidate_groups(input_dir: str) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for file_name in sorted(os.listdir(get_long_path(input_dir))):
        if not file_name.endswith(".json"):
            continue

        file_path = os.path.join(input_dir, file_name)
        data = load_json(file_path)
        s4_relation = data.get("S4_relation", [])
        if not isinstance(s4_relation, list):
            continue

        for relation_idx, relation_item in enumerate(s4_relation):
            if not isinstance(relation_item, dict):
                continue

            l2_ids = normalize_int_list(relation_item.get("from_S4_l2_id"))
            if not l2_ids:
                continue

            candidates.append(
                {
                    "candidate_index": len(candidates),
                    "source_file": file_name,
                    "source_file_path": file_path,
                    "relation_index": relation_idx,
                    "related_l2_id_list_from_related_S4": l2_ids,
                    "len_related_l2_id_list_from_related_S4": len(l2_ids),
                    "related_S4_group": relation_item,
                }
            )
            pass
    return candidates


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def merge_candidates(candidates: List[Dict[str, Any]], threshold: float) -> List[List[Dict[str, Any]]]:
    if not candidates:
        return []

    uf = UnionFind(len(candidates))
    for i in range(len(candidates)):
        ids_i = candidates[i]["related_l2_id_list_from_related_S4"]
        for j in range(i + 1, len(candidates)):
            ids_j = candidates[j]["related_l2_id_list_from_related_S4"]
            if should_merge_lists(ids_i, ids_j, threshold):
                uf.union(i, j)

    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for idx, item in enumerate(candidates):
        root = uf.find(idx)
        grouped.setdefault(root, []).append(item)

    merged_groups = list(grouped.values())
    merged_groups.sort(
        key=lambda group: (
            min(min(item["related_l2_id_list_from_related_S4"]) for item in group),
            max(max(item["related_l2_id_list_from_related_S4"]) for item in group),
        )
    )
    return merged_groups


def build_output_groups(merged_groups: List[List[Dict[str, Any]]], threshold: float) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for merge_idx, group in enumerate(merged_groups):
        merged_ids = sorted(
            {
                l2_id
                for item in group
                for l2_id in item["related_l2_id_list_from_related_S4"]
            }
        )
        source_items = sorted(
            group,
            key=lambda x: (
                x["related_l2_id_list_from_related_S4"][0],
                x["related_l2_id_list_from_related_S4"][-1],
                x["source_file"],
                x["relation_index"],
            ),
        )

        output.append(
            {
                "merge_group_index": merge_idx,
                "merge_threshold": threshold,
                "merged_related_l2_id_list_from_related_S4": merged_ids,
                "len_merged_related_l2_id_list_from_related_S4": len(merged_ids),
                "source_group_count": len(source_items),
                "source_related_l2_id_list_from_related_S4s": [item["related_l2_id_list_from_related_S4"] for item in source_items],
                "source_related_S4_groups": source_items,
            }
        )
    return output


def build_summary(
    candidates: List[Dict[str, Any]],
    merged_groups: List[Dict[str, Any]],
    threshold: float,
    input_dir: str,
    output_dir: str,
) -> Dict[str, Any]:
    lengths = [len(item["merged_related_l2_id_list_from_related_S4"]) for item in merged_groups]
    return {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "merge_threshold": threshold,
        "candidate_group_count": len(candidates),
        "merged_group_count": len(merged_groups),
        "max_merged_group_len": max(lengths) if lengths else 0,
        "avg_merged_group_len": (sum(lengths) / len(lengths)) if lengths else 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge `S4_relation.from_S4_l2_id` lists by tail/head 2/3 overlap ratio."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing processed group_*.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save merged results.",
    )
    parser.add_argument(
        "--merge-threshold",
        type=float,
        default=0.5,
        help="Merge when overlap ratio is greater than this threshold.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = get_long_path(args.input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    candidates = collect_candidate_groups(input_dir)
    merged_candidate_groups = merge_candidates(candidates, threshold=args.merge_threshold)
    merged_output = build_output_groups(merged_candidate_groups, threshold=args.merge_threshold)
    summary = build_summary(
        candidates,
        merged_output,
        threshold=args.merge_threshold,
        input_dir=input_dir,
        output_dir=output_dir,
    )

    dump_json(os.path.join(output_dir, "merged_related_l2_info.json"), merged_output)
    dump_json(os.path.join(output_dir, "summary.json"), summary)

    print(f"candidate_group_count={summary['candidate_group_count']}")
    print(f"merged_group_count={summary['merged_group_count']}")
    print(f"save_dir={output_dir}")


if __name__ == "__main__":
    main()
