import argparse
import copy
from collections import defaultdict
import json
import os
import re
import sys
from typing import Any, Dict, List

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import get_long_path


def parse_s4_index(s4_id: Any):
    raw = str(s4_id or "")
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def merge_similar_groups(input_groups, threshold=0.5):
    merged_groups = []
    for source_idx, group_info in enumerate(input_groups):
        target_list = group_info["caption_id"]
        target_title = group_info.get("title")
        target_summary_brief = group_info.get("summary_brief", "")
        target_set = set(target_list)
        found_similar_group = False

        for group in merged_groups:
            merged_sub_list = group["merged_ids"]
            merged_set = set(merged_sub_list)
            intersection_len = len(merged_set & target_set)
            union_len = len(merged_set | target_set)
            if union_len == 0:
                continue

            similarity = intersection_len / union_len
            if similarity > threshold:
                group["merged_ids"] = sorted(merged_set | target_set, key=parse_s4_index)
                group["source_items"].append(
                    {
                        "source_idx": source_idx,
                        "caption_id": sorted(target_set, key=parse_s4_index),
                        "title": target_title,
                        "summary_brief": target_summary_brief,
                    }
                )
                found_similar_group = True
                break

        if not found_similar_group:
            merged_groups.append(
                {
                    "merged_ids": sorted(target_set, key=parse_s4_index),
                    "source_items": [
                        {
                            "source_idx": source_idx,
                            "caption_id": sorted(target_set, key=parse_s4_index),
                            "title": target_title,
                            "summary_brief": target_summary_brief,
                        }
                    ],
                }
            )
    return merged_groups


def merge_smaller_group(
    groups,
    length_ratio_threshold=1.6,
    overlap_ratio_threshold=0.7,
):
    merged_groups = []
    id_groups = [set(group["merged_ids"]) for group in groups]

    for i, current_set in enumerate(id_groups):
        current_len = len(current_set)
        if current_len == 0:
            continue

        need_merge = False
        for j, other_set in enumerate(id_groups):
            if i == j:
                continue

            other_len = len(other_set)
            if other_len == 0:
                continue

            min_len = min(current_len, other_len)
            max_len = max(current_len, other_len)
            overlap_len = len(current_set & other_set)

            if (
                max_len / min_len > length_ratio_threshold
                and overlap_len / min_len >= overlap_ratio_threshold
                and current_len < other_len
            ):
                need_merge = True
                break

        if not need_merge:
            merged_groups.append(groups[i])

    return merged_groups


def normalize_group_items(group_items):
    new_group_items = []
    for item in group_items:
        caption_id = [str(x).strip() for x in item["caption_id"] if str(x).strip()]
        caption_id = sorted(set(caption_id), key=parse_s4_index)
        new_group_items.append(
            {
                "title": item.get("title"),
                "summary_brief": item.get("summary_brief", ""),
                "caption_id": caption_id,
            }
        )
    return new_group_items


def deduplicate_preserve_order(items):
    seen = set()
    result = []
    for item in items:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True) if isinstance(item, (dict, list)) else str(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def collect_group_entries(input_dirs: List[str]) -> List[Dict[str, Any]]:
    related_s4_group_all: List[Dict[str, Any]] = []

    for input_dir in input_dirs:
        input_dir = get_long_path(input_dir)
        if not os.path.isdir(input_dir):
            continue

        for file_name in sorted(os.listdir(input_dir)):
            if not file_name.endswith(".json"):
                continue

            file_path = os.path.join(input_dir, file_name)
            with open(file_path, "r", encoding="utf-8") as fr:
                data = json.load(fr)

            try:
                related_items = data["related_S4_id_list"]
            except Exception:
                related_items = []

            if not isinstance(related_items, list):
                continue

            for item in related_items:
                if not isinstance(item, dict):
                    continue
                related_s4_group_all.append(
                    {
                        "title": item.get("title"),
                        "summary_brief": item.get("summary_brief", ""),
                        "caption_id": item.get("caption_id", []),
                        "source_file": file_name,
                        "source_file_path": file_path,
                    }
                )

    return related_s4_group_all


def build_s4_info_map(input_dirs: List[str]) -> Dict[str, Dict[str, Any]]:
    s4_info_map: Dict[str, Dict[str, Any]] = {}

    for input_dir in input_dirs:
        input_dir = get_long_path(input_dir)
        if not os.path.isdir(input_dir):
            continue

        for file_name in sorted(os.listdir(input_dir)):
            if not file_name.endswith(".json"):
                continue

            file_path = os.path.join(input_dir, file_name)
            with open(file_path, "r", encoding="utf-8") as fr:
                data = json.load(fr)

            batch_info = data.get("step7_step1_llm_group_info", {}).get("batch_S4_info", [])
            if not isinstance(batch_info, list):
                continue

            for item in batch_info:
                if not isinstance(item, dict):
                    continue
                s4_id = str(item.get("S4_id", "")).strip()
                if not s4_id:
                    continue
                if s4_id not in s4_info_map:
                    s4_info_map[s4_id] = item

    return s4_info_map


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dirs",
        nargs="+",
        default=[
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group\chunk_size_40000_overlap_10000_refine\claude-sonnet-4-6",
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group\chunk_size_40000_overlap_10000_refine\gemini-3.1-pro-preview",
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group\chunk_size_40000_overlap_10000_refine\gpt-5.3-chat-latest"
        ],
        help="List of input directories containing group_*.json files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step2_merge_group\chunk_size_40000_overlap_10000\v3",
        help="Base output directory. Final output path will append sort_mode.",
    )
    parser.add_argument(
        "--merge_similar_thresh",
        type=float,
        default=0.7,
        help="Threshold for merge_similar_groups.",
    )
    parser.add_argument(
        "--length_ratio_threshold",
        type=float,
        default=1.7,
        help="Threshold for length_ratio.",
    )
    parser.add_argument(
        "--overlap_ratio_threshold",
        type=float,
        default=0.8,
        help="Threshold for overlap_ratio.",
    )
    parser.add_argument(
        "--sort_mode",
        type=str,
        default="sorted_by_first",
        choices=["sorted_by_first", "sorted_by_last"],
        help="Sort mode for merged groups.",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    s4_info_map = build_s4_info_map(args.input_dirs)
    related_s4_group_all = collect_group_entries(args.input_dirs)

    before_merge = len(related_s4_group_all)
    print(f"len(related_s4_group_all) init={before_merge}")
    related_s4_group_all = normalize_group_items(related_s4_group_all)
    related_s4_group_all = merge_similar_groups(
        related_s4_group_all, threshold=args.merge_similar_thresh
    )
    related_s4_group_all = merge_smaller_group(
        related_s4_group_all,
        length_ratio_threshold=args.length_ratio_threshold,
        overlap_ratio_threshold=args.overlap_ratio_threshold,
    )
    after_merge = len(related_s4_group_all)

    related_s4_group_all = [group for group in related_s4_group_all if group["merged_ids"]]
    print(f"len(related_s4_group_all) merge={after_merge}")

    if args.sort_mode == "sorted_by_first":
        related_s4_group_all.sort(key=lambda x: parse_s4_index(x["merged_ids"][0]))
    elif args.sort_mode == "sorted_by_last":
        related_s4_group_all.sort(key=lambda x: parse_s4_index(x["merged_ids"][-1]))

    new_related_s4_info_list_all = []
    len_cur_related_s4_id_list_all = []
    for cur_group in related_s4_group_all:
        cur_related_s4_id_list = sorted(cur_group["merged_ids"], key=parse_s4_index)
        cur_title_list = deduplicate_preserve_order(
            [
                source_item["title"]
                for source_item in cur_group["source_items"]
                if source_item.get("title")
            ]
        )
        cur_summary_s5_caption_list = deduplicate_preserve_order(
            [
                source_item.get("summary_brief", "")
                for source_item in cur_group["source_items"]
                if source_item.get("summary_brief", "")
            ]
        )
        len_cur_related_s4_id_list = len(cur_related_s4_id_list)
        len_cur_related_s4_id_list_all.append(len_cur_related_s4_id_list)

        from_s4_caption = {}
        from_s4_keywords = {}
        from_s3_title = {}
        from_s3_caption = {}
        from_s4_source_json_path = {}
        from_s4_all_info = {}
        from_s4_key_info = defaultdict(list)

        for s4_id in cur_related_s4_id_list:
            cur_info = copy.deepcopy(s4_info_map.get(s4_id, {}))
            from_s4_all_info[s4_id] = cur_info
            from_s4_caption[s4_id] = cur_info.get("S4_caption", "")
            from_s4_keywords[s4_id] = cur_info.get("from_S3_keywords", {})
            from_s3_title[s4_id] = cur_info.get("from_summary_S3_title", "")
            from_s3_caption[s4_id] = cur_info.get("from_summary_S3_caption", "")
            from_s4_source_json_path[s4_id] = cur_info.get("source_json_path", "")

        for _, info in from_s4_all_info.items():
            keywords = info.get("from_S3_keywords", {})
            if not isinstance(keywords, dict):
                continue
            implicit_info = keywords.get("implicit_info")
            if implicit_info not in (None, ""):
                from_s4_key_info["implicit_info"].append(implicit_info)

            key_objects = keywords.get("key_objects", [])
            if isinstance(key_objects, list):
                from_s4_key_info["key_objects"].extend(key_objects)
            elif key_objects not in (None, ""):
                from_s4_key_info["key_objects"].append(key_objects)

            for key, value in keywords.items():
                if key in {"implicit_info", "key_objects"}:
                    continue
                if isinstance(value, list):
                    from_s4_key_info[key].extend(value)
                elif value not in (None, ""):
                    from_s4_key_info[key].append(value)

        from_s4_key_info = {
            key: deduplicate_preserve_order(value)
            for key, value in from_s4_key_info.items()
        }

        new_related_s4_info_list_all.append(
            {
                "title_list": cur_title_list,
                "summary_S5_caption_list": cur_summary_s5_caption_list,
                "related_S4_id_list": cur_related_s4_id_list,
                "len_related_S4_id_list": len_cur_related_s4_id_list,
                "from_S4_caption": from_s4_caption,
                "from_S4_keywords": from_s4_keywords,
                "from_S3_title": from_s3_title,
                "from_S3_caption": from_s3_caption,
                "from_S4_key_info": from_s4_key_info,
                "from_S4_source_json_path": from_s4_source_json_path,
                "from_S4_all_info": from_s4_all_info,
                "source_items": cur_group["source_items"],
            }
        )

    if len_cur_related_s4_id_list_all:
        print("max(len_cur_related_s4_id_list_all):", max(len_cur_related_s4_id_list_all))
        avg_len_cur_related_s4_id_list_all = sum(len_cur_related_s4_id_list_all) / len(
            len_cur_related_s4_id_list_all
        )
        print("avg_len_cur_related_s4_id_list_all:", avg_len_cur_related_s4_id_list_all)
    else:
        print("No merged groups found.")

    output_dir = os.path.join(
        args.output_dir,
        "step2_" + args.sort_mode,
        "step2_"
        + str(args.merge_similar_thresh)
        + "_"
        + str(args.length_ratio_threshold)
        + "_"
        + str(args.overlap_ratio_threshold),
    )
    output_dir = get_long_path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    with open(
        os.path.join(output_dir, "merged_related_S4_info.json"),
        "w",
        encoding="utf-8",
    ) as fw:
        json.dump(new_related_s4_info_list_all, fw, ensure_ascii=False, indent=4)
    with open(
        os.path.join(output_dir, "merged_related_S4_num.json"),
        "w",
        encoding="utf-8",
    ) as fw:
        out2 = {
            "before_merge": before_merge,
            "after_merge": after_merge,
        }
        json.dump(out2, fw, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
