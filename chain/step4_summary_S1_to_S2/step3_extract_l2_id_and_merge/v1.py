import argparse
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Tuple
import sys

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import get_long_path


BRACKET_NUM_PATTERN = re.compile(r"\[\s*([\"']?\d+[\"']?(?:\s*,\s*[\"']?\d+[\"']?)*)\s*\]")


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_id(raw: Any) -> str:
    if isinstance(raw, int):
        return str(raw)
    return str(raw).strip()


def id_sort_key(v: str) -> Tuple[int, Any]:
    if v.isdigit():
        return (0, int(v))
    return (1, v)


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        ids = [normalize_id(v) for v in values]
    elif values in (None, ""):
        ids = []
    else:
        ids = [normalize_id(values)]
    ids = [v for v in ids if v]
    return sorted(set(ids), key=id_sort_key)


def normalize_int_list(values: List[int]) -> List[int]:
    return sorted(set(int(v) for v in values))


def iter_texts(node: Any):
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


def extract_l2_ids_from_texts(*nodes: Any) -> List[int]:
    collected: List[int] = []
    for node in nodes:
        for text in iter_texts(node):
            for match in BRACKET_NUM_PATTERN.findall(text):
                for token in match.split(","):
                    token = token.strip().strip("\"'")
                    if token:
                        collected.append(int(token))
    return normalize_int_list(collected)


def merge_similar_lists(input_list: List[List[int]], threshold: float = 0.6):
    merged_list = []
    for source_idx, target_list in enumerate(input_list):
        target_set = set(target_list)
        if not target_set:
            continue

        found_similar_group = False
        for group in merged_list:
            merged_sub_list, source_dict = group
            merged_set = set(merged_sub_list)
            union_len = len(merged_set | target_set)
            if union_len == 0:
                continue

            similarity = len(merged_set & target_set) / union_len
            if similarity > threshold:
                group[0] = sorted(merged_set | target_set)
                source_dict[source_idx] = target_list
                found_similar_group = True
                break

        if not found_similar_group:
            merged_list.append([sorted(target_set), {source_idx: target_list}])
    return merged_list


def merge_smaller_group(
    groups,
    length_ratio_threshold: float = 1.6,
    overlap_ratio_threshold: float = 0.7,
):
    merged_groups = []
    id_groups = [set(group[0]) for group in groups]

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
            ):
                if current_len < other_len:
                    need_merge = True
                    break

        if not need_merge:
            merged_groups.append(groups[i][0])

    return merged_groups


def build_item_l2_info(item: Dict[str, Any]) -> Dict[str, Any]:
    from_caption = item.get("from_summary_S1_caption", {}) or {}
    from_keywords = item.get("from_summary_S1_keywords", {}) or {}
    related_ids = normalize_id_list(item.get("related_summary_S1_id_list", []))

    per_s1_l2: Dict[str, List[int]] = {}
    total_l2: List[int] = []

    all_sids = set(str(k) for k in from_caption.keys()) | set(str(k) for k in from_keywords.keys()) | set(related_ids)
    for sid in sorted(all_sids, key=id_sort_key):
        sid_int = int(sid) if sid.isdigit() else sid
        caption_text = from_caption.get(sid, from_caption.get(sid_int, ""))
        kw_item = from_keywords.get(sid, from_keywords.get(sid_int, {}))
        implicit_info = ""
        if isinstance(kw_item, dict):
            implicit_info = kw_item.get("implicit_info", "")
        l2_ids = extract_l2_ids_from_texts(caption_text, implicit_info)
        per_s1_l2[sid] = l2_ids
        total_l2.extend(l2_ids)

    return {
        "from_summary_S1_l2_list_by_sid": per_s1_l2,
        "from_summary_S1_l2_list": normalize_int_list(total_l2),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract S1 l2 ids and merge groups by l2 similarity")
    parser.add_argument(
        "--input-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step2_merge\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.5_1.5_0.7\merged_related_summary_S1_info.json",
    )
    parser.add_argument("--merge_similar_thresh", type=float, default=0.5)
    parser.add_argument("--length_ratio_threshold", type=float, default=1.5)
    parser.add_argument("--overlap_ratio_threshold", type=float, default=0.7)
    parser.add_argument(
        "--sort_mode",
        type=str,
        default="sorted_by_first",
        choices=["sorted_by_first", "sorted_by_last"],
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_extract_l2_id_and_merge\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.5_1.5_0.7\v1",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    data = load_json(args.input_path)
    if not isinstance(data, list):
        raise TypeError("输入文件必须是 list")

    enriched_items: List[Dict[str, Any]] = []
    related_l2_lists: List[List[int]] = []

    for item in data:
        if not isinstance(item, dict):
            continue
        l2_info = build_item_l2_info(item)
        enriched = dict(item)
        enriched.update(l2_info)
        enriched_items.append(enriched)
        related_l2_lists.append(l2_info["from_summary_S1_l2_list"])

    if not related_l2_lists:
        print("未抽取到有效 from_summary_S1_l2_list")
        return

    print(f"len(input_items)={len(enriched_items)}")
    merged = merge_similar_lists(related_l2_lists, threshold=args.merge_similar_thresh)
    merged = merge_smaller_group(
        merged,
        length_ratio_threshold=args.length_ratio_threshold,
        overlap_ratio_threshold=args.overlap_ratio_threshold,
    )

    merged = [sorted(set(ids)) for ids in merged if ids]
    print(f"len(merged)={len(merged)}")
    print(f"avg_len_merged={sum(len(ids) for ids in merged) / len(merged)}")

    if args.sort_mode == "sorted_by_first":
        merged.sort(key=lambda x: x[0])
    else:
        merged.sort(key=lambda x: x[-1])

    merged_output: List[Dict[str, Any]] = []
    group_sizes: List[int] = []

    for merged_l2_ids in merged:
        group_sizes.append(len(merged_l2_ids))
        merged_l2_set = set(merged_l2_ids)

        merged_related_summary_s1_ids: List[str] = []
        merged_title_candidates: List[str] = []
        merged_caption_candidates: List[str] = []
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_file: Dict[str, Any] = {}
        from_l2_by_sid: Dict[str, List[int]] = {}

        for item in enriched_items:
            item_l2_set = set(item.get("from_summary_S1_l2_list", []))
            if not item_l2_set:
                continue
            if not item_l2_set.issubset(merged_l2_set):
                continue

            merged_related_summary_s1_ids.extend(
                normalize_id_list(item.get("related_summary_S1_id_list", []))
            )
            merged_title_candidates.extend(item.get("summary_S2_title_candidates(tmp)", []) or [])
            merged_caption_candidates.extend(item.get("summary_S2_caption_candidates(tmp)", []) or [])

            cap_map = item.get("from_summary_S1_caption", {}) or {}
            kw_map = item.get("from_summary_S1_keywords", {}) or {}
            file_map = item.get("from_summary_S1_file", {}) or {}
            l2_map = item.get("from_summary_S1_l2_list_by_sid", {}) or {}

            for sid in sorted(set(list(cap_map.keys()) + list(kw_map.keys()) + list(file_map.keys()) + list(l2_map.keys())), key=lambda x: id_sort_key(str(x))):
                sid_str = str(sid)
                sid_int = int(sid_str) if sid_str.isdigit() else sid_str
                if sid_str not in from_caption:
                    from_caption[sid_str] = cap_map.get(sid, cap_map.get(sid_str, cap_map.get(sid_int, "")))
                if sid_str not in from_keywords:
                    from_keywords[sid_str] = kw_map.get(sid, kw_map.get(sid_str, kw_map.get(sid_int, {})))
                if sid_str not in from_file:
                    from_file[sid_str] = file_map.get(sid, file_map.get(sid_str, file_map.get(sid_int, "")))
                if sid_str not in from_l2_by_sid:
                    l2_value = l2_map.get(sid, l2_map.get(sid_str, l2_map.get(sid_int, [])))
                    if isinstance(l2_value, list):
                        from_l2_by_sid[sid_str] = normalize_int_list(l2_value)
                    else:
                        from_l2_by_sid[sid_str] = []

        seen = set()
        merged_title_candidates_unique: List[str] = []
        for text in merged_title_candidates:
            text = str(text).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            merged_title_candidates_unique.append(text)

        seen = set()
        merged_caption_candidates_unique: List[str] = []
        for text in merged_caption_candidates:
            text = str(text).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            merged_caption_candidates_unique.append(text)

        merged_related_summary_s1_ids = sorted(set(merged_related_summary_s1_ids), key=id_sort_key)

        merged_output.append(
            {
                "related_summary_S1_id_list": merged_related_summary_s1_ids,
                "len_related_summary_S1_id_list": len(merged_related_summary_s1_ids),
                "summary_S2_title_candidates(tmp)": merged_title_candidates_unique,
                "summary_S2_caption_candidates(tmp)": merged_caption_candidates_unique,
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_file": from_file,
                "from_summary_S1_l2_list_by_sid": from_l2_by_sid,
                "from_summary_S1_l2_list": merged_l2_ids,
            }
        )

    if group_sizes:
        print("max_group_size:", max(group_sizes))
        print("avg_group_size:", sum(group_sizes) / len(group_sizes))

    output_dir = os.path.join(
        args.save_dir,
        f"step3_{args.sort_mode}",
        f"step3_{args.merge_similar_thresh}_{args.length_ratio_threshold}_{args.overlap_ratio_threshold}",
    )
    dump_json(os.path.join(output_dir, "merged_related_summary_S1_info_l2.json"), merged_output)
    print(f"done. merged_groups={len(merged_output)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
