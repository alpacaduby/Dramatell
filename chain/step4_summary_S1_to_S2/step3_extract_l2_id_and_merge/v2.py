import argparse
import json
import os
import re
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
        fw.write(format_json_inline_lists(data))
        fw.write("\n")


def format_json_inline_lists(data: Any, indent: int = 4, level: int = 0) -> str:
    if isinstance(data, dict):
        if not data:
            return "{}"
        items: List[str] = []
        pad = " " * (indent * level)
        child_pad = " " * (indent * (level + 1))
        for key, value in data.items():
            key_text = json.dumps(key, ensure_ascii=False)
            value_text = format_json_inline_lists(value, indent=indent, level=level + 1)
            items.append(f"{child_pad}{key_text}: {value_text}")
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"

    if isinstance(data, list):
        if not data:
            return "[]"
        if all(not isinstance(item, (dict, list)) for item in data):
            return json.dumps(data, ensure_ascii=False)

        pad = " " * (indent * level)
        child_pad = " " * (indent * (level + 1))
        items: List[str] = []
        for item in data:
            item_text = format_json_inline_lists(item, indent=indent, level=level + 1)
            items.append(f"{child_pad}{item_text}")
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"

    return json.dumps(data, ensure_ascii=False)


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


def merge_similar_lists(input_list: List[List[Any]], threshold: float = 0.6):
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
                if target_list and isinstance(target_list[0], str):
                    group[0] = sorted(merged_set | target_set, key=id_sort_key)
                else:
                    group[0] = sorted(merged_set | target_set)
                source_dict[source_idx] = target_list
                found_similar_group = True
                break

        if not found_similar_group:
            if target_list and isinstance(target_list[0], str):
                merged_target = sorted(target_set, key=id_sort_key)
            else:
                merged_target = sorted(target_set)
            merged_list.append([merged_target, {source_idx: target_list}])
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
            merged_groups.append(groups[i])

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


def collect_batch_files(input_root: str, selected_models: List[str]) -> List[str]:
    root = get_long_path(input_root)
    files: List[str] = []
    selected_models = selected_models or []

    for cur_root, _, names in os.walk(root):
        for name in names:
            if not (name.startswith("batch_") and name.endswith(".json")):
                continue
            full_path = os.path.join(cur_root, name)
            if selected_models and not any(m in full_path for m in selected_models):
                continue
            files.append(full_path)

    return sorted(files)


def get_value_by_sid(mapping: Any, sid: str, default: Any) -> Any:
    if not isinstance(mapping, dict):
        return default
    sid_int = int(sid) if sid.isdigit() else sid
    if sid in mapping:
        return mapping[sid]
    if sid_int in mapping:
        return mapping[sid_int]
    return default


def extract_raw_s1_ids(rel_item: Dict[str, Any], summary_item: Dict[str, Any], related_ids: List[str]) -> List[str]:
    candidates: List[str] = []

    for key in [
        "from_summary_S1_id_list",
        "S1_id_list",
        "from_S1_id_list",
    ]:
        value = rel_item.get(key)
        if value not in (None, ""):
            candidates.extend(normalize_id_list(value))

    for key in [
        "from_summary_S1_id_list",
        "S1_id_list",
        "from_S1_id_list",
    ]:
        value = summary_item.get(key)
        if value not in (None, ""):
            candidates.extend(normalize_id_list(value))

    for key in ["from_summary_S1_caption", "from_summary_S1_keywords", "from_summary_S1_file"]:
        value = summary_item.get(key, {}) or {}
        if isinstance(value, dict):
            candidates.extend(normalize_id_list(list(value.keys())))

    if not candidates:
        candidates.extend(related_ids)

    return sorted(set(candidates), key=id_sort_key)


def extract_items_from_step1_dir(input_dir: str, selected_models: List[str]) -> List[Dict[str, Any]]:
    batch_files = collect_batch_files(input_dir, selected_models)
    if not batch_files:
        return []

    raw_items: List[Dict[str, Any]] = []
    for path in batch_files:
        try:
            data = load_json(path)
        except Exception as exc:
            print(f"skip unreadable file: {path}, err={exc}")
            continue

        related = data.get("related_summary_S1_id_list", []) or []
        summary = data.get("summary_S1_relation", []) or []
        if not isinstance(related, list):
            continue

        for idx, rel_item in enumerate(related):
            if not isinstance(rel_item, dict):
                continue
            related_ids = normalize_id_list(rel_item.get("caption_id", []))
            if not related_ids:
                continue

            summary_item = summary[idx] if idx < len(summary) and isinstance(summary[idx], dict) else {}
            raw_s1_ids = extract_raw_s1_ids(rel_item, summary_item, related_ids)

            title = rel_item.get("title", "")
            summary_brief = rel_item.get("summary_brief", "")
            raw_items.append(
                {
                    "related_summary_S1_id_list": related_ids,
                    "summary_S2_title_candidates(tmp)": [str(title)] if str(title).strip() else [],
                    "summary_S2_caption_candidates(tmp)": [str(summary_brief)] if str(summary_brief).strip() else [],
                    "from_summary_S1_caption": summary_item.get("from_summary_S1_caption", {}) or {},
                    "from_summary_S1_keywords": summary_item.get("from_summary_S1_keywords", {}) or {},
                    "from_summary_S1_file": summary_item.get("from_summary_S1_file", {}) or {},
                    "from_related_summary_S1_id_list_before_merge": [
                        {
                            "related_summary_S1_id_list": related_ids,
                            "S1_id_list": raw_s1_ids,
                        }
                    ],
                }
            )

    return raw_items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract S1 l2 ids and merge groups by l2 similarity from step1 directory")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_v2_refine\chunk_size_30000_overlap_2000",
    )
    parser.add_argument(
        "--selected-models",
        nargs="+",
        # default=["gpt-5.3-chat-latest","gemini-3.1-pro-preview"],
        default=["gemini-3.1-pro-preview"],
        help="only process these model subdirectories; pass empty to process all",
    )
    parser.add_argument("--merge_similar_thresh", type=float, default=0.7)
    parser.add_argument("--length_ratio_threshold", type=float, default=1.7)
    parser.add_argument("--overlap_ratio_threshold", type=float, default=0.8)
    parser.add_argument(
        "--sort_mode",
        type=str,
        default="sorted_by_first",
        choices=["sorted_by_first", "sorted_by_last"],
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_extract_l2_id_and_merge\chunk_size_30000_overlap_2000\v2_gem",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raw_items = extract_items_from_step1_dir(args.input_dir, args.selected_models)
    if not raw_items:
        print("no valid groups found from input dir")
        return

    enriched_items: List[Dict[str, Any]] = []
    related_l2_lists: List[List[int]] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        l2_info = build_item_l2_info(item)
        enriched = dict(item)
        enriched.update(l2_info)
        enriched_items.append(enriched)
        related_l2_lists.append(l2_info["from_summary_S1_l2_list"])

    if not related_l2_lists:
        print("no valid from_summary_S1_l2_list")
        return

    len_input_items=len(enriched_items)
    print(f"len(input_items)={len_input_items}")
    merged = merge_similar_lists(related_l2_lists, threshold=args.merge_similar_thresh)
    len_merged_step1=len(merged)
    print(f"len(merged_step1)={len_merged_step1}")
    merged = merge_smaller_group(
        merged,
        length_ratio_threshold=args.length_ratio_threshold,
        overlap_ratio_threshold=args.overlap_ratio_threshold,
    )

    merged = [sorted(set(ids)) for ids, _ in merged if ids]
    len_merged_step2=len(merged)
    print(f"len(merged_step2)={len_merged_step2}")
    avg_len_merged_step2=sum(len(ids) for ids in merged) / len_merged_step2
    print(f"avg_related_S1_group_len={avg_len_merged_step2}")

    if args.sort_mode == "sorted_by_first":
        merged.sort(key=lambda x: x[0])
    else:
        merged.sort(key=lambda x: x[-1])

    merged_output: List[Dict[str, Any]] = []
    group_sizes: List[int] = []
    len_merged_related_summary_s1_ids_list: List[int] = []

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
        premerge_related_info: List[Dict[str, Any]] = []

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
            item_premerge_info = item.get("from_related_summary_S1_id_list_before_merge", []) or []
            if item_premerge_info:
                for info in item_premerge_info:
                    if not isinstance(info, dict):
                        continue
                    new_info = dict(info)
                    new_info["from_summary_S1_l2_list"] = normalize_int_list(
                        new_info.get("from_summary_S1_l2_list", item.get("from_summary_S1_l2_list", []))
                    )
                    premerge_related_info.append(new_info)
            else:
                premerge_related_info.append(
                    {
                        "related_summary_S1_id_list": normalize_id_list(item.get("related_summary_S1_id_list", [])),
                        "S1_id_list": normalize_id_list(list((item.get("from_summary_S1_l2_list_by_sid", {}) or {}).keys())),
                        "from_summary_S1_l2_list": normalize_int_list(item.get("from_summary_S1_l2_list", [])),
                    }
                )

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

        seen = set()
        premerge_related_info_unique: List[Dict[str, Any]] = []
        for info in premerge_related_info:
            if not isinstance(info, dict):
                continue
            related_ids = normalize_id_list(info.get("related_summary_S1_id_list", []))
            s1_ids = normalize_id_list(info.get("S1_id_list", []))
            l2_ids = normalize_int_list(info.get("from_summary_S1_l2_list", []))
            key = (tuple(related_ids), tuple(s1_ids), tuple(l2_ids))
            if key in seen:
                continue
            seen.add(key)
            premerge_related_info_unique.append(
                {
                    "related_summary_S1_id_list": related_ids,
                    "S1_id_list": s1_ids,
                    "from_summary_S1_l2_list": l2_ids,
                }
            )

        len_merged_related_summary_s1_ids = len(merged_related_summary_s1_ids)
        len_merged_related_summary_s1_ids_list.append(len_merged_related_summary_s1_ids)
        merged_output.append(
            {
                "related_summary_S1_id_list": merged_related_summary_s1_ids,
                "len_related_summary_S1_id_list": len_merged_related_summary_s1_ids,
                "summary_S2_title_candidates(tmp)": merged_title_candidates_unique,
                "merge_info": {
                    "before_merge": premerge_related_info_unique,
                    "after_merge": {
                        "related_summary_S1_id_list": merged_related_summary_s1_ids,
                        "from_summary_S1_l2_list": merged_l2_ids,
                    },
                },
                "summary_S2_caption_candidates(tmp)": merged_caption_candidates_unique,
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_file": from_file,
                "from_summary_S1_l2_list_by_sid": from_l2_by_sid,
                "from_summary_S1_l2_list": merged_l2_ids,
                "from_related_summary_S1_id_list_before_merge": premerge_related_info_unique,
                
            }
        )
        '''
          现在每个 merge 后的输出项里会额外记录：

        - from_related_summary_S1_id_list_before_merge[*].related_summary_S1_id_list
        - from_related_summary_S1_id_list_before_merge[*].S1_id_list
        - from_related_summary_S1_id_list_before_merge[*].from_summary_S1_l2_list

        以及新增：

        - merge_info.before_merge
        - merge_info.after_merge.related_summary_S1_id_list
        - merge_info.after_merge.from_summary_S1_l2_list

        按你的例子，如果两个元素被 merge，就会明确保留：

        - merge 前各自的 related_summary_S1_ids
        - merge 前各自的总 l2_id
        - merge 后总的 related_summary_S1_ids
        - merge 后总的总 l2_id
        
          merge_info.before_merge

        - 是一个列表，每个元素对应 merge 前的一个原始条目
        - 里面有：
            - related_summary_S1_id_list：这个原始条目的 related_summary_S1_ids
            - S1_id_list：这个原始条目实际覆盖到的 S1 id
            - from_summary_S1_l2_list：这个原始条目对应出来的总 l2_id

        merge_info.after_merge

        - 是 merge 完成后的总结果
        - 里面有：
            - related_summary_S1_id_list：merge 后总的 related_summary_S1_ids
            - from_summary_S1_l2_list：merge 后总的 l2_id

        所以对应关系是：

        - before_merge[i].related_summary_S1_id_list 对应 before_merge[i].from_summary_S1_l2_list
        - 所有 before_merge[*] 合并后，对应 after_merge.related_summary_S1_id_list 和 after_merge.from_summary_S1_l2_list
        '''
        
    max_len_merged_related_summary_s1_ids=max(len_merged_related_summary_s1_ids_list)
    avg_len_merged_related_summary_s1_ids=sum(len_merged_related_summary_s1_ids_list) / len(len_merged_related_summary_s1_ids_list)
    print("max_len_merged_related_summary_s1_ids:", max_len_merged_related_summary_s1_ids)
    print("avg_len_merged_related_summary_s1_ids:", avg_len_merged_related_summary_s1_ids)
    if group_sizes:
        max_group_size=max(group_sizes)
        avg_group_size=sum(group_sizes) / len(group_sizes)
        print("max_group_size:", max_group_size)
        print("avg_group_size:", avg_group_size)

    output_dir = os.path.join(
        args.save_dir,
        f"step3_{args.sort_mode}",
        f"step3_{args.merge_similar_thresh}_{args.length_ratio_threshold}_{args.overlap_ratio_threshold}",
    )
    dump_json(os.path.join(output_dir, "merged_related_summary_S1_info_l2.json"), merged_output)
    statistic={
        "len_input_items":len_input_items,
        "len_merged_step1":len_merged_step1,
        "len_merged_step2":len_merged_step2,
        "avg_l2_ids_size":avg_group_size,
        "max_l2_ids_size":max_group_size,
        "avg_len_merged_related_s1_ids":avg_len_merged_related_summary_s1_ids,
        "max_len_merged_related_s1_ids":max_len_merged_related_summary_s1_ids,
    }
    dump_json(os.path.join(output_dir, "merged_related_summary_S1_statistics.json"), statistic)
    print(f"done. merged_groups={len(merged_output)} output_dir={output_dir}")
    
    


if __name__ == "__main__":
    main()
