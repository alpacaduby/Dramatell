import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

# def get_long_path(path: str) -> str:
#     abs_path = os.path.abspath(path)
#     if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
#         return f"\\\\?\\{abs_path}"
#     return abs_path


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


def merge_similar_lists(input_list: List[List[str]], threshold: float = 0.6):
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
                group[0] = sorted(merged_set | target_set, key=id_sort_key)
                source_dict[source_idx] = target_list
                found_similar_group = True
                break

        if not found_similar_group:
            merged_list.append([sorted(target_set, key=id_sort_key), {source_idx: target_list}])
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge similar related_summary_S1_id_list groups")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_v2_refine\chunk_size_30000_overlap_2000",
        help="step4 step1_group 输出根目录（包含多个模型子目录）",
    )
    parser.add_argument(
        "--selected_models",
        nargs="+",
        default=["gpt-5.3-chat-latest", "gemini-3.1-pro-preview"],
        help="可选，仅处理这些模型子目录",
    )
    parser.add_argument("--merge_similar_thresh", type=float, default=0.7)
    parser.add_argument("--length_ratio_threshold", type=float, default=1.6)
    parser.add_argument("--overlap_ratio_threshold", type=float, default=0.8)
    parser.add_argument(
        "--sort_mode",
        type=str,
        default="sorted_by_first",
        choices=["sorted_by_first", "sorted_by_last"],
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step2_merge\chunk_size_30000_overlap_2000",
    )
    args = parser.parse_args()

    batch_files = collect_batch_files(args.input_dir, args.selected_models)
    if not batch_files:
        print(f"未找到 batch 文件: {args.input_dir}")
        return

    related_lists: List[List[str]] = []
    summary_brief_pool: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    title_pool: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    info_pool: Dict[str, Dict[str, Any]] = {}

    for path in batch_files:
        try:
            data = load_json(path)
        except Exception as exc:
            print(f"跳过读取失败文件: {path}, err={exc}")
            continue

        related = data.get("related_summary_S1_id_list", []) or []
        summary = data.get("summary_S1_relation", []) or []

        for idx, rel_item in enumerate(related):
            if not isinstance(rel_item, dict):
                continue
            ids = normalize_id_list(rel_item.get("caption_id", []))
            if not ids:
                continue

            related_lists.append(ids)
            group_key = tuple(ids)
            title = rel_item.get("title", "")
            sb = rel_item.get("summary_brief", "")
            if title:
                title_pool[group_key].append(str(title))
            if sb:
                summary_brief_pool[group_key].append(str(sb))

            if idx < len(summary) and isinstance(summary[idx], dict):
                s_item = summary[idx]
                cap_map = s_item.get("from_summary_S1_caption", {}) or {}
                kw_map = s_item.get("from_summary_S1_keywords", {}) or {}
                file_map = s_item.get("from_summary_S1_file", {}) or {}
                for sid in ids:
                    if sid not in info_pool:
                        sid_int = int(sid) if sid.isdigit() else sid
                        info_pool[sid] = {
                            "caption": cap_map.get(sid, cap_map.get(sid_int, "")),
                            "keywords": kw_map.get(sid, kw_map.get(sid_int, {})),
                            "file": file_map.get(sid, file_map.get(sid_int, "")),
                        }

    if not related_lists:
        print("未抽取到有效 related_summary_S1_id_list")
        return

    print(f"len(related_lists)={len(related_lists)}")
    merged = merge_similar_lists(related_lists, threshold=args.merge_similar_thresh)
    merged = merge_smaller_group(
        merged,
        length_ratio_threshold=args.length_ratio_threshold,
        overlap_ratio_threshold=args.overlap_ratio_threshold,
    )

    merged = [sorted(set(ids), key=id_sort_key) for ids in merged if ids]
    print(f"len(merged)={len(merged)}")
    len_avg_avg_merged = sum(len(ids) for ids in merged) / len(merged)
    print(f"len_avg_merged={len_avg_avg_merged}")

    if args.sort_mode == "sorted_by_first":
        merged.sort(key=lambda x: id_sort_key(x[0]))
    else:
        merged.sort(key=lambda x: id_sort_key(x[-1]))

    merged_output: List[Dict[str, Any]] = []
    group_sizes: List[int] = []

    for ids in merged:
        group_sizes.append(len(ids))

        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_file: Dict[str, Any] = {}
        for sid in ids:
            info = info_pool.get(sid, {})
            from_caption[sid] = info.get("caption", "")
            from_keywords[sid] = info.get("keywords", {})
            from_file[sid] = info.get("file", "")

        candidate_titles: List[str] = []
        candidate_summaries: List[str] = []
        id_set = set(ids)
        for key, values in title_pool.items():
            if set(key).issubset(id_set):
                candidate_titles.extend(values)
        for key, values in summary_brief_pool.items():
            if set(key).issubset(id_set):
                candidate_summaries.extend(values)

        seen = set()
        candidate_titles_unique: List[str] = []
        for text in candidate_titles:
            if text in seen:
                continue
            seen.add(text)
            candidate_titles_unique.append(text)

        seen = set()
        candidate_summaries_unique: List[str] = []
        for text in candidate_summaries:
            if text in seen:
                continue
            seen.add(text)
            candidate_summaries_unique.append(text)

        merged_output.append(
            {
                "related_summary_S1_id_list": ids,
                "len_related_summary_S1_id_list": len(ids),
                "summary_S2_title_candidates(tmp)": candidate_titles_unique,
                "summary_S2_caption_candidates(tmp)": candidate_summaries_unique,
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_file": from_file,
            }
        )

    if group_sizes:
        print("max_group_size:", max(group_sizes))
        print("avg_group_size:", sum(group_sizes) / len(group_sizes))

    output_dir = os.path.join(
        args.output_dir,
        f"step2_{args.sort_mode}",
        f"step2_{args.merge_similar_thresh}_{args.length_ratio_threshold}_{args.overlap_ratio_threshold}",
    )
    dump_json(os.path.join(output_dir, "merged_related_summary_S1_info.json"), merged_output)
    print(f"done. merged_groups={len(merged_output)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
