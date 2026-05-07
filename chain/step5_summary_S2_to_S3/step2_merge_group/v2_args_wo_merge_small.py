import argparse
import json
import os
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


def _get_by_str_or_int(d: Dict[Any, Any], sid: str, default: Any) -> Any:
    sid_int = int(sid) if sid.isdigit() else sid
    return d.get(sid, d.get(sid_int, default))


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge similar related_summary_S2_id_list groups")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_group\find_related_summary_S2_refine\chunk_size_40000_overlap_2000",
        help="step5 step1_group output root dir (contains multiple model subdirs)",
    )
    parser.add_argument(
        "--selected_models",
        nargs="+",
        default=["gemini-3.1-pro-preview"],
        help="optional, only process these model subdirs",
    )
    parser.add_argument("--merge_similar_thresh", type=float, default=0.8)
    parser.add_argument(
        "--sort_mode",
        type=str,
        default="sorted_by_first",
        choices=["sorted_by_first", "sorted_by_last"],
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_merge\v2_wo_merge_small",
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

        related_raw = data.get("related_summary_S2_id_list", []) or []
        summary_rel = data.get("summary_S2_relation", []) or []

        max_len = max(len(related_raw), len(summary_rel))
        for idx in range(max_len):
            ids: List[str] = []
            title = ""
            sb = ""

            if idx < len(related_raw):
                rel_item = related_raw[idx]
                if isinstance(rel_item, dict):
                    ids = normalize_id_list(
                        rel_item.get("caption_id", rel_item.get("related_summary_S2_id_list", []))
                    )
                    title = str(rel_item.get("title", "") or "")
                    sb = str(rel_item.get("summary_brief", "") or "")
                elif isinstance(rel_item, list):
                    ids = normalize_id_list(rel_item)

            if idx < len(summary_rel) and isinstance(summary_rel[idx], dict):
                s_item = summary_rel[idx]
                ids_from_summary = normalize_id_list(s_item.get("related_summary_S2_id_list", []))
                if not ids:
                    ids = ids_from_summary

                if not title:
                    title = str(s_item.get("summary_S3_title(tmp)", "") or "")
                if not sb:
                    sb = str(s_item.get("summary_S3_caption(tmp)", "") or "")

                title_map = s_item.get("from_summary_S2_title", {}) or {}
                cap_map = s_item.get("from_summary_S2_caption", {}) or {}
                kw_map = s_item.get("from_summary_S2_keywords", {}) or {}
                file_map = s_item.get("from_summary_S2_file", {}) or {}

                for sid in ids:
                    if sid in info_pool:
                        continue
                    info_pool[sid] = {
                        "title": _get_by_str_or_int(title_map, sid, ""),
                        "caption": _get_by_str_or_int(cap_map, sid, ""),
                        "keywords": _get_by_str_or_int(kw_map, sid, {}),
                        "file": _get_by_str_or_int(file_map, sid, ""),
                    }

            if not ids:
                continue
            related_lists.append(ids)
            group_key = tuple(ids)
            if title:
                title_pool[group_key].append(title)
            if sb:
                summary_brief_pool[group_key].append(sb)

    if not related_lists:
        print("未抽取到有效 related_summary_S2_id_list")
        return

    print(f"len(related_lists)={len(related_lists)}")
    merged = merge_similar_lists(related_lists, threshold=args.merge_similar_thresh)
    merged = [sorted(set(group[0]), key=id_sort_key) for group in merged if group and group[0]]
    print(f"len(merged)={len(merged)}")
    len_avg_merged = sum(len(ids) for ids in merged) / len(merged)
    print(f"len_avg_merged={len_avg_merged}")

    if args.sort_mode == "sorted_by_first":
        merged.sort(key=lambda x: id_sort_key(x[0]))
    else:
        merged.sort(key=lambda x: id_sort_key(x[-1]))

    merged_output: List[Dict[str, Any]] = []
    group_sizes: List[int] = []

    for ids in merged:
        group_sizes.append(len(ids))

        from_title: Dict[str, Any] = {}
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_file: Dict[str, Any] = {}
        for sid in ids:
            info = info_pool.get(sid, {})
            from_title[sid] = info.get("title", "")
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
                "related_summary_S2_id_list": ids,
                "len_related_summary_S2_id_list": len(ids),
                "summary_S3_title_candidates(tmp)": candidate_titles_unique,
                "summary_S3_caption_candidates(tmp)": candidate_summaries_unique,
                "from_summary_S2_title": from_title,
                "from_summary_S2_caption": from_caption,
                "from_summary_S2_keywords": from_keywords,
                "from_summary_S2_file": from_file,
            }
        )

    if group_sizes:
        print("max_group_size:", max(group_sizes))
        print("avg_group_size:", sum(group_sizes) / len(group_sizes))

    output_dir = os.path.join(
        args.output_dir,
        f"step2_{args.sort_mode}",
        f"step2_{args.merge_similar_thresh}",
    )
    dump_json(os.path.join(output_dir, "merged_related_summary_S2_info.json"), merged_output)
    print(f"done. merged_groups={len(merged_output)} output_dir={output_dir}")


if __name__ == "__main__":
    main()

