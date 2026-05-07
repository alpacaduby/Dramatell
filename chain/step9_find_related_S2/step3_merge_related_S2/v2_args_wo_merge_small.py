import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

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
    return str(raw).strip()


def id_sort_key(v: str) -> Tuple[int, Any]:
    if v.isdigit():
        return 0, int(v)
    return 1, v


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


def collect_group_files(input_root: str, selected_model_list: List[str]) -> List[str]:
    root = get_long_path(input_root)
    files: List[str] = []
    selected_model_list = selected_model_list or []

    for cur_root, _, names in os.walk(root):
        for name in names:
            if not (name.startswith("group_") and name.endswith(".json")):
                continue
            full_path = os.path.join(cur_root, name)
            if selected_model_list and not any(model_name in full_path for model_name in selected_model_list):
                continue
            files.append(full_path)

    return sorted(files, key=lambda x: id_sort_key(os.path.splitext(os.path.basename(x))[0].replace("group_", "")))


def collect_original_merged_items(
    original_merged_path: str,
    related_lists: List[List[str]],
    title_pool: Dict[Tuple[str, ...], List[str]],
    summary_brief_pool: Dict[Tuple[str, ...], List[str]],
    info_pool: Dict[str, Dict[str, Any]],
) -> None:
    data = load_json(original_merged_path)
    if not isinstance(data, list):
        raise TypeError(f"original merged data must be list: {original_merged_path}")

    for item in data:
        if not isinstance(item, dict):
            continue

        ids = normalize_id_list(item.get("related_summary_S2_id_list", []))
        if not ids:
            continue

        related_lists.append(ids)
        group_key = tuple(ids)

        for title in item.get("summary_S3_title_candidates(tmp)", []) or []:
            if title:
                title_pool[group_key].append(str(title))
        for summary_brief in item.get("summary_S3_caption_candidates(tmp)", []) or []:
            if summary_brief:
                summary_brief_pool[group_key].append(str(summary_brief))

        title_map = item.get("from_summary_S2_title", {}) or {}
        caption_map = item.get("from_summary_S2_caption", {}) or {}
        keywords_map = item.get("from_summary_S2_keywords", {}) or {}
        file_map = item.get("from_summary_S2_file", {}) or {}

        for sid in ids:
            if sid not in info_pool:
                info_pool[sid] = {
                    "title": title_map.get(sid, ""),
                    "caption": caption_map.get(sid, ""),
                    "keywords": keywords_map.get(sid, {}),
                    "file": file_map.get(sid, ""),
                }


def collect_new_group_items(
    new_group_dir: str,
    selected_model_list: List[str],
    related_lists: List[List[str]],
    title_pool: Dict[Tuple[str, ...], List[str]],
    summary_brief_pool: Dict[Tuple[str, ...], List[str]],
    info_pool: Dict[str, Dict[str, Any]],
) -> None:
    group_files = collect_group_files(new_group_dir, selected_model_list)

    for path in group_files:
        try:
            data = load_json(path)
        except Exception as exc:
            print(f"skip unreadable file: {path}, err={exc}")
            continue

        related = data.get("related_summary_S2_id_list", []) or []
        summary = data.get("summary_S2_relation", []) or []

        max_len = max(len(related), len(summary))
        for idx in range(max_len):
            ids: List[str] = []
            title = ""
            sb = ""

            if idx < len(related):
                rel_item = related[idx]
                if isinstance(rel_item, dict):
                    ids = normalize_id_list(rel_item.get("caption_id", rel_item.get("related_summary_S2_id_list", [])))
                    title = str(rel_item.get("title", "") or "")
                    sb = str(rel_item.get("summary_brief", "") or "")
                elif isinstance(rel_item, list):
                    ids = normalize_id_list(rel_item)

            if idx < len(summary) and isinstance(summary[idx], dict):
                s_item = summary[idx]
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
                    if sid not in info_pool:
                        info_pool[sid] = {
                            "title": title_map.get(sid, ""),
                            "caption": cap_map.get(sid, ""),
                            "keywords": kw_map.get(sid, {}),
                            "file": file_map.get(sid, ""),
                        }

            if not ids:
                continue

            related_lists.append(ids)
            group_key = tuple(ids)
            if title:
                title_pool[group_key].append(title)
            if sb:
                summary_brief_pool[group_key].append(sb)


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge original and new related_summary_S2_id_list groups")
    parser.add_argument(
        "--original_merged_path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step5_summary_S2_to_S3\step2_merge\v2_wo_merge_small\step2_sorted_by_first\step2_0.8\merged_related_summary_S2_info.json"
        ),
        help="Original merged S2 group json",
    )
    parser.add_argument(
        "--new_group_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step2_find_related_S2\v1"
        ),
        help="New step9 step2 output root dir",
    )
    parser.add_argument(
        "--selected_model_list",
        nargs="+",
        default=["gpt-5.3-chat-latest"],
        help="Only process new group files whose path contains these model names",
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
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step3_merge_related_S2\v2_wo_merge_small"
        ),
    )
    args = parser.parse_args()

    related_lists: List[List[str]] = []
    summary_brief_pool: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    title_pool: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    info_pool: Dict[str, Dict[str, Any]] = {}

    collect_original_merged_items(
        args.original_merged_path,
        related_lists,
        title_pool,
        summary_brief_pool,
        info_pool,
    )
    collect_new_group_items(
        args.new_group_dir,
        args.selected_model_list,
        related_lists,
        title_pool,
        summary_brief_pool,
        info_pool,
    )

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

        candidate_titles_unique = deduplicate_preserve_order(candidate_titles)
        candidate_summaries_unique = deduplicate_preserve_order(candidate_summaries)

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
