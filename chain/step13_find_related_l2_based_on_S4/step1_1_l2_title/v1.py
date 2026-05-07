import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, DefaultDict, Dict, Iterable, List, Tuple

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import get_long_path


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(get_long_path(parent), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    return str(value).strip()


def normalize_id(value: Any) -> str:
    return normalize_text(value)


def id_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    if raw.isdigit():
        return 0, int(raw)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 1, int(nums[-1])
    return 2, raw


def deduplicate_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def collect_json_files(root_dir: str) -> List[str]:
    files: List[str] = []
    for cur_root, _, names in os.walk(get_long_path(root_dir)):
        for name in names:
            if name.lower().endswith(".json"):
                files.append(os.path.join(cur_root, name))
    files.sort(key=lambda p: id_sort_key(os.path.splitext(os.path.basename(p))[0]))
    return files


def ensure_title_list(value: Any) -> List[str]:
    if isinstance(value, list):
        titles = [normalize_text(x) for x in value]
        return [x for x in titles if x]
    if isinstance(value, str):
        v = value.strip()
        return [v] if v else []
    return []


def extract_l2_to_titles(data: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    summary_s1 = data.get("summary_S1")
    if not isinstance(summary_s1, dict):
        return [], []

    from_l2 = summary_s1.get("from_l2_brief_caption")
    if not isinstance(from_l2, dict):
        return [], []

    l2_ids = [normalize_id(k) for k in from_l2.keys()]
    l2_ids = [x for x in l2_ids if x]
    title_list = ensure_title_list(summary_s1.get("summary_S1_title_list", []))
    return l2_ids, title_list


def build_l2_title_mapping(group_dir: str) -> Tuple[DefaultDict[str, List[str]], int, int]:
    l2_to_titles: DefaultDict[str, List[str]] = defaultdict(list)
    json_files = collect_json_files(group_dir)
    valid_file_count = 0

    for path in json_files:
        try:
            data = load_json(path)
        except Exception as exc:
            print(f"skip unreadable json: {path}, err={exc}")
            continue
        if not isinstance(data, dict):
            continue

        l2_ids, title_list = extract_l2_to_titles(data)
        if not l2_ids:
            continue
        valid_file_count += 1

        for l2_id in l2_ids:
            l2_to_titles[l2_id].extend(title_list)

    for l2_id, titles in list(l2_to_titles.items()):
        l2_to_titles[l2_id] = deduplicate_preserve_order(titles)

    return l2_to_titles, len(json_files), valid_file_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract l2_id -> summary_S1_title_list mapping from step3 summary json files."
    )
    parser.add_argument(
        "--group-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine"
            r"\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7_\v3\gpt-5.3-chat-latest"
        ),
        help="Directory containing summary json files.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_1_l2_title\v1\l2_id_to_title_up.json"
        ),
        help="Output json path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    l2_to_titles, file_count, valid_file_count = build_l2_title_mapping(args.group_dir)

    l2_items: List[Dict[str, Any]] = []
    title_to_l2_ids: DefaultDict[str, List[str]] = defaultdict(list)
    for l2_id in sorted(l2_to_titles.keys(), key=id_sort_key):
        titles = l2_to_titles[l2_id]
        l2_items.append(
            {
                "l2_id": l2_id,
                "title_list": titles,
                "title_count": len(titles),
            }
        )
        for title in titles:
            title_to_l2_ids[title].append(l2_id)

    out = {
        "meta": {
            "group_dir": args.group_dir,
            "json_file_count": file_count,
            "valid_file_count": valid_file_count,
            "matched_l2_id_count": len(l2_items),
        },
        "l2_id_to_title": l2_items,
        "title_to_l2_id": [
            {
                "title": title,
                "l2_id_list": sorted(set(ids), key=id_sort_key),
                "l2_id_count": len(set(ids)),
            }
            for title, ids in sorted(title_to_l2_ids.items(), key=lambda x: x[0])
        ],
    }

    dump_json(args.save_path, out)
    print(f"done. save_path={args.save_path}")


if __name__ == "__main__":
    main()
