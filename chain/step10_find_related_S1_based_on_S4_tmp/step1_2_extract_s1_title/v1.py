import argparse
import json
import os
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


def normalize_id(value: Any) -> str:
    return str(value).strip()


def id_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    if raw.isdigit():
        return 0, int(raw)
    return 1, raw


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        ids = [normalize_id(v) for v in values]
    elif values in (None, ""):
        ids = []
    else:
        ids = [normalize_id(values)]
    ids = [v for v in ids if v]
    return sorted(set(ids), key=id_sort_key)


def deduplicate_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def load_s1_id_list(s1_info_path: str) -> List[str]:
    data = load_json(s1_info_path)
    if not isinstance(data, list):
        raise TypeError(f"S1_info.json must be a list: {s1_info_path}")

    s1_ids: List[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        s1_id = normalize_id(item.get("S1_id"))
        if s1_id:
            s1_ids.append(s1_id)
    return sorted(set(s1_ids), key=id_sort_key)


def extract_title_from_dict(item: Dict[str, Any]) -> str:
    candidate_keys = [
        "title",
        "summary_S1_title",
        "summary_S1_title(tmp)",
        "summary_S2_title(tmp)",
    ]
    for key in candidate_keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def collect_relation_pairs(obj: Any, source_name: str) -> List[Tuple[List[str], str, str]]:
    pairs: List[Tuple[List[str], str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            title = extract_title_from_dict(node)

            if "caption_id" in node and title:
                ids = normalize_id_list(node.get("caption_id"))
                if ids:
                    pairs.append((ids, title, source_name))

            if "related_summary_S1_id_list" in node and title:
                rel_ids = node.get("related_summary_S1_id_list")
                if isinstance(rel_ids, list) and rel_ids and all(not isinstance(x, dict) for x in rel_ids):
                    ids = normalize_id_list(rel_ids)
                    if ids:
                        pairs.append((ids, title, source_name))

            for value in node.values():
                walk(value)
            return

        if isinstance(node, list):
            for value in node:
                walk(value)

    walk(obj)
    return pairs


def collect_json_files(root_dir: str) -> List[str]:
    files: List[str] = []
    for cur_root, _, names in os.walk(get_long_path(root_dir)):
        for name in names:
            if name.lower().endswith(".json"):
                files.append(os.path.join(cur_root, name))
    return sorted(files)


def build_s1_title_mapping(group_dir: str) -> Tuple[DefaultDict[str, List[str]], Dict[str, List[str]], int]:
    s1_to_titles: DefaultDict[str, List[str]] = defaultdict(list)
    title_to_s1_ids: DefaultDict[str, List[str]] = defaultdict(list)
    json_files = collect_json_files(group_dir)

    for path in json_files:
        try:
            data = load_json(path)
        except Exception as exc:
            print(f"skip unreadable json: {path}, err={exc}")
            continue

        for ids, title, _source in collect_relation_pairs(data, path):
            if not title:
                continue
            for s1_id in ids:
                s1_to_titles[s1_id].append(title)
            title_to_s1_ids[title].extend(ids)

    for s1_id, titles in list(s1_to_titles.items()):
        s1_to_titles[s1_id] = deduplicate_preserve_order(titles)

    normalized_title_to_s1_ids: Dict[str, List[str]] = {}
    for title, ids in title_to_s1_ids.items():
        normalized_title_to_s1_ids[title] = sorted(set(ids), key=id_sort_key)

    return s1_to_titles, normalized_title_to_s1_ids, len(json_files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract S1_id -> title mapping from find_related_summary_S1 outputs")
    parser.add_argument(
        "--s1-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json"
        ),
        help="Path to S1_info.json",
    )
    parser.add_argument(
        "--group-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_v2_refine\chunk_size_30000_overlap_2000\gemini-3.1-pro-preview"
        ),
        help="Directory containing find_related_summary_S1 json files",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_2_extract_S1_title\v1\s1_id_to_title_up.json"
        ),
        help="Output json path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    s1_ids = load_s1_id_list(args.s1_info_path)
    s1_to_titles, title_to_s1_ids, file_count = build_s1_title_mapping(args.group_dir)

    output_items: List[Dict[str, Any]] = []
    for s1_id in s1_ids:
        titles = s1_to_titles.get(s1_id, [])
        output_items.append(
            {
                "S1_id": s1_id,
                "title_list": titles,
                "title_count": len(titles),
            }
        )

    out = {
        "meta": {
            "s1_info_path": args.s1_info_path,
            "group_dir": args.group_dir,
            "json_file_count": file_count,
            "total_s1_id_count": len(s1_ids),
            "matched_s1_id_count": sum(1 for item in output_items if item["title_count"] > 0),
            "unmatched_s1_id_count": sum(1 for item in output_items if item["title_count"] == 0),
        },
        "s1_id_to_title": output_items,
        "title_to_s1_id": [
            {
                "title": title,
                "S1_id_list": ids,
                "S1_id_count": len(ids),
            }
            for title, ids in sorted(title_to_s1_ids.items(), key=lambda x: x[0])
        ],
    }

    dump_json(args.save_path, out)
    print(f"done. save_path={args.save_path}")


if __name__ == "__main__":
    main()
