import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Tuple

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


def find_first_existing_path(candidates: List[str]) -> str:
    for path in candidates:
        if os.path.exists(get_long_path(path)):
            return path
    raise FileNotFoundError("No existing path found in candidates:\n" + "\n".join(candidates))


def load_s2_id_list(s2_info_path: str) -> List[str]:
    data = load_json(s2_info_path)
    if not isinstance(data, list):
        raise TypeError(f"S2_info.json must be a list: {s2_info_path}")

    s2_ids: List[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        s2_id = normalize_id(item.get("S2_id"))
        if s2_id:
            s2_ids.append(s2_id)
    return sorted(set(s2_ids), key=id_sort_key)


def extract_title_from_dict(item: Dict[str, Any]) -> str:
    candidate_keys = [
        "title",
        "summary_S2_title",
        "summary_S2_title(tmp)",
        "summary_S3_title(tmp)",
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

            if "related_summary_S2_id_list" in node and title:
                rel_ids = node.get("related_summary_S2_id_list")
                # Some files store ids directly; some store nested dict items.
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


def build_s2_title_mapping(group_dir: str) -> Tuple[DefaultDict[str, List[str]], Dict[str, List[str]], int]:
    s2_to_titles: DefaultDict[str, List[str]] = defaultdict(list)
    title_to_s2_ids: DefaultDict[str, List[str]] = defaultdict(list)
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
            for s2_id in ids:
                s2_to_titles[s2_id].append(title)
            title_to_s2_ids[title].extend(ids)

    for s2_id, titles in list(s2_to_titles.items()):
        s2_to_titles[s2_id] = deduplicate_preserve_order(titles)

    normalized_title_to_s2_ids: Dict[str, List[str]] = {}
    for title, ids in title_to_s2_ids.items():
        normalized_title_to_s2_ids[title] = sorted(set(ids), key=id_sort_key)

    return s2_to_titles, normalized_title_to_s2_ids, len(json_files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract S2_id -> title mapping from find_related_summary_S2 outputs")
    parser.add_argument(
        "--s2-info-path",
        type=str,
        default=find_first_existing_path(
            [
                r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step0_preprocess_S2\S2_info.json",
            ]
        ),
        help="Path to S2_info.json",
    )
    parser.add_argument(
        "--group-dir",
        type=str,
        default=find_first_existing_path(
            [
                r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_group\find_related_summary_S2\chunk_size_40000_overlap_2000\gemini-3.1-pro-preview",
            ]
        ),
        help="Directory containing find_related_summary_S2 json files",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step1_2_extract_S2_title\v1\s2_id_to_title_up.json"
        ),
        help="Output json path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    s2_ids = load_s2_id_list(args.s2_info_path)
    s2_to_titles, title_to_s2_ids, file_count = build_s2_title_mapping(args.group_dir)

    output_items: List[Dict[str, Any]] = []
    for s2_id in s2_ids:
        titles = s2_to_titles.get(s2_id, [])
        output_items.append(
            {
                "S2_id": s2_id,
                "title_list": titles,
                "title_count": len(titles),
            }
        )

    out = {
        "meta": {
            "s2_info_path": args.s2_info_path,
            "group_dir": args.group_dir,
            "json_file_count": file_count,
            "total_s2_id_count": len(s2_ids),
            "matched_s2_id_count": sum(1 for item in output_items if item["title_count"] > 0),
            "unmatched_s2_id_count": sum(1 for item in output_items if item["title_count"] == 0),
        },
        "s2_id_to_title": output_items,
        "title_to_s2_id": [
            {
                "title": title,
                "S2_id_list": ids,
                "S2_id_count": len(ids),
            }
            for title, ids in sorted(title_to_s2_ids.items(), key=lambda x: x[0])
        ],
    }

    dump_json(args.save_path, out)
    print(f"done. save_path={args.save_path}")


if __name__ == "__main__":
    main()
