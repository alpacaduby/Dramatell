import argparse
import json
import os
import sys
from typing import Any, Dict, List, Set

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


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def normalize_str_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        values = [values]
    out: List[str] = []
    seen: Set[str] = set()
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def collect_l2_key_objects(l2_brief_info_path: str) -> Dict[str, List[str]]:
    data = load_json(l2_brief_info_path)
    l2_brief_info = data.get("l2_brief_info", {})
    if not isinstance(l2_brief_info, dict):
        raise TypeError(f"l2_brief_info must be a dict: {l2_brief_info_path}")

    l2_id_to_key_objects: Dict[str, List[str]] = {}
    for l2_id, item in l2_brief_info.items():
        l2_id_str = normalize_text(l2_id)
        if not l2_id_str:
            continue
        if not isinstance(item, dict):
            l2_id_to_key_objects[l2_id_str] = []
            continue
        implicit_info = item.get("l2_brief_implicit_info", {})
        if not isinstance(implicit_info, dict):
            implicit_info = {}
        key_objects = normalize_str_list(implicit_info.get("key_objects", []))
        l2_id_to_key_objects[l2_id_str] = key_objects
    return l2_id_to_key_objects


def load_title_to_l2_id(title_json_path: str) -> List[Dict[str, Any]]:
    data = load_json(title_json_path)
    title_to_l2_id = data.get("title_to_l2_id", [])
    if not isinstance(title_to_l2_id, list):
        raise TypeError(f"title_to_l2_id must be a list: {title_json_path}")

    out: List[Dict[str, Any]] = []
    for item in title_to_l2_id:
        if not isinstance(item, dict):
            continue
        title = normalize_text(item.get("title", ""))
        if not title:
            continue
        l2_id_list = normalize_str_list(item.get("l2_id_list", []))
        out.append(
            {
                "title": title,
                "l2_id_list": l2_id_list,
                "l2_id_count": len(l2_id_list),
            }
        )
    return out


def build_matches(
    l2_id_to_key_objects: Dict[str, List[str]],
    title_to_l2_id: List[Dict[str, Any]],
) -> Dict[str, Any]:
    key_object_grouped: Dict[str, Dict[str, Any]] = {}
    l2_id_to_key_object_matches: Dict[str, List[Dict[str, Any]]] = {}

    for l2_id, key_objects in l2_id_to_key_objects.items():
        per_l2_matches: List[Dict[str, Any]] = []
        for key_object in key_objects:
            matched_titles: List[Dict[str, Any]] = []
            for title_item in title_to_l2_id:
                title = title_item["title"]
                if key_object not in title:
                    continue
                matched_titles.append(
                    {
                        "title": title,
                        "l2_id_list": title_item["l2_id_list"],
                        "l2_id_count": title_item["l2_id_count"],
                    }
                )

                grouped = key_object_grouped.setdefault(
                    key_object,
                    {
                        "key_object": key_object,
                        "source_l2_id_list": set(),
                        "matched_title_map": {},
                    },
                )
                grouped["source_l2_id_list"].add(l2_id)
                grouped["matched_title_map"][title] = {
                    "title": title,
                    "l2_id_list": title_item["l2_id_list"],
                    "l2_id_count": title_item["l2_id_count"],
                }

            per_l2_matches.append(
                {
                    "key_object": key_object,
                    "matched_titles": matched_titles,
                    "matched_title_count": len(matched_titles),
                }
            )
        l2_id_to_key_object_matches[l2_id] = per_l2_matches

    key_object_to_title_matches: List[Dict[str, Any]] = []
    for key_object in sorted(key_object_grouped):
        grouped = key_object_grouped[key_object]
        matched_titles = sorted(
            grouped["matched_title_map"].values(),
            key=lambda x: x["title"],
        )
        source_l2_id_list = sorted(grouped["source_l2_id_list"], key=lambda x: int(x) if x.isdigit() else x)
        key_object_to_title_matches.append(
            {
                "key_object": key_object,
                "source_l2_id_list": source_l2_id_list,
                "source_l2_id_count": len(source_l2_id_list),
                "matched_titles": matched_titles,
                "matched_title_count": len(matched_titles),
            }
        )

    unmatched_key_objects: List[Dict[str, Any]] = []
    for l2_id, per_l2_matches in l2_id_to_key_object_matches.items():
        for item in per_l2_matches:
            if item["matched_title_count"] == 0:
                unmatched_key_objects.append(
                    {
                        "l2_id": l2_id,
                        "key_object": item["key_object"],
                    }
                )

    return {
        "l2_id_to_key_object_matches": l2_id_to_key_object_matches,
        "key_object_to_title_matches": key_object_to_title_matches,
        "unmatched_key_objects": unmatched_key_objects,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect l2 key_objects and match them against titles in title_to_l2_id."
    )
    parser.add_argument(
        "--l2-brief-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"
        ),
    )
    parser.add_argument(
        "--l2-title-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_1_l2_title\v1\l2_id_to_title_up.json"
        ),
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step1_obj_in_l2_title\v1\key_object_in_l2_title.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    l2_id_to_key_objects = collect_l2_key_objects(args.l2_brief_info_path)
    title_to_l2_id = load_title_to_l2_id(args.l2_title_path)
    matched = build_matches(l2_id_to_key_objects, title_to_l2_id)

    result = {
        "meta": {
            "l2_brief_info_path": args.l2_brief_info_path,
            "l2_title_path": args.l2_title_path,
            "save_path": args.save_path,
            "l2_count": len(l2_id_to_key_objects),
            "title_count": len(title_to_l2_id),
            "matched_key_object_count": len(matched["key_object_to_title_matches"]),
            "unmatched_key_object_count": len(matched["unmatched_key_objects"]),
        },
        "l2_id_to_key_objects": l2_id_to_key_objects,
        "l2_id_to_key_object_matches": matched["l2_id_to_key_object_matches"],
        "key_object_to_title_matches": matched["key_object_to_title_matches"],
        "unmatched_key_objects": matched["unmatched_key_objects"],
    }

    dump_json(args.save_path, result)
    print(f"done. l2_count={len(l2_id_to_key_objects)}")
    print(f"matched_key_object_count={len(matched['key_object_to_title_matches'])}")
    print(f"unmatched_key_object_count={len(matched['unmatched_key_objects'])}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
