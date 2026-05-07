import argparse
import json
import os
from typing import Any, Dict, List, Tuple


def get_long_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path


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


def find_first_existing_path(candidates: List[str]) -> str:
    for path in candidates:
        if os.path.exists(get_long_path(path)):
            return path
    raise FileNotFoundError("No existing path found in candidates:\n" + "\n".join(candidates))


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        ids = [normalize_id(v) for v in values]
    elif values in (None, ""):
        ids = []
    else:
        ids = [normalize_id(values)]
    return [v for v in ids if v]


def collect_target_s1_ids(possible_related_data: Dict[str, Any]) -> List[str]:
    s4_to_s1 = possible_related_data.get("all_related_S4_to_S1", {})
    if not isinstance(s4_to_s1, dict):
        raise TypeError("all_related_S4_to_S1 must be a dict.")

    all_s1_ids: List[str] = []
    for s1_values in s4_to_s1.values():
        all_s1_ids.extend(normalize_id_list(s1_values))

    return sorted(set(all_s1_ids), key=id_sort_key)


def build_s1_to_l2_caption_map(s1_info_data: Any) -> Dict[str, Dict[str, str]]:
    if not isinstance(s1_info_data, list):
        raise TypeError("S1_info.json must be a list.")

    s1_to_l2_caption: Dict[str, Dict[str, str]] = {}
    for item in s1_info_data:
        if not isinstance(item, dict):
            continue
        s1_id = normalize_id(item.get("S1_id"))
        if not s1_id:
            continue

        l2_caption_dict = item.get("from_l2_brief_caption", {})
        if isinstance(l2_caption_dict, dict):
            normalized_dict = {normalize_id(k): str(v) for k, v in l2_caption_dict.items()}
        else:
            normalized_dict = {}
        s1_to_l2_caption[s1_id] = normalized_dict

    return s1_to_l2_caption


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract from_l2_brief_caption by S1 ids in all_related_S4_to_S1."
    )
    parser.add_argument(
        "--possible-related-path",
        type=str,
        default=find_first_existing_path(
            [
                (
                    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
                    r"\step10_find_related_S1_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id"
                    r"\no_related_S4_group_merge\possible_related_S1_based_on_related_S4_id.json"
                ),
                (
                    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
                    r"\step10_find_related_S1_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id"
                    r"\possible_related_S1_based_on_related_S4_id.json"
                ),
            ]
        ),
        help="Path of possible_related_S1_based_on_related_S4_id.json",
    )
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
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_3_extract_l2_id\v1\s1_id_to_from_l2_brief_caption.json"
        ),
        help="Output json path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    possible_related_data = load_json(args.possible_related_path)
    s1_info_data = load_json(args.s1_info_path)

    target_s1_ids = collect_target_s1_ids(possible_related_data)
    s1_to_l2_caption_map = build_s1_to_l2_caption_map(s1_info_data)

    output_items: List[Dict[str, Any]] = []
    missing_s1_ids: List[str] = []

    for s1_id in target_s1_ids:
        l2_caption_dict = s1_to_l2_caption_map.get(s1_id)
        if l2_caption_dict is None:
            missing_s1_ids.append(s1_id)
            output_items.append(
                {
                    "S1_id": s1_id,
                    "from_l2_brief_caption": {},
                    "from_l2_brief_caption_list": [],
                    "from_l2_brief_caption_count": 0,
                    "exists_in_S1_info": False,
                }
            )
            continue

        l2_caption_values = list(l2_caption_dict.values())
        output_items.append(
            {
                "S1_id": s1_id,
                "from_l2_brief_caption": l2_caption_dict,
                "from_l2_brief_caption_list": l2_caption_values,
                "from_l2_brief_caption_count": len(l2_caption_values),
                "exists_in_S1_info": True,
            }
        )

    out = {
        "meta": {
            "possible_related_path": args.possible_related_path,
            "s1_info_path": args.s1_info_path,
            "total_target_s1_count": len(target_s1_ids),
            "matched_s1_count": len(target_s1_ids) - len(missing_s1_ids),
            "missing_s1_count": len(missing_s1_ids),
        },
        "missing_s1_ids": missing_s1_ids,
        "s1_id_to_from_l2_brief_caption": output_items,
    }

    dump_json(args.save_path, out)
    print(f"done. save_path={args.save_path}")


if __name__ == "__main__":
    main()
