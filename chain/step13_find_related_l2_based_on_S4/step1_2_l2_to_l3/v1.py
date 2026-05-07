import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List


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
    return str(value or "").strip()


def build_l2_id_to_l3_id_map(hier_data: Dict[str, Any]) -> Dict[str, str]:
    l2_to_l3: Dict[str, str] = {}

    for _, l6_event in hier_data.get("L6_event", {}).items():
        for _, l5_event in l6_event.get("sub_L5_event", {}).items():
            for l4_event_idx, l4_event in l5_event.get("sub_L4_event", {}).items():
                for l3_event_idx, l3_event in l4_event.get("sub_L3_event", {}).items():
                    l3_id = f"{l4_event_idx}__{l3_event_idx}"
                    for l2_idx, _l2_event in l3_event.get("sub_L2_event", {}).items():
                        # user-required format:
                        # L2 id: f"{l4_event_idx}__{l3_event_idx}__{l2_idx}"
                        l2_id = f"{l4_event_idx}__{l3_event_idx}__{l2_idx}"
                        l2_to_l3[l2_id] = l3_id
    return l2_to_l3


def build_l2_idx_to_l3_id_map(
    l2_brief_mapping: Dict[str, str],
    l2_id_to_l3_id: Dict[str, str],
) -> Dict[str, Any]:
    l2_idx_to_l3_id: Dict[str, str] = {}
    l3_to_l2_idx: Dict[str, List[str]] = defaultdict(list)
    missing_l2_id_in_hier: Dict[str, str] = {}

    for l2_idx_num, l2_id in l2_brief_mapping.items():
        idx_key = normalize_id(l2_idx_num)
        l2_id_norm = normalize_id(l2_id)
        if not idx_key or not l2_id_norm:
            continue

        l3_id = l2_id_to_l3_id.get(l2_id_norm)
        if not l3_id:
            missing_l2_id_in_hier[idx_key] = l2_id_norm
            continue

        l2_idx_to_l3_id[idx_key] = l3_id
        l3_to_l2_idx[l3_id].append(idx_key)

    for l3_id in list(l3_to_l2_idx.keys()):
        seen = set()
        uniq: List[str] = []
        for idx_key in l3_to_l2_idx[l3_id]:
            if idx_key in seen:
                continue
            seen.add(idx_key)
            uniq.append(idx_key)
        l3_to_l2_idx[l3_id] = uniq

    return {
        "l2_idx_to_l3_id": l2_idx_to_l3_id,
        "l3_id_to_l2_idx": dict(l3_to_l2_idx),
        "missing_l2_idx_in_hier": missing_l2_id_in_hier,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build mapping from numeric l2 idx to l3 id."
    )
    parser.add_argument(
        "--hierarchical-caption-path",
        type=str,
        default=r"bench_datasets\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028.json",
        help="Path to hierarchical caption json.",
    )
    parser.add_argument(
        "--l2-brief-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"
        ),
        help="Path to l2_brief_info.json (contains l2_brief_mapping).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_2_l2_to_l3\l2_idx_to_l3_id.json"
        ),
        help="Output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    hier_data = load_json(args.hierarchical_caption_path)
    if not isinstance(hier_data, dict):
        raise TypeError(f"hierarchical caption json must be dict: {args.hierarchical_caption_path}")

    l2_brief_info = load_json(args.l2_brief_info_path)
    if not isinstance(l2_brief_info, dict):
        raise TypeError(f"l2_brief_info json must be dict: {args.l2_brief_info_path}")
    l2_brief_mapping = l2_brief_info.get("l2_brief_mapping", {})
    if not isinstance(l2_brief_mapping, dict):
        raise TypeError("l2_brief_mapping must be dict")

    l2_id_to_l3_id = build_l2_id_to_l3_id_map(hier_data)
    mapped = build_l2_idx_to_l3_id_map(l2_brief_mapping, l2_id_to_l3_id)

    out = {
        "meta": {
            "hierarchical_caption_path": args.hierarchical_caption_path,
            "l2_brief_info_path": args.l2_brief_info_path,
            "l2_id_to_l3_id_count": len(l2_id_to_l3_id),
            "l2_brief_mapping_count": len(l2_brief_mapping),
            "l2_idx_to_l3_id_count": len(mapped["l2_idx_to_l3_id"]),
            "missing_l2_idx_in_hier_count": len(mapped["missing_l2_idx_in_hier"]),
        },
        "l2_id_to_l3_id": l2_id_to_l3_id,
        "l2_idx_to_l3_id": mapped["l2_idx_to_l3_id"],
        "l3_id_to_l2_idx": mapped["l3_id_to_l2_idx"],
        "missing_l2_idx_in_hier": mapped["missing_l2_idx_in_hier"],
    }

    dump_json(args.save_path, out)
    print(f"done. save_path={args.save_path}")
    print(
        f"l2_idx_to_l3_id_count={out['meta']['l2_idx_to_l3_id_count']}, "
        f"missing={out['meta']['missing_l2_idx_in_hier_count']}"
    )


if __name__ == "__main__":
    main()
