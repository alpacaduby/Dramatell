import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List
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
        json.dump(data, fw, ensure_ascii=False, indent=2)


def to_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except Exception:
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Map S4 summaries to S3 ids (top-down mapping)")
    parser.add_argument(
        "--s4-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step4_process_S4\S4_info.json",
        help="Path to S4 info json",
    )
    parser.add_argument(
        "--s3-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step3_process_S3\S3_info.json",
        help="Path to S3 info json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step6_map_topdown_tmp\S4_to_S3",
        help="Output directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    s4_info = load_json(args.s4_path)
    s3_info = load_json(args.s3_path)

    s3_id_to_idx: Dict[str, int] = {}
    for idx, item in enumerate(s3_info):
        s3_id = item.get("S3_id")
        if s3_id is not None:
            s3_id_to_idx[str(s3_id)] = idx

    s4_id_include_s3_id: Dict[str, List[str]] = {}
    s3_id_in_s4_summary: Dict[str, List[str]] = defaultdict(list)
    missing_s3_ids: List[str] = []

    for item in s4_info:
        s4_id = str(item.get("S4_id"))
        s3_ids = [s4_id]

        valid_s3_ids: List[str] = []
        for s3_id in s3_ids:
            if s3_id in s3_id_to_idx:
                valid_s3_ids.append(s3_id)
            else:
                missing_s3_ids.append(s3_id)

        valid_s3_ids = sorted(set(valid_s3_ids), key=lambda x: s3_id_to_idx.get(x, 10**9))
        s4_id_include_s3_id[s4_id] = valid_s3_ids

        for s3_id in valid_s3_ids:
            s3_id_in_s4_summary[s3_id].append(s4_id)

    for k, v in s3_id_in_s4_summary.items():
        s3_id_in_s4_summary[k] = sorted(set(v), key=lambda x: s3_id_to_idx.get(x, to_int(x, 10**9)))

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    dump_json(os.path.join(save_dir, "S4_id_include_S3_id.json"), s4_id_include_s3_id)
    dump_json(os.path.join(save_dir, "S3_id_in_S4_summary.json"), s3_id_in_s4_summary)
    dump_json(
        os.path.join(save_dir, "S4_to_S3_check_info.json"),
        {
            "num_s4": len(s4_info),
            "num_s3": len(s3_info),
            "num_mapped_s4": len(s4_id_include_s3_id),
            "num_missing_s3_ids": len(sorted(set(missing_s3_ids))),
            "missing_s3_ids": sorted(set(missing_s3_ids)),
        },
    )

    print(f"done. num_s4={len(s4_id_include_s3_id)}")
    print(f"missing_s3_ids={len(sorted(set(missing_s3_ids)))}")
    print(f"save_dir={args.save_dir}")


if __name__ == "__main__":
    main()
