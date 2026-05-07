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
    parser = argparse.ArgumentParser(description="Map S3 summaries to S2 ids (top-down mapping)")
    parser.add_argument(
        "--s3-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step3_process_S3\S3_info.json",
        help="Path to processed S3 info json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step6_map_topdown_tmp\S3_to_S2",
        help="Output directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    s3_info = load_json(args.s3_path)

    s3_id_include_s2_id: Dict[str, List[str]] = {}
    s2_id_in_s3_summary: Dict[str, List[str]] = defaultdict(list)

    for idx, item in enumerate(s3_info):
        s3_id_raw = item.get("S3_id", idx)
        s3_id = str(s3_id_raw)

        s2_ids = item.get("from_summary_S2_id_list", [])
        if not isinstance(s2_ids, list):
            s2_ids = []

        s2_ids = [str(x) for x in s2_ids if str(x).strip()]
        s2_ids = sorted(set(s2_ids), key=lambda x: to_int(x, 10**9))

        s3_id_include_s2_id[s3_id] = s2_ids

        for s2_id in s2_ids:
            s2_id_in_s3_summary[s2_id].append(s3_id)

    for k, v in s2_id_in_s3_summary.items():
        s2_id_in_s3_summary[k] = sorted(set(v), key=lambda x: to_int(x, 10**9))

    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    dump_json(os.path.join(save_dir, "S3_id_include_S2_id.json"), s3_id_include_s2_id)
    dump_json(os.path.join(save_dir, "S2_id_in_S3_summary.json"), s2_id_in_s3_summary)
    dump_json(
        os.path.join(save_dir, "S3_to_S2_check_info.json"),
        {
            "num_s3": len(s3_info),
            "num_mapped_s3": len(s3_id_include_s2_id),
            "num_unique_s2": len(s2_id_in_s3_summary),
        },
    )

    print(f"done. num_s3={len(s3_id_include_s2_id)}")
    print(f"num_unique_s2={len(s2_id_in_s3_summary)}")
    print(f"save_dir={args.save_dir}")


if __name__ == "__main__":
    main()
