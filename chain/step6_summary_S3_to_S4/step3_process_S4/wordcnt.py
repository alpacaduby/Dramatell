import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import get_long_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step5: preprocess S4 summary files (from step2_summary).")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_summary\target_total_chars_60000_refine\gemini-3.1-pro-preview",
        help="step5 S4 summary directory (group_*.json)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step4_process_S4\S4_info.json",
        help="output json file path",
    )
    return parser.parse_args()


def extract_id_from_filename(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem


def main() -> None:
    args = parse_args()

    input_dir = get_long_path(args.input_dir)
    save_path = get_long_path(args.save_path)

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")

    new_data: List[Dict[str, Any]] = []
    summary_S4_all=''
    summary_S4_list = []

    for file in os.listdir(input_dir):
        if not file.endswith(".json"):
            continue

        s4_id = extract_id_from_filename(file)
        file_path = get_long_path(os.path.join(input_dir, file))

        with open(file_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)

        s3 = data.get("S3", {})
        if not isinstance(s3, dict):
            s3 = {}

        summary_S4 = data.get("summary_S4", "")
        summary_S4_list.append(summary_S4)
        target_S4_len=data.get("input_info_summary_S4",{}).get("target_chars")
        print(f"target_S4_len: {target_S4_len}, len(summary_S4): {len(summary_S4)}")
        summary_S4_all += summary_S4 + " "

        

    def sort_key(item: Dict[str, Any]) -> Any:
        raw = str(item.get("S4_id", ""))
        nums = re.findall(r"\d+", raw)
        if nums:
            try:
                return int(nums[-1])
            except Exception:
                return raw
        return raw

    print(f"total words: {len(summary_S4_all)}")


if __name__ == "__main__":
    main()
