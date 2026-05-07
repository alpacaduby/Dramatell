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


# def extract_id_from_filename(filename: str) -> str:
#     stem = os.path.splitext(os.path.basename(filename))[0]
#     return stem

def extract_id_from_filename(filename: str) -> str:
    base = os.path.basename(filename)
    stem = os.path.splitext(base)[0]
    nums = re.findall(r"\d+", stem)
    return nums[-1] if nums else stem


def main() -> None:
    args = parse_args()

    input_dir = get_long_path(args.input_dir)
    save_path = get_long_path(args.save_path)

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")

    new_data: List[Dict[str, Any]] = []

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

        s4_info: Dict[str, Any] = {
            "S4_id": s4_id,
            "S4_caption": data.get("summary_S4"),
            "from_S3_caption": s3.get("summary_S2_caption"),
            "from_S3_keywords": s3.get("summary_S2_keywords"),
            "from_S3_path": s3.get("merged_summary_s2_path"),
            "S4_path": file_path,
        }

        new_data.append(s4_info)

    def sort_key(item: Dict[str, Any]) -> Any:
        raw = str(item.get("S4_id", ""))
        nums = re.findall(r"\d+", raw)
        if nums:
            try:
                return int(nums[-1])
            except Exception:
                return raw
        return raw

    new_data.sort(key=sort_key)

    os.makedirs(get_long_path(os.path.dirname(args.save_path)), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(new_data, fw, ensure_ascii=False, indent=4)

    print(f"done. total={len(new_data)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
