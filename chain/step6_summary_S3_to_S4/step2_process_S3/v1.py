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
    parser = argparse.ArgumentParser(description="step5: preprocess S3 summary files (from summary_S3).")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step3_summary\v4_wo_merge_small_theme_refine\gpt-5.3-chat-latest",
        help="step5 merged S3 directory (group_*.json)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step6_summary_S3_to_S4\step2_process_S3\S3_info.json",
        help="output json file path",
    )
    return parser.parse_args()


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
        if not file.endswith(".json") or file.startswith("_"):
            continue

        s3_id = extract_id_from_filename(file)
        file_path = get_long_path(os.path.join(input_dir, file))
        with open(file_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)

        summary_S3 = data.get("summary_S3", {})
        if not isinstance(summary_S3, dict):
            continue

        s3_info: Dict[str, Any] = dict(summary_S3)
        s3_info["S3_id"] = s3_id

        if "summary_S2_caption" in s3_info:
            s3_info["S3_caption"] = s3_info.pop("summary_S3_caption")
        if "summary_S2_keywords" in s3_info:
            s3_info["S3_keywords"] = s3_info.pop("summary_S3_keywords")
        if 'summary_S3_title' in s3_info:
            s3_info['S3_title']=s3_info.pop('summary_S3_title')
        s3_info['S3_path']=file_path

        s3_info2={}
        marks=['S3','S2']
        for m in marks:
            for k in s3_info.keys(): 
                if m in k and k not in s3_info2:
                    s3_info2[k]=s3_info[k]
        new_data.append(s3_info2)

    def sort_key(item: Dict[str, Any]) -> Any:
        raw = str(item.get("S3_id", ""))
        try:
            return int(raw)
        except Exception:
            return raw

    new_data.sort(key=sort_key)

    os.makedirs(get_long_path(os.path.dirname(args.save_path)), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(new_data, fw, ensure_ascii=False, indent=4)

    print(f"done. total={len(new_data)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()

