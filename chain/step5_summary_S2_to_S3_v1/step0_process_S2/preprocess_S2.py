import argparse
import json
import os
from typing import Any, Dict, List
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step5: preprocess S2 summary files")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v3_refine\gemini-3.1-pro-preview",
        help="step4 summary S2 directory",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step0_process_S2\S2_info.json",
        help="output json file path",
    )
    return parser.parse_args()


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

        idx_file = file.split(".")[0]
        file_path = get_long_path(os.path.join(input_dir, file))
        with open(file_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)

        summary_s2 = data.get("summary_S2", {})
        if not isinstance(summary_s2, dict):
            continue

        
        summary_s2["S2_id"] = idx_file
        new_data.append(summary_s2)

    os.makedirs(get_long_path(os.path.dirname(args.save_path)), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(new_data, fw, ensure_ascii=False, indent=4)

    print(f"done. total={len(new_data)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
