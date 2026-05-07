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


# def get_long_path(path: str) -> str:
#     abs_path = os.path.abspath(path)
#     if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
#         return f"\\\\?\\{abs_path}"
#     return abs_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step4: preprocess S1 summary files")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7\gpt-5.3-chat-latest",
        help="step3 summary S1 directory",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json",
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
        file_path = os.path.join(input_dir, file)
        with open(file_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)

        data.pop("input_info_summary_S1", None)
        data.pop("step3_summary_l2brief_to_S1_step3_summary_output_refine_info", None)

        summary_s1 = data.get("summary_S1", {})
        if not isinstance(summary_s1, dict):
            continue

        from_l2_brief_all_info = summary_s1.get("from_l2_brief_all_info", {})
        from_l2_id_map: Dict[str, Any] = {}
        if isinstance(from_l2_brief_all_info, dict):
            for s1_id, related_l2_info in from_l2_brief_all_info.items():
                if isinstance(related_l2_info, dict):
                    l2_id = related_l2_info.get("l2_id")
                    if l2_id is not None:
                        from_l2_id_map[s1_id] = l2_id

        summary_s1["from_l2_id_map"] = from_l2_id_map
        summary_s1["S1_id"] = idx_file
        new_data.append(summary_s1)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(new_data, fw, ensure_ascii=False, indent=4)

    print(f"done. total={len(new_data)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
