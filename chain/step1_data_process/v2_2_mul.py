import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fr:
        return json.load(fr)


def process_one_file(input_path: str) -> Dict[str, Any]:
    l2_detailed_description_d = defaultdict(dict)
    l3_detailed_description_d = defaultdict(dict)
    l4_detailed_description_d = defaultdict(dict)
    l2_brief_description_d = defaultdict(dict)
    l3_brief_description_d = defaultdict(dict)
    l3_idx_list: List[str] = []
    l2_idx_list: List[str] = []
    l4_idx_list: List[str] = []
    l4_time_dict = defaultdict(list)
    l3_time_dict = defaultdict(list)
    l2_time_dict = defaultdict(list)

    data = load_json(input_path)
    print(f'input_path:{input_path}')
    pass

    for l6_idx, l6_event in data.get("L6_event", {}).items():
        for l5_idx, l5_event in l6_event.get("sub_L5_event", {}).items():
            for l4_idx, l4_event in l5_event.get("sub_L4_event", {}).items():
                l4_info = l4_event.get("L4_info", {})
                l4_event_idx = l4_idx

                if "L4_description" in l4_info and "L4_time" in l4_info:
                    l4_description = l4_info["L4_description"]["L4_detailed_description"]
                    l4_time_dict[l4_event_idx] = l4_info["L4_time"]
                    l4_detailed_description_d[l4_event_idx] = l4_description
                    l4_idx_list.append(l4_event_idx)

                for l3_idx, l3_event in l4_event.get("sub_L3_event", {}).items():
                    l3_info = l3_event.get("L3_info", {})
                    l3_event_idx = l3_idx
                    composite_idx = f"{l4_event_idx}_{l3_event_idx}"

                    if "L3_description" in l3_info and "L3_time" in l3_info:
                        l3_description = l3_info["L3_description"]["L3_detailed_description"]
                        l3_brief = l3_info["L3_description"]["L3_brief_description"]

                        l3_idx_list.append(composite_idx)
                        l3_brief_description_d[composite_idx] = l3_brief
                        l3_detailed_description_d[composite_idx] = l3_description
                        l3_time_dict[composite_idx] = l3_info["L3_time"]

                    for l2_idx, l2_event in l3_event.get("sub_L2_event", {}).items():
                        l2_info = l2_event.get("L2_info", {})
                        l2_event_idx = f"{l4_event_idx}__{l3_event_idx}__{l2_idx}"

                        l2_description_info = l2_info.get("L2_description", {})
                        l2_detailed_description_d[l2_event_idx] = l2_description_info.get(
                            "L2_detailed_description"
                        )
                        l2_brief_description_d[l2_event_idx] = l2_description_info.get(
                            "L2_brief_description"
                        )
                        l2_time_dict[l2_event_idx] = l2_info.get("L2_time", [])
                        l2_idx_list.append(l2_event_idx)

    return {
        "l4_count": len(l4_idx_list),
        "l3_count": len(l3_idx_list),
        "l2_count": len(l2_idx_list),
    }


def validate_all_files(input_dir: str) -> Tuple[List[Dict[str, Any]], int, int]:
    results: List[Dict[str, Any]] = []
    passed = 0
    failed = 0

    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".json"):
            continue

        path = os.path.join(input_dir, name)
        try:
            counts = process_one_file(path)
            results.append(
                {
                    "file": name,
                    "passed": True,
                    "error": "",
                    **counts,
                }
            )
            passed += 1
        except Exception as exc:
            results.append(
                {
                    "file": name,
                    "passed": False,
                    "error": repr(exc),
                    "l4_count": 0,
                    "l3_count": 0,
                    "l2_count": 0,
                }
            )
            failed += 1

    return results, passed, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate whether each json file in a directory can be processed by step1_data_process/v2_2.py without saving outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"E:\华为实习\数据\515e612e-5da9-4ad9-95ed-084bb2692f321774660633401"
            r"\captions_15dramas\captions_15dramas"
        ),
        help="Directory containing multiple hierarchical caption json files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")

    results, passed, failed = validate_all_files(args.input_dir)

    print(f"total={len(results)} passed={passed} failed={failed}")
    for item in results:
        if item["passed"]:
            print(
                f"PASS\t{item['file']}\tL4={item['l4_count']}\tL3={item['l3_count']}\tL2={item['l2_count']}"
            )
        else:
            print(f"FAIL\t{item['file']}\t{item['error']}")


if __name__ == "__main__":
    main()
