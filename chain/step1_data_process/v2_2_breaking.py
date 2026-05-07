import argparse
from collections import defaultdict
import json
import os


def ensure_parent_dir(path):
    """创建文件的上级目录"""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def dump_json(path, data):
    """写入JSON文件（自动创建目录）"""
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def main():
    parser = argparse.ArgumentParser(
        description="Process hierarchical caption data and extract L2/L3/L4 details with time coverage"
    )

    # ===================== 核心修改：仅保留2个参数 =====================
    parser.add_argument(
        "--input_path",
        default=r"E:\华为实习\数据\515e612e-5da9-4ad9-95ed-084bb2692f321774660633401\captions_15dramas\captions_15dramas\breaking_bad_hierarchical_caption_Hiera_0205_3API_briefadaptlength_20260212.json",
        help="Path to the input hierarchical caption JSON file",
    )
    
    parser.add_argument(
        '--default_output_dir',
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process",
        help="Root directory for all output JSON files"
    )
    # ==================================================================

    # 解析命令行参数
    args = parser.parse_args()

    # ===================== 自动生成所有输出文件路径 =====================
    output_dir = args.default_output_dir
    # L4 输出路径
    l4_detail_output = os.path.join(output_dir, "l4_detail.json")
    l4_idx_output = os.path.join(output_dir, "l4_detail_idxlist.json")
    l4_time_output = os.path.join(output_dir, "l4_time.json")
    # L3 输出路径
    l3_detail_output = os.path.join(output_dir, "l3_detail.json")
    l3_brief_output = os.path.join(output_dir, "l3_brief.json")
    l3_idx_output = os.path.join(output_dir, "l3_detail_idxlist.json")
    l3_time_output = os.path.join(output_dir, "l3_time.json")
    # L2 输出路径
    l2_detail_output = os.path.join(output_dir, "l2_detail.json")
    l2_brief_output = os.path.join(output_dir, "l2_brief.json")
    l2_idx_output = os.path.join(output_dir, "l2_detail_idxlist.json")
    l2_time_output = os.path.join(output_dir, "l2_time.json")
    # ==================================================================

    # 初始化数据存储字典（原逻辑不变）
    l2_detailed_description_d = defaultdict(dict)
    l3_detailed_description_d = defaultdict(dict)
    l4_detailed_description_d = defaultdict(dict)
    l2_brief_description_d = defaultdict(dict)
    l3_brief_description_d = defaultdict(dict)
    l3_idx_list = []
    l2_idx_list = []
    l4_idx_list = []
    l4_time_dict = defaultdict(list)
    l3_time_dict = defaultdict(list)
    l2_time_dict = defaultdict(list)

    # 读取输入JSON文件（原逻辑不变）
    with open(args.input_path, "r", encoding="utf-8") as fr:
        data = json.load(fr)

    # 核心数据解析逻辑（完全保留，无任何修改）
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

    # 写入所有JSON文件（原逻辑不变）
    dump_json(l4_detail_output, l4_detailed_description_d)
    dump_json(l4_idx_output, l4_idx_list)
    dump_json(l4_time_output, l4_time_dict)

    dump_json(l3_detail_output, l3_detailed_description_d)
    dump_json(l3_brief_output, l3_brief_description_d)
    dump_json(l3_idx_output, l3_idx_list)
    dump_json(l3_time_output, l3_time_dict)

    dump_json(l2_detail_output, l2_detailed_description_d)
    dump_json(l2_brief_output, l2_brief_description_d)
    dump_json(l2_idx_output, l2_idx_list)
    dump_json(l2_time_output, l2_time_dict)

    # 打印结果
    print(f"L4 count: {len(l4_idx_list)}")
    print(f"L3 count: {len(l3_idx_list)}")
    print(f"L2 count: {len(l2_idx_list)}")
    print("Processing complete.")


if __name__ == "__main__":
    main()