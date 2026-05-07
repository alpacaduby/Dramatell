import argparse
from collections import defaultdict
import json
import os
import sys

sys.path.append("..")
sys.path.append("../..")
sys.path.append(".")
# from causal_chain.test_v6.utils import *  # noqa: F401,F403
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path





def merge_similar_lists(input_list, threshold=0.5):
    merged_list = []
    for source_idx, target_list in enumerate(input_list):
        target_set = set(target_list)
        found_similar_group = False

        for group in merged_list:
            merged_sub_list, source_dict = group
            merged_set = set(merged_sub_list)
            intersection_len = len(merged_set & target_set)
            union_len = len(merged_set | target_set)
            if union_len == 0:
                continue

            similarity = intersection_len / union_len
            if similarity > threshold:
                new_merged_sub_list = sorted(merged_set | target_set)
                source_dict[source_idx] = target_list
                group[0] = new_merged_sub_list
                found_similar_group = True
                break

        if not found_similar_group:
            new_group = [sorted(target_set), {source_idx: target_list}]
            merged_list.append(new_group)
    return merged_list


# def merge_smaller_group(groups):
#     merged_groups = []
#     for i, current in enumerate(groups):
#         current_ids = set(current[0])
#         is_subset_of_other = False

#         for j, other in enumerate(groups):
#             if i != j:
#                 other_ids = set(other[0])
#                 if current_ids.issubset(other_ids):
#                     is_subset_of_other = True
#                     break

#         if not is_subset_of_other:
#             merged_groups.append(current[0])
#     return merged_groups

def merge_smaller_group(
    groups,
    length_ratio_threshold=1.6,  # 大长度/小长度 > 该值 → 满足长度差异条件
    overlap_ratio_threshold=0.7   # 重叠数/小长度 ≥ 该值 → 满足高度重叠条件
):
    """
    按【广义子集规则】合并小组：长度比例达标 + 重叠比例达标 → 丢弃小列表，保留大列表
    :param groups: 输入列表，每个元素为 [id_list, ...] 格式（兼容原代码）
    :param length_ratio_threshold: 长度比例阈值，默认4.5（大/小 > 4.5 则长度差异足够大）
    :param overlap_ratio_threshold: 重叠比例阈值，默认0.7
    :return: 合并后的id列表（仅保留不被覆盖的大列表）
    """
    merged_groups = []
    # 转换为集合，方便计算交集
    id_groups = [set(group[0]) for group in groups]

    for i, current_set in enumerate(id_groups):
        current_len = len(current_set)
        need_merge = False  # 是否需要丢弃当前列表（合并到大列表）

        for j, other_set in enumerate(id_groups):
            if i == j:
                continue

            other_len = len(other_set)
            # 计算小/大列表长度
            min_len = min(current_len, other_len)
            max_len = max(current_len, other_len)
            # 计算重叠元素数量
            overlap_len = len(current_set & other_set)

            # ===================== 核心判断规则 =====================
            # 1. 长度比例：大集合长度 / 小集合长度 > 阈值
            # 2. 重叠比例：重叠元素数 / 小集合长度 ≥ 阈值
            # =========================================================
            if (
                max_len / min_len > length_ratio_threshold
                and overlap_len / min_len >= overlap_ratio_threshold
            ):
                # 当前列表是【更小的那个】→ 判定为需要合并（丢弃）
                if current_len < other_len:
                    need_merge = True
                    break

        # 不需要被合并 → 保留原列表
        if not need_merge:
            merged_groups.append(groups[i][0])

    return merged_groups


def convert_to_origin_id(int_id_list, map_dict):
    key_id_list = []
    for i in int_id_list:
        try:
            g2 = map_dict[str(i)]
        except Exception:
            g2 = map_dict[i]
        key_id_list.append(g2)
    return key_id_list


def convert_str_list_to_int(a):
    new_a = []
    for a0 in a:
        a1 = [int(x) for x in a0]
        a1 = list(set(a1))
        new_a.append(a1)
    return new_a


def sort_l2_ids_by_original_order(to_filter: list, sorted_ref: dict) -> list:
    sorted_ref_2 = []
    for _, v in sorted_ref.items():
        sorted_ref_2.append(v)
    return [item for item in sorted_ref_2 if item in to_filter]


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dirs",
        nargs="+",
        default=[
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\gemini-3.1-pro-preview",
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\gpt-5.3-chat-latest",
        ],
        help="List of input directories.",
    )
    parser.add_argument(
        "--l2_brief_path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_brief.json",
        help="Path to l2_brief_info.json",
    )
    parser.add_argument(
        "--l2_time_path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_time.json",
        help="Path to l2_time.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step2_merge_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7",
        help="Base output directory. Final output path will append sort_mode.",
    )
    parser.add_argument(
        "--merge_similar_thresh",
        type=float,
        default=0.6,
        help="Threshold for merge_similar_lists.",
    )
    parser.add_argument(
        "--length_ratio_threshold",
        type=float,
        default=1.6,
        help="Threshold for length_ratio.",
    )
    parser.add_argument(
        "--overlap_ratio_threshold",
        type=float,
        default=0.7,
        help="Threshold for overlap_ratio.",
    )
    parser.add_argument(
        "--sort_mode",
        type=str,
        default="sorted_by_first",
        choices=["sorted_by_first", "sorted_by_last"],
        help="Sort mode for merged groups.",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    with open(args.l2_brief_path, "r", encoding="utf-8") as fr:
        l2_info_all = json.load(fr)
    with open(args.l2_time_path, "r", encoding="utf-8") as fr:
        l2_time_all = json.load(fr)
    l2_brief_info_for_prompt = l2_info_all["l2_brief_info_for_prompt"]
    l2_brief_mapping = l2_info_all["l2_brief_mapping"]

    related_l2_id_list_all = []

    for input_dir in args.input_dirs:
        input_dir = get_long_path(input_dir)
        for i in os.listdir(input_dir):
            with open(os.path.join(input_dir, i), "r", encoding="utf-8") as fr:
                data = json.load(fr)
            try:
                for d in data["related_l2_id_list"]:
                    related_l2_id_list_all.append(d["caption_id"])
            except Exception:
                pass

    related_l2_id_list_all = convert_str_list_to_int(related_l2_id_list_all)
    related_l2_id_list_all = merge_similar_lists(
        related_l2_id_list_all, threshold=args.merge_similar_thresh
    )
    related_l2_id_list_all = merge_smaller_group(related_l2_id_list_all, length_ratio_threshold=args.length_ratio_threshold, overlap_ratio_threshold=args.overlap_ratio_threshold)

    if args.sort_mode == "sorted_by_first":
        related_l2_id_list_all.sort(key=lambda x: int(x[0]))
    elif args.sort_mode == "sorted_by_last":
        related_l2_id_list_all.sort(key=lambda x: int(x[-1]))

    new_related_l2_info_list_all = []
    len_cur_related_l2_id_list_all = []
    for cur_related_l2_id_list in related_l2_id_list_all:
        len_cur_related_l2_id_list = len(cur_related_l2_id_list)
        len_cur_related_l2_id_list_all.append(len_cur_related_l2_id_list)
        cur_related_l2_id_list.sort()
        cur_related_l2_key_list = convert_to_origin_id(cur_related_l2_id_list, l2_brief_mapping)
        from_l2_brief_caption = {}
        from_l2_brief_all_info = {}
        from_l2_brief_caption_id_map = {}
        from_l2_brief_caption_time_map = {}
        from_l2_brief_caption_id = cur_related_l2_id_list
        from_l2_brief_key_info = defaultdict(list)
        for r in cur_related_l2_id_list:
            r = int(r)
            from_l2_brief_caption[r] = l2_brief_info_for_prompt[str(r)]["caption"]
            from_l2_brief_all_info[r] = l2_brief_info_for_prompt[str(r)]
            or_k=l2_brief_mapping[str(r)]
            from_l2_brief_caption_id_map[r] = or_k
            or_k_time=l2_time_all[str(or_k)]
            from_l2_brief_caption_time_map[r] = or_k_time

        for _, v in from_l2_brief_all_info.items():
            from_l2_brief_key_info["implicit_info"].append(v["implicit_info"])
            from_l2_brief_key_info["event_correlations"].append(v["event_correlations"])
            from_l2_brief_key_info["key_objects"].extend(v["key_objects"])
            from_l2_brief_key_info["possible_related_l2_id"].extend(v["possible_related_l2_id"])
        from_l2_brief_key_info["possible_related_l2_id"] = list(
            set(from_l2_brief_key_info["possible_related_l2_id"])
        )
        from_l2_brief_key_info["possible_related_l2_id"] = sort_l2_ids_by_original_order(
            from_l2_brief_key_info["possible_related_l2_id"], l2_brief_mapping
        )

        new_related_l2_info_list_all.append(
            {
                "related_l2_key_list": cur_related_l2_key_list,
                "related_l2_id_list": cur_related_l2_id_list,
                "len_related_l2_id_list": len_cur_related_l2_id_list,
                "from_l2_brief_caption_id": from_l2_brief_caption_id,
                "from_l2_brief_caption": from_l2_brief_caption,
                "from_l2_brief_key_info": from_l2_brief_key_info,
                'from_l2_brief_caption_id_map': from_l2_brief_caption_id_map,
                "from_l2_brief_caption_time_map": from_l2_brief_caption_time_map,
                "from_l2_brief_all_info": from_l2_brief_all_info,
            }
        )

    print("max(len_cur_related_l2_id_list_all):", max(len_cur_related_l2_id_list_all))
    avg_len_cur_related_l2_id_list_all = sum(len_cur_related_l2_id_list_all) / len(
        len_cur_related_l2_id_list_all
    )
    print("avg_len_cur_related_l2_id_list_all:", avg_len_cur_related_l2_id_list_all)

    output_dir = os.path.join(args.output_dir, 'step2_'+args.sort_mode, 'step2_'+str(args.merge_similar_thresh)+'_'+str(args.length_ratio_threshold)+'_'+str(args.overlap_ratio_threshold))
    output_dir = get_long_path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "merged_related_l2_info.json"), "w", encoding="utf-8") as fw:
        json.dump(new_related_l2_info_list_all, fw, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
