import argparse
from collections import defaultdict
import json
import os

def main():
    # --- 1. 解析命令行参数 (这部分无需改动) ---
    parser = argparse.ArgumentParser(description='Process hierarchical caption data and extract L4 details')
    # 输入文件路径
    parser.add_argument('--input_path', 
                        default=rf'bench_datasets\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028.json',
                        help='Path to the input hierarchical caption JSON file')
    # L4详细描述输出路径
    parser.add_argument('--l4_detail_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l4_detail.json',
                        help='Output path for L4 detailed description JSON file')
    # L4索引列表输出路径
    parser.add_argument('--l4_idx_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l4_detail_idxlist.json',
                        help='Output path for L4 index list JSON file')
    # L3详细描述输出路径
    parser.add_argument('--l3_detail_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l3_detail.json',
                        help='Output path for L3 detailed description JSON file')
    parser.add_argument('--l3_brief_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l3_brief.json',
                        help='Output path for L3 brief description JSON file')
    # L3索引列表输出路径
    parser.add_argument('--l3_idx_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l3_detail_idxlist.json',
                        help='Output path for L3 index list JSON file')
    # L3详细描述输出路径
    parser.add_argument('--l2_detail_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l2_detail.json',
                        help='Output path for L2 detailed description JSON file')
    parser.add_argument('--l2_brief_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l2_brief.json',
                        help='Output path for L2 brief description JSON file')
    # L2索引列表输出路径
    parser.add_argument('--l2_idx_output', 
                        default=rf'causal_chain\test_v6_tmp\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\l2_detail_idxlist.json',
                        help='Output path for L2 index list JSON file')
    
    args = parser.parse_args()

    # --- 2. 初始化数据结构 (这部分无需改动) ---
    l2_detailed_description_d = defaultdict(dict)
    l3_detailed_description_d = defaultdict(dict)
    l4_detailed_description_d = defaultdict(dict)
    l1_description_d = defaultdict(dict)
    l2_brief_description_d = defaultdict(dict)
    l3_brief_description_d = defaultdict(dict)
    l3_idx_list = []
    l2_idx_list = []
    l4_idx_list = []
    l4_range_dict = defaultdict(list)
    l3_range_dict = defaultdict(list)
    l2_range_dict = defaultdict(list)
    batch = []
    fps = 25

    # --- 3. 读取并处理数据 (***这是主要修改部分***) ---
    with open(args.input_path, 'r', encoding='utf-8') as fr:
        data = json.load(fr)
        
        # 新的嵌套循环，以适应新的JSON结构
        # 遍历 L6 -> L5 -> L4
        # 使用 .items() 同时获取事件ID（key）和事件数据（value）
        for l6_idx, l6_event in data.get('L6_event', {}).items():
            for l5_idx, l5_event in l6_event.get('sub_L5_event', {}).items():
                # 到达L4层，这里的 l4_event 就是原来代码中的 d4
                for l4_idx, l4_event in l5_event.get('sub_L4_event', {}).items():
                    
                    # --- L4 事件处理 ---
                    # 事件索引现在是字典的键 (e.g., "L4-0")
                    L4_event_idx = l4_idx 
                    
                    # 检查并提取L4的详细描述和时间
                    if 'L4_description' in l4_event['L4_info'] and 'L4_time' in l4_event['L4_info']:
                        L4_detailed_description = l4_event['L4_info']['L4_description']['L4_detailed_description']
                        l4_range_dict[L4_event_idx] = l4_event['L4_info']['L4_time']
                        l4_detailed_description_d[L4_event_idx] = L4_detailed_description
                        l4_idx_list.append(L4_event_idx)
                    
                    # --- L3 子事件处理 ---
                    # 遍历L4下的L3子事件
                    # 这里的 l3_event 就是原来代码中的 d3
                    for l3_idx, l3_event in l4_event.get('sub_L3_event', {}).items():
                        
                        # 事件索引是字典的键 (e.g., "L3-0")
                        L3_event_idx = l3_idx
                        
                        # 创建复合索引，如 "L4-0_L3-0"
                        composite_idx = f"{L4_event_idx}_{L3_event_idx}"
                        
                        # 检查并提取L3的描述和时间
                        if 'L3_description' in l3_event['L3_info'] and 'L3_time' in l3_event['L3_info']:
                            L3_detailed_description = l3_event['L3_info']['L3_description']['L3_detailed_description']
                            L3_brief_description = l3_event['L3_info']['L3_description']['L3_brief_description']
                            
                            l3_idx_list.append(composite_idx)
                            l3_brief_description_d[composite_idx] = L3_brief_description
                            l3_detailed_description_d[composite_idx] = L3_detailed_description
                            l3_range_dict[composite_idx] = l3_event['L3_info']['L3_time']
                        for l2_idx, d2 in l3_event.get('sub_L2_event', {}).items(): #假设L3的sub_events包含L2事件
                            L2_detailed_description = d2['L2_info']['L2_description']['L2_detailed_description']
                            L2_brief_description = d2['L2_info']['L2_description']['L2_brief_description']
                            L2_event_idx = l2_idx
                            # 构建L2索引（L4_L3_L2）
                            l2_idx = f"{L4_event_idx}__{L3_event_idx}__{L2_event_idx}"
                            l2_idx_list.append(l2_idx)
                            # 存储L2描述数据
                            l2_detailed_description_d[l2_idx] = L2_detailed_description
                            l2_brief_description_d[l2_idx] = L2_brief_description
                            # 存储L2时间范围
                            l2_range_dict[l2_idx] = d2['L2_info']['L2_time']

    # --- 4. 确保输出目录存在 (这部分无需改动) ---
    print(f"Ensuring output directory exists: {os.path.dirname(args.l4_detail_output)}")
    os.makedirs(os.path.dirname(args.l4_detail_output), exist_ok=True)
    print(f"Ensuring output directory exists: {os.path.dirname(args.l4_idx_output)}")
    os.makedirs(os.path.dirname(args.l4_idx_output), exist_ok=True)

    # --- 5. 保存处理结果到文件 (这部分无需改动) ---
    # print(f"Saving L4 details to: {args.l4_detail_output}")
    with open(args.l4_detail_output, 'w', encoding='utf-8') as f:
        json.dump(l4_detailed_description_d, f, ensure_ascii=False, indent=4)
    
    # print(f"Saving L4 index list to: {args.l4_idx_output}")
    with open(args.l4_idx_output, 'w', encoding='utf-8') as f:
        json.dump(l4_idx_list, f, ensure_ascii=False, indent=4)
        
    print(f"L3详细描述长度: {len(str(l3_detailed_description_d))}") 
    print(f"L3简要描述长度: {len(str(l3_brief_description_d))}") 
    print(f"L3详细描述长度（平均）: {len(str(l3_detailed_description_d))/len(l3_idx_list)}")  
    print(f"L3简要描述长度（平均）: {len(str(l3_brief_description_d))/len(l3_idx_list)}") 
    
    # print(f"Saving L3 details to: {args.l3_detail_output}")
    with open(args.l3_detail_output, 'w', encoding='utf-8') as f:
        json.dump(l3_detailed_description_d, f, ensure_ascii=False, indent=4)
        
    with open(args.l3_brief_output, 'w', encoding='utf-8') as f:
        json.dump(l3_brief_description_d, f, ensure_ascii=False, indent=4)
    
    # print(f"Saving L3 index list to: {args.l3_idx_output}")
    with open(args.l3_idx_output, 'w', encoding='utf-8') as f:
        json.dump(l3_idx_list, f, ensure_ascii=False, indent=4)
        
    # 新增保存L2相关数据
    print(f"L2详细描述长度: {len(str(l2_detailed_description_d))}")
    print(f"L2简要描述长度: {len(str(l2_brief_description_d))}")  
    print(f"L2详细描述长度（平均）: {len(str(l2_detailed_description_d))/len(l2_idx_list)}")  
    print(f"L2简要描述长度（平均）: {len(str(l2_brief_description_d))/len(l2_idx_list)}")  
    

    # 保存L2详细描述
    l2_detail_path = args.l2_detail_output
    with open(l2_detail_path, 'w', encoding='utf-8') as f:
        json.dump(l2_detailed_description_d, f, ensure_ascii=False, indent=4)

    # 保存L2简要描述
    l2_brief_path = args.l2_brief_output
    with open(l2_brief_path, 'w', encoding='utf-8') as f:
        json.dump(l2_brief_description_d, f, ensure_ascii=False, indent=4)

    # 保存L2索引列表
    l2_idx_path = args.l2_idx_output
    with open(l2_idx_path, 'w', encoding='utf-8') as f:
        json.dump(l2_idx_list, f, ensure_ascii=False, indent=4)

    # # 可选：保存L2时间范围
    # l2_range_path = args.l2_range_path
    # with open(l2_range_path, 'w', encoding='utf-8') as f:
    #     json.dump(l2_range_dict, f, ensure_ascii=False, indent=4)
        
    print("Processing complete.")

if __name__ == '__main__':
    main()