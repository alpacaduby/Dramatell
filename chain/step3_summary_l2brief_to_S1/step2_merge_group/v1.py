from collections import defaultdict
import copy
import json,os
import sys

sys.path.append('..')
sys.path.append('../..')
sys.path.append('.')
from causal_chain.test_v6.utils import *
from typing import List, Dict, Tuple

def get_long_path(path: str) -> str:
    """
    在 Windows 上补长路径前缀，避免深层目录写文件时报错。
    已经带前缀时直接返回，避免重复添加 `\\\\?\\`。
    """
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path

def merge_similar_lists(input_list, threshold=0.5):
    """
    合并列表中元素相似的子列表，自动为每个原始子列表分配索引作为来源标识
    
    参数:
        input_list: 输入列表，格式为[[0,1,2,3],[2,3,4,5],...]
        threshold: 相似度阈值，相似度 = 交集长度 / 并集长度，默认0.5
    
    返回:
        merged_list: 合并后的列表，每个元素格式为[合并后的有序列表, {来源索引: 原始子列表, ...}]
    """
    merged_list = []
    # 遍历输入列表，使用索引作为来源标识
    for source_idx, target_list in enumerate(input_list):
        target_set = set(target_list)
        found_similar_group = False
        
        # 检查是否与已合并的组相似
        for group in merged_list:
            merged_sub_list, source_dict = group
            merged_set = set(merged_sub_list)
            
            # 计算相似度
            intersection_len = len(merged_set & target_set)
            union_len = len(merged_set | target_set)
            if union_len == 0:  # 避免除以零
                continue
            
            similarity = intersection_len / union_len
            if similarity > threshold:
                # 合并两个集合并排序
                new_merged_sub_list = sorted(merged_set | target_set)
                # 记录来源信息（索引: 原始子列表）
                source_dict[source_idx] = target_list
                # 更新合并后的子列表
                group[0] = new_merged_sub_list
                found_similar_group = True
                break
        
        # 如果没有找到相似组，创建新组
        if not found_similar_group:
            new_group = [sorted(target_set), {source_idx: target_list}]
            merged_list.append(new_group)
    return merged_list

def merge_smaller_group(groups): 
    """
    去除groups中的子集组，只保留不被任何其他组包含的组
    
    参数:
        groups: merge_similar_lists的输出结果，格式为[合并后的列表, 来源字典]的列表
    
    返回:
        merged_groups: 去除子集后的结果列表
    """
    merged_groups = []
    for i, current in enumerate(groups):
        current_ids = set(current[0])  # 当前组的元素集合
        is_subset_of_other = False
        
        # 检查当前组是否是其他组的子集
        for j, other in enumerate(groups):
            if i != j:  # 排除自身
                other_ids = set(other[0])  # 其他组的元素集合
                if current_ids.issubset(other_ids):  # 判断是否为子集
                    is_subset_of_other = True
                    break
        
        # 不是任何组的子集，保留该组
        if not is_subset_of_other:
            merged_groups.append(current[0])
    return merged_groups

# def convert_to_origin_id(int_id_list,map_dict): 
#     key_id_list=[]
#     for g in int_id_list: 
#         g2=[map_dict[i] for i in g]
#         key_id_list.append(g2)  
#     return key_id_list

def convert_to_origin_id(int_id_list,map_dict): 
    key_id_list=[]
    for i in int_id_list: 
        try:
            g2=map_dict[str(i)]
        except: 
            g2=map_dict[i]
        key_id_list.append(g2)  
    return key_id_list

def convert_str_list_to_int(a): 
    new_a=[]
    for a0 in a: 
        a1=[int(x) for x in a0]
        a1=list(set(a1))
        new_a.append(a1)
    return new_a





def sort_l2_ids_by_original_order(to_filter: list, sorted_ref: dict) -> list:
    """
    按已排序参考列表的顺序，筛选出待筛选列表中的元素
    :param to_filter: 待筛选的元素列表
    :param sorted_ref: 已排序的参考列表
    :return: 按参考顺序排序后的结果列表
    """
    sorted_ref_2=[]
    for k,v in sorted_ref.items():
        sorted_ref_2.append(v)
    return [item for item in sorted_ref_2 if item in to_filter]
    
input_dirs=[
    rf"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\gemini-3.1-pro-preview",
    rf"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\gpt-5.3-chat-latest",
]
l2_brief_path=rf"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"

output_dir=rf"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step2_merge_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7"
mode='sorted_by_first'

with open(l2_brief_path,'r',encoding='utf-8') as fr: 
    l2_info_all=json.load(fr)
l2_brief_info_for_prompt=l2_info_all['l2_brief_info_for_prompt']
l2_brief_mapping=l2_info_all['l2_brief_mapping']

related_l2_id_list_all=[]
related_l2_info_list_all=[]

for input_dir in input_dirs: 
    input_dir=get_long_path(input_dir)
    for i in os.listdir(input_dir): 
        with open(os.path.join(input_dir,i),'r',encoding='utf-8') as fr: 
            data=json.load(fr)
        try:
            for cntd,d in enumerate(data['related_l2_id_list']): 
                related_l2_id_list_all.append(d['caption_id'])
                related_l2_info_list_all.append(data['summary_S1'][cntd])
        except: 
            pass
        
# related_l2_id_key_list_all=convert_to_origin_id(related_l2_id_list_all,l2_brief_mapping)
related_l2_id_list_all=convert_str_list_to_int(related_l2_id_list_all)
related_l2_id_list_all=merge_similar_lists(related_l2_id_list_all,threshold=0.7)
related_l2_id_list_all=merge_smaller_group(related_l2_id_list_all)
# id_group=sort_l2_ids_by_original_order(id_group,l2_brief_mapping)
if mode=='sorted_by_first':
    related_l2_id_list_all.sort(key=lambda x: int(x[0]))

new_related_l2_info_list_all=[]
len_cur_related_l2_id_list_all=[]
for cur_related_l2_id_list in related_l2_id_list_all: 
    len_cur_related_l2_id_list=len(cur_related_l2_id_list)
    len_cur_related_l2_id_list_all.append(len_cur_related_l2_id_list)
    cur_related_l2_id_list.sort()
    cur_related_l2_key_list=convert_to_origin_id(cur_related_l2_id_list,l2_brief_mapping)
    from_l2_brief_caption={}
    from_l2_brief_all_info={}
    from_l2_brief_caption_id_map={}
    from_l2_brief_caption_id=cur_related_l2_id_list
    from_l2_brief_key_info=defaultdict(list)
    for r in cur_related_l2_id_list:
        r=int(r)
        from_l2_brief_caption[r]=l2_brief_info_for_prompt[str(r)]['caption']
        from_l2_brief_all_info[r]=l2_brief_info_for_prompt[str(r)]
        from_l2_brief_caption_id_map[r]=l2_brief_mapping[str(r)]
    
    for r,v in from_l2_brief_all_info.items(): 
        from_l2_brief_key_info['implicit_info'].append(v['implicit_info'])
        from_l2_brief_key_info['event_correlations'].append(v['event_correlations'])
        from_l2_brief_key_info['key_objects'].extend(v['key_objects'])
        from_l2_brief_key_info['possible_related_l2_id'].extend(v['possible_related_l2_id'])
    from_l2_brief_key_info['possible_related_l2_id']=list(set(from_l2_brief_key_info['possible_related_l2_id']))
    from_l2_brief_key_info['possible_related_l2_id']=sort_l2_ids_by_original_order(from_l2_brief_key_info['possible_related_l2_id'],l2_brief_mapping)
    
    new_related_l2_info_list_all.append({
        'related_l2_key_list':cur_related_l2_key_list,
        'related_l2_id_list':cur_related_l2_id_list,
        'len_related_l2_id_list':len_cur_related_l2_id_list,
        'from_l2_brief_caption_id':from_l2_brief_caption_id,
        'from_l2_brief_caption':from_l2_brief_caption,
        'from_l2_brief_key_info':from_l2_brief_key_info,
        'from_l2_brief_all_info':from_l2_brief_all_info,
    })

    
        
print('max(len_cur_related_l2_id_list_all):',max(len_cur_related_l2_id_list_all))
avg_len_cur_related_l2_id_list_all=sum(len_cur_related_l2_id_list_all)/len(len_cur_related_l2_id_list_all)
print('avg_len_cur_related_l2_id_list_all:',avg_len_cur_related_l2_id_list_all)

output_dir=get_long_path(output_dir)
os.makedirs(output_dir,exist_ok=True)
with open(os.path.join(output_dir,'merged_related_l2_info.json'),'w',encoding='utf-8') as fw: 
    json.dump(new_related_l2_info_list_all,fw,ensure_ascii=False,indent=4)
