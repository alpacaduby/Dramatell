import json,os

def get_long_path(path):
    """将路径转换为Windows长路径格式（添加\\?\前缀）"""
    # 转换为绝对路径
    abs_path = os.path.abspath(path)
    # 添加长路径前缀（仅对Windows有效）
    if os.name == 'nt':  # 只在Windows系统应用
        return f'\\\\?\\{abs_path}'
    return abs_path  # 非Windows系统直接返回绝对路径

# input_dir1=rf"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7\claude-sonnet-4-20250514-thinking"
# input_dir2=rf"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7\claude-sonnet-4-20250514-thinking"


# input_dir1=rf"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7\gemini-3-pro-preview"
# input_dir2=rf"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7\gemini-3-pro-preview"


input_dir1=rf"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7\gemini-3-pro-preview"
input_dir2=rf"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7\claude-sonnet-4-20250514-thinking"

input_dir1=get_long_path(input_dir1)
input_dir2=get_long_path(input_dir2)
for i1 in os.listdir(input_dir1): 
    with open(os.path.join(input_dir1,i1),'r',encoding='utf-8') as fr:
        data1=json.load(fr)
    with open(os.path.join(input_dir2,i1),'r',encoding='utf-8') as fr:
        data2=json.load(fr)
    related1=data1["related_l2_id_list"]
    caption_id1=[]
    for r in related1: 
        caption_id1.append(r['caption_id'])
        
    related2=data2["related_l2_id_list"]
    caption_id2=[]
    for r in related2: 
        caption_id2.append(r['caption_id'])
        
    print(caption_id1)
    print(caption_id2)
    
    # 为了比较子列表，先将它们转换为元组（因为列表不可哈希，不能直接用于集合操作）
    set1 = set(tuple(sublist) for sublist in caption_id1)
    set2 = set(tuple(sublist) for sublist in caption_id2)

    # 计算差集：在caption_id1中但不在caption_id2中的子列表
    diff1 = [list(sublist) for sublist in set1 - set2]
    # 计算差集：在caption_id2中但不在caption_id1中的子列表
    diff2 = [list(sublist) for sublist in set2 - set1]
    # 计算交集：两个列表中都存在的子列表
    common = [list(sublist) for sublist in set1 & set2]

    print("caption_id1独有的子列表:", diff1)
    print("caption_id2独有的子列表:", diff2)
    print("两个列表共有的子列表:", common)
    print('\n')
    pass