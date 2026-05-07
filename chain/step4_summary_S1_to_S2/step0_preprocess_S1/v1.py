import json,os

def get_long_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path

input_dir=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7\gpt-5.3-chat-latest"
save_path=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step0_preprocess_S1/S1_info.json"

new_data=[]
input_dir = get_long_path(input_dir)
save_path = get_long_path(save_path)

for file in os.listdir(input_dir):
    if file.endswith(".json"):
        idx_file=file.split('.')[0]
        with open(os.path.join(input_dir,file), "r", encoding="utf-8") as fr:
            data = json.load(fr)
            del data['input_info_summary_S1']
            del data['step3_summary_l2brief_to_S1_step3_summary_output_refine_info']
            summary_S1=data['summary_S1']
            from_l2_brief_all_info=summary_S1['from_l2_brief_all_info']
            from_l2_id_map={}
            for S1_id, related_l2_info in from_l2_brief_all_info.items(): 
                l2_id=related_l2_info['l2_id']
                from_l2_id_map[S1_id]=l2_id
            summary_S1['from_l2_id_map']=from_l2_id_map
            summary_S1['S1_id']=idx_file
            new_data.append(summary_S1)
os.makedirs(os.path.dirname(save_path), exist_ok=True)
with open(save_path, "w", encoding="utf-8") as fw:
    json.dump(new_data, fw, ensure_ascii=False, indent=4)
