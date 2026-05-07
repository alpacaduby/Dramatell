import json,os

def sort_key(tmp): 
    # 1. 定义你想要的新顺序列表
    #    把所有 key 列出来，想放哪放哪
    new_order = [
        'related_summary_S1_id_list',
        'len_related_summary_S1_id_list',
        'summary_S2_caption(tmp)',  # 目标项
        'from_summary_S1_caption',
        'from_summary_S1_keywords',
        'from_summary_S1_file' # 移到最后
    ]

    # 2. 构建新字典 (Python 3.7+ 直接用 dict)
    #    如果环境 < 3.7，请用 OrderedDict
    new_tmp = {}
    for key in new_order:
        if key in tmp:  # 防止 key 不存在报错
            new_tmp[key] = tmp[key]

    # 3. 替换原字典
    tmp = new_tmp

    return tmp

def get_long_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path

input_dirs=[
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_tmp\chunk_size_20000_overlap_2000",
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_tmp\chunk_size_30000_overlap_2000"
]
for input_dir in input_dirs:
    input_dir=get_long_path(input_dir)
    for m in os.listdir(input_dir):
        input_dir2=os.path.join(input_dir,m)
        for file in os.listdir(input_dir2):
            if file.endswith(".json"):
                try:
                    with open(os.path.join(input_dir2, file), "r",encoding="utf-8") as f:
                        data = json.load(f)
                    related_summary_S1_id_list=data['related_summary_S1_id_list']
                    summary_S1_relation=data['summary_S1_relation']
                    ns=[]
                    for cntr,(r,s) in enumerate(zip(related_summary_S1_id_list,summary_S1_relation)):
                        s['summary_S2_caption(tmp)']= r['summary_brief']
                        s=sort_key(s)
                        ns.append(s)
                    data['summary_S1_relation']=ns
                    with open(os.path.join(input_dir, file), "w") as f:
                        json.dump(data, f, ensure_ascii=False, indent=4)
                except:
                    print(file)
           
