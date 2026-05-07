import argparse
from collections import defaultdict
import json
import os

def main():
    # --- 1. 鐟欙絾鐎介崨鎴掓姢鐞涘苯寮弫?---
    # 鏉╂瑩鍎撮崚鍡曞敩閻礁鍘戠拋闀愮稑娴犲海绮撶粩顖濈箥鐞涘矁鍓奸張顒佹娴肩姴鍙嗘稉宥呮倱閻ㄥ嫭鏋冩禒鎯扮熅瀵板嫸绱濇晶鐐插娴滃棛浼掑ú缁樷偓褋鈧?    # 婵″倹鐏夋稉宥勭炊閸忋儻绱濋崚娆庣窗娴ｈ法鏁?default 閹稿洤鐣鹃惃鍕帛鐠併倛鐭惧鍕┾偓?    parser = argparse.ArgumentParser(description='Process hierarchical caption data and extract L4 details')
    
    # 鐎规矮绠熸潏鎾冲弳閺傚洣娆㈢捄顖氱窞閸欏倹鏆?    parser.add_argument('--input_path', 
                        default='',
                        help='Path to the input hierarchical caption JSON file')
    
    # 鐎规矮绠熺粭顑跨娑擃亣绶崙鐑樻瀮娴犲墎娈戠捄顖氱窞閸欏倹鏆?    parser.add_argument('--l4_detail_output', 
                        default='causal_chain/test_v4/input/l4_detail.json',
                        help='Output path for L4 detailed description JSON file')
    
    # 鐎规矮绠熺粭顑跨癌娑擃亣绶崙鐑樻瀮娴犲墎娈戠捄顖氱窞閸欏倹鏆?    parser.add_argument('--l4_idx_output', 
                        default='causal_chain/test_v4/input/l4_detail_idxlist.json',
                        help='Output path for L4 index list JSON file')
    
    args = parser.parse_args()

    # --- 2. 閸掓繂顫愰崠鏍ㄦ殶閹诡喚绮ㄩ弸?---
    # 鏉╂瑩鍎撮崚鍡曞敩閻礁鍣径鍥︾啊閻劋绨€涙ê鍋嶆径鍕倞閸氬孩鏆熼幑顔炬畱閸氬嫮顫掔€涙鍚€閸滃苯鍨悰銊ｂ偓?    l2_detailed_description_d = defaultdict(dict)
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

    # --- 3. 鐠囪褰囬獮璺侯槱閻炲棙鏆熼幑?---
    # 娴犲氦绶崗銉ф畱 JSON 閺傚洣娆㈡稉顓☆嚢閸欐牗鏆熼幑顕嗙礉楠炶埖褰侀崣鏍ㄥ闂団偓娣団剝浼呮繅顐㈠帠閸掗绠ｉ崜宥呭灥婵瀵查惃鍕殶閹诡喚绮ㄩ弸鍕厬閵?    with open(args.input_path, 'r',encoding='utf-8') as fr:
        data = json.load(fr)
        for cnt_d4, d4 in enumerate(data['L4_event']):
            L4_detailed_description = d4['L4_description']['L4_detailed_description']
            L4_brief_description = d4['L4_description']['L4_brief_description']
            L4_event_idx = d4['event_idx']
            l4_range_dict[f"{L4_event_idx}"] = d4['L4_time']
            l4_detailed_description_d[f"{L4_event_idx}"] = L4_detailed_description
            l4_idx_list.append(f"{L4_event_idx}")
            
            for cnt_d3, d3 in enumerate(d4['sub_events']):
                L3_detailed_description = d3['L3_description']['L3_detailed_description']
                L3_brief_description = d3['L3_description']['L3_brief_description']
                L3_event_idx = d3['event_idx']
                l3_idx_list.append(f"{L4_event_idx}_{L3_event_idx}")
                l3_brief_description_d[f"{L4_event_idx}_{L3_event_idx}"] = L3_brief_description
                l3_detailed_description_d[f"{L4_event_idx}_{L3_event_idx}"] = L3_detailed_description
                l3_range_dict[f"{L4_event_idx}_{L3_event_idx}"] = d3['L3_time']

    # --- 4. 閺嶇绺鹃崝鐔诲厴閿涙艾鍨卞杞扮箽鐎涙ɑ鏋冩禒鍓佹畱閺傚洣娆㈡径?---
    # 閸︺劌鍟撻崗銉︽瀮娴犳湹绠ｉ崜宥忕礉濡偓閺屻儱鑻熼崚娑樼紦鏉堟挸鍤弬鍥︽閹碘偓閸︺劎娈戦惄顔肩秿閿涘奔浜掗梼鑼窗瑜版洑绗夌€涙ê婀€佃壈鍤ч崘娆忓弳婢惰精瑙﹂妴?    # os.path.dirname() 閼惧嘲褰囬弬鍥︽鐠侯垰绶為惃鍕窗瑜版洟鍎撮崚鍡愨偓?    # os.makedirs(..., exist_ok=True) 娴兼艾鍨卞楦款嚉閻╊喖缍嶉敍灞筋洤閺嬫粎娲拌ぐ鏇炲嚒鐎涙ê婀崚娆庣瑝娴兼碍濮ら柨娆嶁偓?    print(f"Ensuring output directory exists: {os.path.dirname(args.l4_detail_output)}")
    os.makedirs(os.path.dirname(args.l4_detail_output), exist_ok=True)
    
    print(f"Ensuring output directory exists: {os.path.dirname(args.l4_idx_output)}")
    os.makedirs(os.path.dirname(args.l4_idx_output), exist_ok=True)

    # --- 5. 娣囨繂鐡ㄦ径鍕倞缂佹挻鐏夐崚鐗堟瀮娴?---
    # 鐏忓棗顦╅悶鍡椼偨閻ㄥ嫭鏆熼幑顔讳簰 JSON 閺嶇厧绱￠崘娆忓弳閸掔増瀵氱€规氨娈戞潏鎾冲毉閺傚洣娆㈡稉顓溾偓?    print(f"Saving L4 details to: {args.l4_detail_output}")
    with open(args.l4_detail_output, 'w', encoding='utf-8') as f:
        # ensure_ascii=False 绾喕绻氭稉顓熸瀮鐎涙顑侀懗鑺ヮ劀绾喖鍟撻崗銉礉閼板奔绗夐弰顖濐潶鏉烆兛绠熼幋?\uXXXX 閺嶇厧绱￠妴?        json.dump(l4_detailed_description_d, f, ensure_ascii=False, indent=4)
    
    print(f"Saving L4 index list to: {args.l4_idx_output}")
    with open(args.l4_idx_output, 'w', encoding='utf-8') as f:
        json.dump(l4_idx_list, f, ensure_ascii=False, indent=4)
        
    print("Processing complete.")

if __name__ == '__main__':
    main()