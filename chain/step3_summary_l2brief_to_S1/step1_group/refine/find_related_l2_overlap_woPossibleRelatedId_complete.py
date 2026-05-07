import json
import os
import copy
import argparse
from multiprocessing.dummy import Pool
from collections import defaultdict
from openai import OpenAI
import base64
import csv
import datetime
import random


# 鍒濆鍖朞penAI瀹㈡埛绔紙浠庡懡浠よ鍙傛暟鑾峰彇瀵嗛挜鍜孶RL锛?
def init_openai_client(api_key, base_url):
    return OpenAI(
        api_key=api_key,
        base_url=base_url
    )

def get_prompt_v2(caption_text):
    prompt=f'''
    淇杈撳叆鍐呭锛岀‘淇濊緭鍑虹鍚堜互涓嬬ず渚嬫牸寮忥紝鍙json瑙ｆ瀽銆備笉瑕佹洿鏀瑰叾浣欎俊鎭紝涓嶈杈撳嚭鍏朵粬鍐呭銆?
    [{{"caption_id": [...], "summary_brief": "..."}}]
    杈撳叆涓猴細{caption_text}
    '''
    return prompt

# 鐢熸垚LLM浠诲姟Prompt锛堟牳蹇冮€昏緫涓嶅彉锛?
def get_prompt(info_dict):
    
    # 娉ㄦ剰锛氫负浜嗕繚鎸乸rompt鍐呴儴鐨勪竴鑷存€э紝鏈熬鐨勫彉閲忓悕宸蹭粠 save_l2_info_list 淇敼涓?info_dict
    # 鍦ㄥ疄闄呰皟鐢ㄦ椂锛屾偍浼犲叆鐨勫彉閲忥紙鏃犺鏄彨caption_list杩樻槸save_l2_info_list锛夐兘浼氳姝ｇ‘濉厖銆?
    prompt_instructions = f"""
鎴戝皢鎻愪緵缁欎綘涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀锛坕nfo_dict锛夈€?

# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鏄竴涓瓧鍏革紝鏍煎紡涓?{{idx: id_info}}锛屽叾涓?`idx` 鏄墖娈电殑鏁存暟搴忓彿锛宍id_info` 鏄弿杩拌鐗囨鍐呭鐨勫瓧鍏搞€傛墍鏈夌墖娈垫寜鐓ц棰戞椂闂村厛鍚庨『搴忔帓鍒椼€?
- `id_info` 鍖呭惈鐨勯敭鍙兘濡備笅锛?
  - `caption`: 瑙嗛鐗囨鐨勬枃鏈弿杩般€?
  - `implicit_info`: 瑙嗛鐗囨**鍙兘**闅愬惈鐨勪俊鎭€?
  - `key_objects`: 瑙嗛鐗囨涓殑鍏抽敭鐗╀欢锛堝彲鑳戒笉鍏級銆?
  - `event_correlations`: 璇ヨ棰戠墖娈典笌鍏朵粬瑙嗛鐗囨鐨?*鍙兘**瀛樺湪鐨勮仈绯伙紙涓嶄竴瀹氬噯纭級銆?

# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛岀悊瑙ｆ墍鏈夎棰戠墖娈典箣闂寸殑鍐呭湪鑱旂郴銆?
2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨勯€昏緫浜嬩欢銆?
3.  鍑嗙‘鍒楀嚭鏋勬垚姣忎釜浜嬩欢鐨勬墍鏈夌墖娈靛簭鍙凤紙`idx`锛夈€?
4.  涓烘瘡涓簨浠舵挵鍐欎竴涓畝鐭€荤粨 (`summary_brief`)銆?
5.  灏藉彲鑳藉鐨勫垪鍑哄鏍风殑鐗囨搴忓彿闆嗗悎銆備緥濡傦紝涓€涓簨浠秈dx鍙互浠庡睘浜庡涓泦鍚堛€?
6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{0:A蹇冩儏涓嶅ソ, 1:A鍦ㄨ彍甯傚満涔拌彍, 2:A鍜岃彍甯傚満鎽婁富鍚垫灦, 3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[0,1,2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?

# 鍒嗙粍涓庢弿杩拌鍒?
鍦ㄦ墽琛屼换鍔℃椂锛岃涓ユ牸閬靛惊浠ヤ笅瑙勫垯锛?

1.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, `key_objects`, `event_correlations` 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€備緥濡傦紝`event_correlations` 涓彁鍒扮殑鍥犳灉鍏崇郴鏄瀯寤轰簨浠堕摼鏉＄殑鏍稿績渚濇嵁銆?

2.  **璇嗗埆澶氱淮搴︾殑浜嬩欢鍏宠仈**锛氫负浜嗗噯纭湴鍒嗙粍锛屼綘蹇呴』璇嗗埆骞剁悊瑙ｇ墖娈典箣闂寸殑澶氱閫昏緫鍏宠仈銆備竴涓畬鏁寸殑浜嬩欢鍙兘鏄敱浠ヤ笅涓€绉嶆垨澶氱鍏崇郴鏋勬垚鐨勶細
    *   **鍥犳灉鍏崇郴 (Cause-and-Effect)**锛氫竴涓墖娈垫槸鍙︿竴涓墖娈电殑鍘熷洜鎴栫粨鏋溿€備緥濡傦細`[0: 鍑嗗椋熸潗] -> [3: 鐑归オ鑿滆偞] -> [5: 浜敤缇庨]` 鏋勬垚涓€涓€滃仛楗€濅簨浠躲€?
    *   **鐩殑/浠诲姟鍏崇郴 (Goal-Oriented)**锛氬涓笉涓€瀹氳繛缁殑鐗囨鍏卞悓鏈嶅姟浜庝竴涓槑纭殑鐩爣鎴栦换鍔°€備緥濡傦細`[1: 鎵撳寘琛屾潕]`, `[4: 鍓嶅線鏈哄満]`, `[8: 鐧绘満]` 鍏卞悓鏋勬垚鈥滃嚭宸梾琛屸€濅簨浠躲€?
    *   **鏃剁┖杩炵画鎬?(Spatio-temporal Continuity)**锛氬涓墖娈靛湪鏃堕棿鎴栫┖闂翠笂绱у瘑鐩歌繛锛屾弿杩颁簡鍚屼竴鍦烘櫙涓嬬殑杩炵画鍔ㄤ綔銆?
    *   **浜虹墿鏁呬簨绾?(Character Arc)**锛氬洿缁曞悓涓€涓牳蹇冧汉鐗╂垨缇や綋鐨勮涓恒€佺粡鍘嗘垨鐘舵€佸彉鍖栧睍寮€锛屽嵆浣垮満鏅拰鏃堕棿璺宠穬銆?
    *   **鐗╀綋杩借釜 (Object-based Coherence)**锛氬洿缁曞悓涓€涓叧閿墿浣撶殑娴佽浆銆佸埗浣滄垨鍙樺寲杩囩▼灞曞紑銆備緥濡傦細`[2: 鍐欎俊]`, `[7: 鎶曢€掍俊浠禲`, `[11: 鏀跺埌淇′欢]` 鏋勬垚鈥滀竴灏佷俊鐨勬梾绋嬧€濅簨浠躲€?
    *   **骞跺垪/瀵规瘮鍏崇郴 (Parallel/Contrast)**锛氫袱涓垨澶氫釜鐗囨鍦ㄥ唴瀹逛笂褰㈡垚骞跺垪灞曠ず鎴栭矞鏄庡姣旓紝鍏卞悓琛ㄨ揪涓€涓富棰樸€?

3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?
    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?* 渚嬪锛岀墖娈?`[5: A鍜孊鍦ㄩ鍘呭悆楗璢` 鍙兘鏃㈠睘浜庘€淎鐨勭敓鏃ュ簡绁濃€濅簨浠讹紝涔熷睘浜庘€淏鐨勯」鐩唇璋堚€濅簨浠躲€?

# 杈撳嚭鏍煎紡瑕佹眰
1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?
2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅涓や釜閿細
    -   `"caption_id"`: (list of integers) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑搴忓彿鍒楄〃銆?
    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨锛?*闀垮害鍦?0涓瓧-50涓瓧涔嬮棿**銆?
3.  **鏍煎紡绀轰緥**锛?
    -   杈撳叆: `{{'0': {{'caption': 'A鍜孊鍦ㄨ溅涓?}}, '1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯'}}, '2': {{'caption': 'C鍦ㄥ叕鍥敱姝?}}, '3': {{'caption': 'A鍜孊鍦ㄥ叕鍥噹椁?}}}}`
    -   杈撳嚭: `[{{"caption_id": [0, 1, 3], "summary_brief": "A鍜孊寮€杞﹀幓鍏洯閲庨"}}, {{"caption_id": [2], "summary_brief": "C鍦ㄥ叕鍥敱姝?}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?
5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?
6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆?

鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?
{info_dict}
"""
    return prompt_instructions


# 璋冪敤LLM API锛堜娇鐢ㄥ叏灞€鍒濆鍖栫殑client锛?
def chat_gpt_gemini(model_name, question, strip_mode_1=False, strip_mode_2=False, client=None):
    content = [{"type": "text", "text": question}]
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}]
    )
    r = response.choices[0].message.content
    r=r.replace('\n','')
    r=r.replace('`','')
    r=r.replace('json','')
    if strip_mode_2:
        r1=r.split('}')
        r='}'.join(r1[:-1])+'}'
        r1=r.split('{')
        r='{'+'{'.join(r1[1:])
    elif strip_mode_1:
        r1=r.split(']')
        r=']'.join(r1[:-1])+']'
        r1=r.split('[')
        r='['+'['.join(r1[1:])
    return r


# 妫€鏌aption闀垮害锛堣緟鍔╁嚱鏁帮紝閫昏緫涓嶅彉锛?
def check_caption_len(save_l2_info_list, key_int_id_value_l2_id_dict):
    for cnt, cap in save_l2_info_list.items():
        idx = key_int_id_value_l2_id_dict[cnt]
        print(f'idx:len(caption)   {cnt},{idx}:{len(cap)}')
    print('len_total:', len(str(save_l2_info_list)))


# 鎷嗗垎瀛楀吀锛堟寜澶у皬鍜屽尮閰嶅叧绯绘媶鍒嗭紝chunk_size浠庡懡浠よ鍙傛暟鑾峰彇锛?
def split_dict(a, key_int_id_value_l2_id_dict, chunk_size=10000):
    result = []
    current_chunk = []
    last_key = None
    current_length = 0
    for key, value in a.items():
        item_length = len(str(value))
        # 妫€鏌ユ坊鍔犲綋鍓嶉」鍚庢槸鍚﹁秴杩嘽hunk_size锛屼笖褰撳墠鍧楅潪绌?
        if current_length + item_length > chunk_size and current_chunk:
            if last_key is None or key_int_id_value_l2_id_dict[last_key] != key_int_id_value_l2_id_dict[key]:
                result.append(dict(current_chunk))
                current_chunk = []
                current_length = 0
        # 娣诲姞褰撳墠椤瑰埌褰撳墠鍧?
        current_chunk.append((key, value))
        current_length += item_length
        last_key = key
    # 娣诲姞鏈€鍚庝竴涓潡
    if current_chunk:
        result.append(dict(current_chunk))
    return result

def split_dict_v2(a, key_int_id_value_l2_id_dict, chunk_size=10000, overlap=0):
    result = []
    current_chunk = []
    last_key = None
    current_length = 0
    
    def get_overlap_elements(chunk, max_overlap):
        """浠庡潡鐨勬湯灏捐幏鍙栨€婚暱搴︿笉瓒呰繃max_overlap鐨勫厓绱?""
        reversed_chunk = list(reversed(chunk))  # 浠庢湯灏惧紑濮嬪鐞?
        total = 0
        overlap_elements = []
        for item in reversed_chunk:
            key, value = item
            item_len = len(str(value))
            if total + item_len > max_overlap:
                break
            overlap_elements.append(item)
            total += item_len
        # 鎭㈠鍘熷椤哄簭
        return list(reversed(overlap_elements)), total
    
    for key, value in a.items():
        item_length = len(str(value))
        # 妫€鏌ユ槸鍚﹂渶瑕佸垎鍓插綋鍓嶅潡
        if current_length + item_length > chunk_size and current_chunk:
            if last_key is None or key_int_id_value_l2_id_dict[last_key] != key_int_id_value_l2_id_dict[key]:
                # 灏嗗綋鍓嶅潡娣诲姞鍒扮粨鏋?
                result.append(dict(current_chunk))
                # 鑾峰彇閲嶅彔閮ㄥ垎鍏冪礌
                overlap_elements, overlap_len = get_overlap_elements(current_chunk, overlap)
                # 鏇存柊褰撳墠鍧椾负閲嶅彔閮ㄥ垎
                current_chunk = overlap_elements
                current_length = overlap_len
        
        # 娣诲姞褰撳墠鍏冪礌鍒板潡涓?
        current_chunk.append((key, value))
        current_length += item_length
        last_key = key
    
    # 娣诲姞鏈€鍚庡墿浣欑殑鍧?
    if current_chunk:
        result.append(dict(current_chunk))
    
    return result

# 鏍稿績澶勭悊鍑芥暟锛堢Щ闄lobal渚濊禆锛岄€氳繃鍙傛暟浼犻€扠EY_LIST锛?
def summary_level1(inp, client):
    # 瑙ｅ寘杈撳叆鍙傛暟锛屾柊澧濳EY_LIST锛堜粠鍛戒护琛屽弬鏁颁紶閫掞級
    cntb, cur_l2_brief_info, cur_key_int_id_value_l2_id_dict, model, save_path,data= inp
    
    # 鐢熸垚Prompt骞惰皟鐢↙LM
    cur_l2_brief_info_input=copy.deepcopy(cur_l2_brief_info)
    
    for ck,cv in cur_l2_brief_info_input.items():
        del cv['l2_id']
        del cv['possible_related_l2_id']
        # cv['possible_related_id']=cv['possible_related_l2_id_int']
        del cv['possible_related_l2_id_int']
    # cur_args=[]
    # for k,v in cv.items(): 
    #     cur_args.append(k)
    question0 = get_prompt(cur_l2_brief_info_input)
    print(f'Processing batch {cntb}, prompt length: {len(question0)}')
    output = chat_gpt_gemini(model, question0, strip_mode_1=True, client=client)

    try:
        ans = json.loads(output)
        for a in ans:
            related_caption_list = {}
            related_info_list = {}
            related_caption_id_or = {}
            related_keyword_list = defaultdict(list)

            for r in a['caption_id']:
                # 澶勭悊搴忓彿涓篿nt鎴杝tr鐨勬儏鍐?
                if int(r) in cur_l2_brief_info: 
                    r0=int(r)
                elif str(r) in cur_l2_brief_info: 
                    r0=str(r)
                
                related_info_list[int(r)] = cur_l2_brief_info[r0]
                related_caption_list[int(r)] = cur_l2_brief_info[r0]['caption']
                related_caption_id_or[int(r)] = cur_key_int_id_value_l2_id_dict[r0]
                for key in ['implicit_info','event_correlations',]:
                    related_keyword_list[key].append(cur_l2_brief_info[r0][key])
                for key in ['key_objects','possible_related_l2_id']:
                    related_keyword_list[key].extend(cur_l2_brief_info[r0][key])
                
                # related_keyword_list[k].append(v0)
                #         else:
                #             if v not in related_keyword_list[k]:
                #                 related_keyword_list[k].append(v)

            # 琛ュ厖浜嬩欢鐩稿叧淇℃伅
            a['from_l2_brief_caption'] = related_caption_list
            a['from_l2_brief_key_info'] = related_keyword_list
            a['from_l2_brief_caption_id_map'] = related_caption_id_or
            a['from_l2_brief_all_info'] = related_info_list
            a['from_l2_brief_caption_id'] = a['caption_id']
            a['summary_level1_caption_brief(tmp)'] = a['summary_brief']
            del a['caption_id']
            del a['summary_brief']
    except Exception as e:
        print(f'Error processing batch {cntb}: {str(e)}')
        ans = output  # 鍑洪敊鏃朵繚鐣欏師濮嬭緭鍑?
    print(ans)
    
    # 淇濆瓨缁撴灉
    save_str=""
    try:
        out_l=json.loads(output)
    except: 
        out_l=output
    out2=data
    out2['related_l2_id_list']=out_l
    out2['summary_level1']=ans
    with open(save_path, 'w', encoding='utf-8') as fw:
        json.dump(out2, fw, ensure_ascii=False, indent=4)
        
def process(inp, client):
    # 瑙ｅ寘杈撳叆鍙傛暟锛屾柊澧濳EY_LIST锛堜粠鍛戒护琛屽弬鏁颁紶閫掞級
    cntb, nums,cur_l2_brief_info,cur_l2_brief_info_input, cur_key_int_id_value_l2_id_dict, model, save_path ,data= inp
    
    
    question0 = get_prompt_v2(nums)
    print(f'Processing batch {cntb}, prompt length: {len(question0)}')
    output = chat_gpt_gemini(model, question0, strip_mode_1=True, client=client)

    try:
        ans = json.loads(output)
        for a in ans:
            related_caption_list = {}
            related_info_list = {}
            related_caption_id_or = {}
            related_keyword_list = defaultdict(list)

            for r in a['caption_id']:
                # 澶勭悊搴忓彿涓篿nt鎴杝tr鐨勬儏鍐?
                if int(r) in cur_l2_brief_info: 
                    r0=int(r)
                elif str(r) in cur_l2_brief_info: 
                    r0=str(r)
                
                related_info_list[int(r)] = cur_l2_brief_info[r0]
                related_caption_list[int(r)] = cur_l2_brief_info[r0]['caption']
                related_caption_id_or[int(r)] = cur_key_int_id_value_l2_id_dict[r0]
                for key in ['implicit_info','event_correlations',]:
                    related_keyword_list[key].append(cur_l2_brief_info[r0][key])
                for key in ['key_objects','possible_related_l2_id']:
                    related_keyword_list[key].extend(cur_l2_brief_info[r0][key])
                
                # related_keyword_list[k].append(v0)
                #         else:
                #             if v not in related_keyword_list[k]:
                #                 related_keyword_list[k].append(v)

            # 琛ュ厖浜嬩欢鐩稿叧淇℃伅
            a['from_l2_brief_caption'] = related_caption_list
            a['from_l2_brief_key_info'] = related_keyword_list
            a['from_l2_brief_caption_id_map'] = related_caption_id_or
            a['from_l2_brief_all_info'] = related_info_list
            a['from_l2_brief_caption_id'] = a['caption_id']
            a['summary_level1_caption_brief(tmp)'] = a['summary_brief']
            del a['caption_id']
            del a['summary_brief']
    except Exception as e:
        print(f'Error processing batch {cntb}: {str(e)}')
        ans = output  # 鍑洪敊鏃朵繚鐣欏師濮嬭緭鍑?
    print(ans)
    
    # 淇濆瓨缁撴灉
    try:
        out_l=json.loads(output)
    except: 
        out_l=output
    out2=data
    out2['related_l2_id_list']=out_l
    out2['summary_level1']=ans
    
    with open(save_path, 'w', encoding='utf-8') as fw:
        json.dump(out2, fw, ensure_ascii=False, indent=4)

def get_long_path(path):
    """灏嗚矾寰勮浆鎹负Windows闀胯矾寰勬牸寮忥紙娣诲姞\\?\鍓嶇紑锛?""
    # 杞崲涓虹粷瀵硅矾寰?
    abs_path = os.path.abspath(path)
    # 娣诲姞闀胯矾寰勫墠缂€锛堜粎瀵筗indows鏈夋晥锛?
    if os.name == 'nt':  # 鍙湪Windows绯荤粺搴旂敤
        return f'\\\\?\\{abs_path}'
    return abs_path  # 闈濿indows绯荤粺鐩存帴杩斿洖缁濆璺緞


def merge_similar_lists(input_list, threshold=0.5):
    """
    鍚堝苟鍒楄〃涓厓绱犵浉浼肩殑瀛愬垪琛紝鑷姩涓烘瘡涓師濮嬪瓙鍒楄〃鍒嗛厤绱㈠紩浣滀负鏉ユ簮鏍囪瘑
    
    鍙傛暟:
        input_list: 杈撳叆鍒楄〃锛屾牸寮忎负[[0,1,2,3],[2,3,4,5],...]
        threshold: 鐩镐技搴﹂槇鍊硷紝鐩镐技搴?= 浜ら泦闀垮害 / 骞堕泦闀垮害锛岄粯璁?.5
    
    杩斿洖:
        merged_list: 鍚堝苟鍚庣殑鍒楄〃锛屾瘡涓厓绱犳牸寮忎负[鍚堝苟鍚庣殑鏈夊簭鍒楄〃, {鏉ユ簮绱㈠紩: 鍘熷瀛愬垪琛? ...}]
    """
    merged_list = []
    # 閬嶅巻杈撳叆鍒楄〃锛屼娇鐢ㄧ储寮曚綔涓烘潵婧愭爣璇?
    for source_idx, target_list in enumerate(input_list):
        target_set = set(target_list)
        found_similar_group = False
        
        # 妫€鏌ユ槸鍚︿笌宸插悎骞剁殑缁勭浉浼?
        for group in merged_list:
            merged_sub_list, source_dict = group
            merged_set = set(merged_sub_list)
            
            # 璁＄畻鐩镐技搴?
            intersection_len = len(merged_set & target_set)
            union_len = len(merged_set | target_set)
            if union_len == 0:  # 閬垮厤闄や互闆?
                continue
            
            similarity = intersection_len / union_len
            if similarity > threshold:
                # 鍚堝苟涓や釜闆嗗悎骞舵帓搴?
                new_merged_sub_list = sorted(merged_set | target_set)
                # 璁板綍鏉ユ簮淇℃伅锛堢储寮? 鍘熷瀛愬垪琛級
                source_dict[source_idx] = target_list
                # 鏇存柊鍚堝苟鍚庣殑瀛愬垪琛?
                group[0] = new_merged_sub_list
                found_similar_group = True
                break
        
        # 濡傛灉娌℃湁鎵惧埌鐩镐技缁勶紝鍒涘缓鏂扮粍
        if not found_similar_group:
            new_group = [sorted(target_set), {source_idx: target_list}]
            merged_list.append(new_group)
    return merged_list

def merge_smaller_group(groups): 
    """
    鍘婚櫎groups涓殑瀛愰泦缁勶紝鍙繚鐣欎笉琚换浣曞叾浠栫粍鍖呭惈鐨勭粍
    
    鍙傛暟:
        groups: merge_similar_lists鐨勮緭鍑虹粨鏋滐紝鏍煎紡涓篬鍚堝苟鍚庣殑鍒楄〃, 鏉ユ簮瀛楀吀]鐨勫垪琛?
    
    杩斿洖:
        merged_groups: 鍘婚櫎瀛愰泦鍚庣殑缁撴灉鍒楄〃
    """
    merged_groups = []
    for i, current in enumerate(groups):
        current_ids = set(current[0])  # 褰撳墠缁勭殑鍏冪礌闆嗗悎
        is_subset_of_other = False
        
        # 妫€鏌ュ綋鍓嶇粍鏄惁鏄叾浠栫粍鐨勫瓙闆?
        for j, other in enumerate(groups):
            if i != j:  # 鎺掗櫎鑷韩
                other_ids = set(other[0])  # 鍏朵粬缁勭殑鍏冪礌闆嗗悎
                if current_ids.issubset(other_ids):  # 鍒ゆ柇鏄惁涓哄瓙闆?
                    is_subset_of_other = True
                    break
        
        # 涓嶆槸浠讳綍缁勭殑瀛愰泦锛屼繚鐣欒缁?
        if not is_subset_of_other:
            merged_groups.append(current[0])
    return merged_groups

def main():
    # 1. 瀹氫箟鍛戒护琛屽弬鏁帮紙瑕嗙洊鎵€鏈夌‖缂栫爜閰嶇疆锛?
    parser = argparse.ArgumentParser(description='瑙嗛Caption浜嬩欢鍒嗙粍涓庢憳瑕佺敓鎴愬伐鍏?)
    
    # 鏍稿績璺緞鍙傛暟锛堥粯璁ゅ€间负鍘熶唬鐮佺‖缂栫爜璺緞锛?
    parser.add_argument('--input_dir', type=str,
                        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7",
                        help='Step2瀛愪簨浠舵暟鎹緭鍏ョ洰褰?)
    
   
    parser.add_argument('--l2_idx_list_path', type=str,
                        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_detail_idxlist.json",
                        help='L2缁嗚妭绱㈠紩鍒楄〃JSON璺緞')
    parser.add_argument('--l3_idx_list_path', type=str,
                        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail_idxlist.json",
                        help='L3缁嗚妭绱㈠紩鍒楄〃JSON璺緞')
   
    
    parser.add_argument('--save_level1_dir_base', type=str,
                        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group/find_related_l2_overlap_woPossibleRelatedId_complete_refine",
                        help='缁撴灉淇濆瓨鍩虹鐩綍锛堟ā鍨嬪瓙鐩綍浼氳嚜鍔ㄥ垱寤猴級')
    parser.add_argument('--similar_threshold', type=float,
                        default=0.7,
                        help='鍚堝苟鐩镐技鍒嗙粍鐨勯槇鍊硷紙榛樿锛?.5锛?)
    
    # LLM閰嶇疆鍙傛暟
    parser.add_argument('--api_key', type=str,
                        default="",
                        help='OpenAI椋庢牸API瀵嗛挜')
    parser.add_argument('--base_url', type=str,
                        default="https://api.pumpkinaigc.online/v1/",
                        help='LLM API鍩虹URL')
    parser.add_argument('--model_list', nargs='+',
                        default=[ 'claude-3-7-sonnet-thinking','claude-sonnet-4-20250514-thinking'], 
                        help='寰呬娇鐢ㄧ殑LLM妯″瀷鍒楄〃锛堟敮鎸佸涓級')
    parser.add_argument('--model', type=str,
                        default='gpt-4.1', 
                        help='寰呬娇鐢ㄧ殑LLM妯″瀷鍒楄〃锛堟敮鎸佸涓級')
    
    # 鏁版嵁澶勭悊鍙傛暟
    # parser.add_argument('--key_list', nargs='+',
    #                     default=["implicit_info", "key_objects", "event_correlations", ],
    #                     help='闇€瑕佹彁鍙栫殑鍏抽敭璇嶅瓧娈靛垪琛?)
    # parser.add_argument('--del_list', nargs='+',
    #                     default=[],
    #                     help='澶勭悊Caption鏃堕渶瑕佸垹闄ょ殑瀛楁鍒楄〃')
    parser.add_argument('--chunk_size', type=int, default=5000,
                        help='鎷嗗垎Caption瀛楀吀鐨勬渶澶у瓧绗﹂暱搴︼紙鎺у埗LLM杈撳叆闀垮害锛?)
    parser.add_argument(
        '--overlap_size', 
        type=int, 
        default=500,
        help='Overlap size for each chunk for LLM input (default: 1000)'
    )
    
    '''
        "l2_brief_implicit_info": {
        "implicit_info": "鍛ㄥ織鍒氭繁鐭ュ浜哄嵆灏嗗洜鏃朵唬鏀跨瓥鑰屽悇濂斾笢瑗匡紝鐓х墖瀵勬墭浜嗕粬瀵瑰洟鍦嗙殑鐪锋亱涓庣鍒殑娌夐噸銆?,
        "key_objects": [
            "瀹跺涵鍚堝奖"
        ],
        "event_correlations": "鍘熷洜锛氳儗鏅腑鎻愬強鍛ㄥ織鍒氬嵆灏嗚繙璧村ぇ涓夌嚎涓斿瓙濂充篃灏嗕笅涔★紝瀹跺涵闈复闀挎湡绂绘暎锛岃繖鏄鑷翠粬姝ゅ埢鍑濊鐓х墖绁炴儏澶嶆潅鐨勫師鍥犮€?
    },
    '''
    
    # 杩愯鍙傛暟
    parser.add_argument('--processes', type=int, default=10,
                        help='骞惰澶勭悊杩涚▼鏁帮紙绾跨▼姹狅級')

    # 2. 瑙ｆ瀽鍙傛暟
    args = parser.parse_args()

    # 3. 鍒濆鍖栧叏灞€璧勬簮
    global client
    args.save_level1_dir_base=get_long_path(args.save_level1_dir_base)
    args.input_dir=get_long_path(args.input_dir)
    client = init_openai_client(args.api_key, args.base_url)  # 鍒濆鍖朙LM瀹㈡埛绔?
    

    # 4. 璇诲彇L3绱㈠紩鍒楄〃锛岀敓鎴怌aption鏄犲皠
    with open(args.l2_idx_list_path, 'r') as fr:
        l2_idx_list = json.load(fr)
    with open(args.l3_idx_list_path, 'r') as fr:
        l3_idx_list = json.load(fr)
        
    # 
    key_l3_id_value_l2_id_list=defaultdict(list)
    for l2_id in l2_idx_list: 
        l3_id='_'.join(l2_id.split('__')[:-1])
        key_l3_id_value_l2_id_list[l3_id].append(l2_id)
        
    

    batch=[]
    batch2=[]
    for model in args.model_list:
        input_dir=os.path.join(args.input_dir,model)
        for i in os.listdir(input_dir):
            file_path = os.path.join(input_dir, i)
            save_path = os.path.join(args.save_level1_dir_base,model, i)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if os.path.exists(save_path):
                with open(save_path, 'r', encoding='utf-8') as fr:
                    data = json.load(fr)
            else: 
                with open(file_path, 'r', encoding='utf-8') as fr:
                    data = json.load(fr)
            
            
            
            
            '''
            cntb, cur_l2_brief_info, cur_key_int_id_value_l2_id_dict, model, save_path ,process_l2_info_list,key_int_id_value_l2_id_dict= inp
            out2 = {
            "related_l2_id_list":out_l,
            'summary_level1': ans,
            'input_info_summary_level1': {
                'promt': get_prompt(save_str),
                # "l2_brief_info_all": process_l2_info_list, 
                # "key_int_id_value_l2_id_dict_all": key_int_id_value_l2_id_dict,
                "l2_brief_info_part": cur_l2_brief_info,
                "l2_brief_info_part_info": cur_l2_brief_info_input,
                "key_int_id_value_l2_id_dict_part": cur_key_int_id_value_l2_id_dict,
                'illustration':'l2_brief_info_part: 杈撳叆prompt鐨勫眬閮╨2_brief_info淇℃伅鏉ユ簮(瀹屾暣锛夛紝鍖呭惈caption,implicit_info绛夛紱key_int_id_value_l2_id_dict_part锛氬眬閮╨2_brief_info鐨勭湡瀹瀕2_id锛沴2_brief_info_part_info锛氳緭鍏rompt鐨勫眬閮╨2_brief_info淇℃伅'
            }
            # process_l2_info_list,key_int_id_value_l2_id_dict
        }
            '''
            
            related_l2_id_list=data['related_l2_id_list']
            if not isinstance(related_l2_id_list, list):
                input_info_summary_level1=data['input_info_summary_level1']
                l2_brief_info_part = input_info_summary_level1['l2_brief_info_part']
                l2_brief_info_part_info=input_info_summary_level1["l2_brief_info_part_info"]
                key_int_id_value_l2_id_dict_part=input_info_summary_level1["key_int_id_value_l2_id_dict_part"]
                if len(related_l2_id_list)>5: 
                    
                    '''
                    cntb, nums,cur_l2_brief_info,cur_l2_brief_info_input, cur_key_int_id_value_l2_id_dict, model, save_path ,data= inp
                    '''
                    task=(i,related_l2_id_list,l2_brief_info_part,l2_brief_info_part_info,key_int_id_value_l2_id_dict_part,args.model,save_path,data)
                    batch.append(task)
                else:
                    task=(i,l2_brief_info_part,l2_brief_info_part_info,key_int_id_value_l2_id_dict_part,model,save_path,data)
                    batch2.append(task)
            else: 
                if not os.path.exists(save_path): 
                    with open(save_path, 'w', encoding='utf-8') as fw:
                        json.dump(data, fw, ensure_ascii=False, indent=4)
                
                

            
    from functools import partial
    # 鐢╬artial浼犻€抍lient锛岄伩鍏嶅绾跨▼璧勬簮闂
    print('rewrite_num:',len(batch2))
    partial_summary = partial(summary_level1, client=client)
    with Pool(args.processes) as p:
        p.map(partial_summary, batch2)
    partial_summary = partial(process, client=client)
    print('change_format_num:',len(batch))
    with Pool(args.processes) as p:
        p.map(partial_summary, batch)


if __name__ == '__main__':
    main() 