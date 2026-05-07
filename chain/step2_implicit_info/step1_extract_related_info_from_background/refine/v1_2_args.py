import json
import os
import argparse
from multiprocessing.dummy import Pool
from collections import defaultdict
from openai import OpenAI

def get_prompt_change_id(cur_id,id_list):
    prompt=f'''
    杈撳叆涓轰竴涓猧d锛屽拰涓€涓猧d鍒楄〃锛岃鎵惧嚭id鍒楄〃涓拰璇d鏈€鐩镐技鐨勪竴涓猧d銆傚彧闇€瑕佽緭鍑烘渶鐩镐技id锛屼笉闇€瑕佽緭鍑哄叾浠栧唴瀹广€備緥濡傦紝杈撳叆id涓篖4-0_L3-5锛宨d鍒楄〃涓篬L4-1_L3-5,L4-1_L3-6,L4-1_L3-7]锛屽垯杈撳嚭L4-1_L3-5銆?
    杈撳叆id涓猴細{cur_id}
    id鍒楄〃涓猴細{id_list}
    '''
    return prompt

def get_prompt_v2(caption_text):
    prompt=f'''
    淇杈撳叆鍐呭锛岀‘淇濊緭鍑虹鍚堜互涓嬫牸寮忥紝鍙json瑙ｆ瀽銆備笉瑕佹洿鏀瑰叾浣欎俊鎭紝涓嶈杈撳嚭鍏朵粬鍐呭銆?
    [
        {{
            "background_id": "瀵瑰簲鑳屾櫙鐨勫師濮婭D(淇濇寔鍘熸牱)", 
            "related_info": "鎻愮偧鍚庣殑鐩稿叧鑳屾櫙淇℃伅(50瀛椾互鍐?"
        }}
    ]
    杈撳叆涓猴細{caption_text}
    '''
    return prompt


def get_prompt(caption_text, background_list, background_id_list):
    """
    鐢熸垚鑳屾櫙鍏宠仈鍒嗘瀽鎻愮ず璇嶏紙娑﹁壊鐗堬級
    鏍稿績鐩爣锛氱簿鍑嗙瓫閫変笌褰撳墠浜嬩欢鏈夌洿鎺ラ€昏緫鍏崇郴鐨勮儗鏅俊鎭?
    """
    prompt = f'''
# Role & Objective
浣犳槸涓€浣?*閫昏緫涓ュ瘑鐨勫彊浜嬩睛鎺?*銆?
浣犵殑浠诲姟鏄瑙嗐€愯儗鏅嚎绱㈠簱 (Background List)銆戯紝浠庝腑绛涢€夊嚭鑳借В閲婃垨琛ュ厖銆愬綋鍓嶄簨浠?(Caption)銆戠殑鍏抽敭淇℃伅銆?

# Analysis Steps (鍒嗘瀽姝ラ)

1. **鍒ゅ畾鐩稿叧鎬?(Relevance Check)**
   璇烽€愭潯鍒嗘瀽 background_list 涓殑淇℃伅锛屽垽鏂叾鏄惁涓?caption 瀛樺湪浠ヤ笅閫昏緫鍏宠仈锛?
   - **鍥犳灉鍏崇郴**锛氳儗鏅槸瀵艰嚧浜嬩欢鍙戠敓鐨勭洿鎺ュ師鍥狅紙渚嬪锛氳儗鏅€淎鎯宠鍗囪亴鈥?-> 浜嬩欢鈥淎缁欒€佹澘閫佺ぜ鈥濓級銆?
   - **蹇冪悊鏄犲皠**锛氫簨浠朵腑鐨勫姩浣滅洿鎺ュ弽鏄犱簡鑳屾櫙涓殑鎬ф牸鎴栨儏缁紙渚嬪锛氳儗鏅€淎鎬ф牸鏆磋簛鈥?-> 浜嬩欢鈥淎鎽斾簡鏉瓙鈥濓級銆?
   - **鍏抽敭璁惧畾**锛氫簨浠舵秹鍙婄殑鐗╁搧鎴栫幆澧冨湪鑳屾櫙涓湁鐗规畩璇存槑锛堜緥濡傦細鑳屾櫙鈥滆繖鎶婃灙閲屾病鏈夊瓙寮光€?-> 浜嬩欢鈥淎鎵ｅ姩鎵虫満浣嗘病鍝嶁€濓級銆?
   *浠讳綍浣犺涓哄彲鑳芥湁鍏崇殑鑳屾櫙淇℃伅锛岄兘搴斿綋琚綋鎴愮浉鍏炽€?
   **杈撳嚭鐩稿叧id鏃讹紝鍔″繀浠旂粏妫€鏌ヨid鏄惁瀛樺湪浜嶣ackground Id List涓紝濡傛灉涓嶅瓨鍦紝浠旂粏妫€鏌ackground_list鐨刬d銆?*

2. **淇℃伅鎻愮偧 (Extraction & Refinement)**
   瀵逛簬鍒ゅ畾涓衡€滅浉鍏斥€濈殑鑳屾櫙锛?
   - 璇锋彁鍙栧嚭涓?caption **浜х敓鑱旂郴鐨勯偅涓€閮ㄥ垎鏍稿績淇℃伅**銆?
   - **鏀瑰啓瑕佹眰**锛氫繚鎸佸師鎰忓噯纭€х殑鍓嶆彁涓嬶紝鍘婚櫎鍐椾綑淇グ锛岀簿鐐艰瑷€銆?
   - **闀垮害闄愬埗**锛氭瘡鏉?`related_info` 涓ユ牸鎺у埗鍦?**50瀛椾互鍐?*銆?

# Current Inputs (寰呭鐞嗘暟鎹?
**Caption (褰撳墠浜嬩欢)**: "{caption_text}"
**Background List (鑳屾櫙绾跨储搴?**: {background_list}
*(鏍煎紡璇存槑: {{background_id: "鑳屾櫙鎻忚堪鍐呭"}})*
**Background Id List  (鑳屾櫙绾跨储搴撶殑鎵€鏈塱d):{background_id_list}**


# Output Format Requirements
1.  浠呰緭鍑轰竴涓爣鍑嗙殑 JSON List銆?
2.  List 涓寘鍚嫢骞插瓧鍏革紝鏍煎紡濡備笅锛?
    [
        {{
            "background_id": "瀵瑰簲鑳屾櫙鐨勫師濮婭D(淇濇寔鍘熸牱)", 
            "related_info": "鎻愮偧鍚庣殑鐩稿叧鑳屾櫙淇℃伅(50瀛椾互鍐?"
        }}
    ]
3.  **濡傛灉娌℃湁鎵惧埌浠讳綍鐩稿叧鐨勮儗鏅俊鎭紝璇疯緭鍑虹┖鍒楄〃 `[]`銆?*
4.  涓ョ杈撳嚭 Markdown 鏍囪锛堝 ```json锛夛紝浠呰緭鍑虹函鏂囨湰 JSON銆?

寮€濮嬬瓫閫変笌鍒嗘瀽锛?
'''
    return prompt


def chat_gpt_gemini(client, model_name, question, strip_mode_1=False, strip_mode_2=False):
    """璋冪敤API骞跺鐞嗚繑鍥炵粨鏋?""
    content = [{"type": "text", "text": question}]
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}]
    )
    r = response.choices[0].message.content
    
    # # 娓呯悊杈撳嚭鏍煎紡
    # if '</think>' in r: 
    #     r=r.split('</think>')[-1]
    r=r.replace('\n','')
    r=r.replace('`','')
    r=r.replace('json','')
    # if strip_mode_2:
    #     r1=r.split('}')
    #     r='}'.join(r1[:-1])+'}'
    #     r1=r.split('{')
    #     r='{'+'{'.join(r1[1:])
    # elif strip_mode_1:
    #     r1=r.split(']')
    #     r=']'.join(r1[:-1])+']'
    #     r1=r.split('[')
    #     r='['+'['.join(r1[1:])
    return r

def process(inp):
    """澶勭悊鍗曚釜浜嬩欢鎵规"""
    related_bg,data,save_path,client, model,useful_bg= inp
    # if os.path.exists(save_path):
    #     return

    
        
    question0 = get_prompt_v2(related_bg)
    print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    # question0 = get_prompt(caption_l2, l4_background_list)
    # print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)
    try:
        try:
            ans = json.loads(output)
        except:
            ans = eval(output)
        id_list=list(useful_bg.keys())
        for a in ans: 
            bg_id=a['background_id']
            try:
                bg_cap=useful_bg[bg_id]
                a['background_caption']=bg_cap
            except: 
                change_id_prompt=get_prompt_change_id(bg_id,id_list)
                change_id_output = chat_gpt_gemini(client, 'gpt-5', change_id_prompt, )
                try:
                    bg_cap=useful_bg[change_id_output]
                    a['background_caption']=bg_cap
                except: 
                    a['background_caption']=''
            
    except:
        ans = output


    data['l2_brief_related_background_info'] = ans
    
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)
        
def summary_sub_event(inp):
    """澶勭悊鍗曚釜浜嬩欢鎵规"""
    l2_brief_caption,useful_bg,useful_id,save_path,client, model, data= inp
    # if os.path.exists(save_path):
    #     return

    
        
    question0 = get_prompt(l2_brief_caption, useful_bg, useful_id)
    print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    # question0 = get_prompt(caption_l2, l4_background_list)
    # print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)
    try:
        try:
            ans = json.loads(output)
        except:
            ans = eval(output)
        id_list=list(useful_bg.keys())
        for a in ans: 
            bg_id=a['background_id']
            try:
                bg_cap=useful_bg[bg_id]
                a['background_caption']=bg_cap
            except: 
                change_id_prompt=get_prompt_change_id(bg_id,id_list)
                change_id_output = chat_gpt_gemini(client, 'gpt-5', change_id_prompt, )
                try:
                    bg_cap=useful_bg[change_id_output]
                    a['background_caption']=bg_cap
                except: 
                    a['background_caption']=''
            
    except:
        ans = output


    data['l2_brief_related_background_info'] = ans
    
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)

def get_long_path(path):
    """灏嗚矾寰勮浆鎹负Windows闀胯矾寰勬牸寮忥紙娣诲姞\\?\鍓嶇紑锛?""
    # 杞崲涓虹粷瀵硅矾寰?
    abs_path = os.path.abspath(path)
    # 娣诲姞闀胯矾寰勫墠缂€锛堜粎瀵筗indows鏈夋晥锛?
    if os.name == 'nt':  # 鍙湪Windows绯荤粺搴旂敤
        return f'\\\\?\\{abs_path}'
    return abs_path  # 闈濿indows绯荤粺鐩存帴杩斿洖缁濆璺緞

def main():
        # 瑙ｆ瀽鍛戒护琛屽弬鏁帮紝涓庢壒澶勭悊鏂囦欢鍙傛暟瀵瑰簲
    # 浠?.bat 鏂囦欢涓彁鍙栫殑鍊间綔涓洪粯璁ゅ€?
    # 閲嶈鎻愮ず锛氬皢API瀵嗛挜纭紪鐮佸埌浠ｇ爜涓瓨鍦ㄥ畨鍏ㄩ闄┿€?
    # 鏇村ソ鐨勫仛娉曟槸浣跨敤鐜鍙橀噺鎴栧畨鍏ㄧ殑閰嶇疆鏂囦欢銆?
    parser = argparse.ArgumentParser(description='浜嬩欢鍒嗘瀽瑙ｆ瀽鍣?)
    parser.add_argument('--api-key', 
                        default='', 
                        help='OpenAI API瀵嗛挜')
    parser.add_argument('--input_dir', 
                        default=rf'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2\l3\claude-3-7-sonnet-20250219', 
                    )

    parser.add_argument('--l2_brief_path', 
                        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_brief.json', 
                        help='杈撳叆鏂囦欢鐩綍')
    parser.add_argument('--l3_detail_path', 
                        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail.json', 
                        help='L3绾ц儗鏅俊鎭枃浠惰矾寰?)
    parser.add_argument('--l4_detail_path', 
                        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l4_detail.json', 
                        help='L4绾ц儗鏅俊鎭枃浠惰矾寰?)

    parser.add_argument('--output-dir', 
                        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-3-7-sonnet-20250219', 
                        help='杈撳嚭缁撴灉鐩綍')
    
    parser.add_argument('--tag', 
                        default='l3', 
                        help='浣跨敤鍝釜level浣滀负鑳屾櫙淇℃伅锛屽彲閫塴3鎴杔4')

    parser.add_argument('--base-url', 
                        default='https://api.pumpkinaigc.online/v1/', 
                        help='API鍩虹鍦板潃')

    parser.add_argument('--model', 
                        default='gpt-4.1', 
                        help='浣跨敤鐨勬ā鍨嬪悕绉?)

    parser.add_argument('--max-workers', 
                        type=int, default=10, 
                        help='鏈€澶ц繘绋嬫暟')
    
    args = parser.parse_args()

    # 鍒濆鍖栧鎴风
    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url
    )

    # 鍒涘缓杈撳嚭鐩綍
    args.output_dir=get_long_path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    # 鍔犺浇L3鑳屾櫙鏁版嵁
    with open(args.l3_detail_path, 'r', encoding='utf-8') as fr:
        data_l3 = json.load(fr)
    with open(args.l4_detail_path, 'r', encoding='utf-8') as fr:
        data_l4 = json.load(fr)

    # 鍑嗗鎵瑰鐞嗕换鍔?
    batch = []
    batch2 = []
    
    args.input_dir=get_long_path(args.input_dir)
    model_or=os.path.basename(args.input_dir)
    for i in os.listdir(args.input_dir):
        if i.endswith('.json'):
            save_path=os.path.join(args.output_dir,i)
            if os.path.exists(save_path): 
                with open(save_path, 'r', encoding='utf-8') as fr:
                    data = json.load(fr)
            else:
                with open(os.path.join(args.input_dir,i), 'r', encoding='utf-8') as fr:
                    data = json.load(fr)
            if not isinstance(data['l2_brief_related_background_info'],list):
                related_bg=data['l2_brief_related_background_info']
                background_tag=data['l2_brief_related_background_info_input_info']['background_tag']
                if background_tag=='l4': 
                    l4_detail_background=data['l2_brief_related_background_info_input_info']['l4_detail_background']
                    l4_background_id_list=data['l2_brief_related_background_info_input_info']['l4_background_id_list']
                    useful_bg=l4_detail_background
                    useful_id=l4_background_id_list
                elif background_tag=='l3': 
                    l3_detail_background=data['l2_brief_related_background_info_input_info']['l3_detail_background']
                    l3_background_id_list=data['l2_brief_related_background_info_input_info']['l3_background_id_list']
                    useful_bg=l3_detail_background
                    useful_id=l3_background_id_list
                if len(related_bg)>10: 
                    batch.append((related_bg,data,save_path,client, args.model,useful_bg))
                else: 
                    l2_brief_caption=data['l2_brief_caption']
                    batch2.append((l2_brief_caption,useful_bg,useful_id,save_path,client, model_or,data))
            else: 
                with open(save_path,'w',encoding='utf-8') as fw: 
                    json.dump(data,fw,indent=4,ensure_ascii=False)    

    # 澶氳繘绋嬪鐞?
    with Pool(args.max_workers) as p:
        p.map(summary_sub_event, batch2)
    
    with Pool(args.max_workers) as p:
        p.map(process, batch)
    
    # for b in batch2: 
    #     summary_sub_event(b)
    # for b in batch: 
    #     process(b)
    
    


if __name__ == '__main__':
    main()