import argparse
import copy
import json
import os
from multiprocessing.dummy import Pool
from typing import Any, Dict, Tuple

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

# def get_long_path(path: str) -> str:
#     abs_path = os.path.abspath(path)
#     if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
#         return f"\\\\?\\{abs_path}"
#     return abs_path


def ensure_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def map_input_for_prompt(item: Dict[str, Any], l2_detail: Dict[str, Any]) -> Dict[str, Dict[str, Any]]: 
    all_info = item.get("from_l2_brief_all_info", {}) or {} 
    caption_map = item.get("from_l2_brief_caption", {}) or {} 

    prompt_input_dict = {}  # 杈撳嚭鏍煎紡锛歬ey涓篿d, value鍖呮嫭璇ey瀵瑰簲鐨?event"绛夊洓涓猭ey

    # 棣栧厛澶勭悊all_info涓殑淇℃伅
    for sid, info in all_info.items(): 
        sid_str = str(sid) 
        prompt_input_dict[sid_str] = { 
            # "event": info.get("caption", caption_map.get(sid_str, "")), 
            "event": l2_detail[info['l2_id']], 
            "implicit_info": info.get("implicit_info", ""), 
            "key_objects": ensure_list(info.get("key_objects", [])), 
            "event_correlations": ensure_list(info.get("event_correlations", "")) 
        } 

    # 濡傛灉all_info涓病鏈変俊鎭紝鍒欏鐞哻aption_map
    if not prompt_input_dict: 
        for sid, caption in caption_map.items(): 
            sid_str = str(sid) 
            prompt_input_dict[sid_str] = { 
                "event": caption, 
                "implicit_info": "", 
                "key_objects": [], 
                "event_correlations": "" 
            } 
            
    return prompt_input_dict,len(prompt_input_dict.keys())


def get_prompt(caption_list, wordcnt):
    """
    鏍规嵁缁撴瀯鍖栨暟鎹敓鎴愯棰戞憳瑕丳rompt
    瑕佹眰锛氬叿浣撲笉妯＄硦 + 涓嶆紡浜嬩欢 + 鏋佸害绮剧畝銆佹棤澶氫綑淇グ + 闀垮害涓ユ牸鎺у埗
    杈撳嚭keywords浠呭寘鍚細implicit_info, key_objects
    """
    prompt_instructions = f"""
浣犳槸涓撲笟鐨勮棰戝唴瀹瑰垎鏋怉I锛岃涓ユ牸渚濇嵁杈撳叆瀹屾垚涓ら」浠诲姟锛氱敓鎴愯繛璐憳瑕侊紙description锛夈€佹暣鍚堢粨鏋勫寲鍏抽敭璇嶏紙keywords锛夈€?
# 馃攽 杈撳叆鏍煎紡
- 杈撳叆`caption_list`涓哄瓧鍏告牸寮忥細{{"鐗囨ID": {{瀛楁}}}}
- 姣忎釜鐗囨鍖呭惈鍥哄畾瀛楁锛?  鈥?`event`锛氫簨浠舵弿杩?  鈥?`implicit_info`锛氶殣鍚俊鎭?  鈥?`key_objects`锛氬叧閿墿浣?  鈥?`event_correlations`锛氫簨浠跺叧鑱?浼忕瑪

# 馃摑 鎽樿鐢熸垚瑙勫垯
1. 瀛楁暟涓ユ牸鎺у埗鍦▄wordcnt}瀛楀乏鍙筹紝鍙皬骞呮诞鍔紝鍔″繀淇濊瘉绠€娲佹€с€?2. 浠呬繚鐣欐牳蹇冧簨瀹烇紝鍒犻櫎鍐椾綑褰㈠璇嶃€佸満鏅覆鏌撱€佹皼鍥寸儤鎵樼瓑鏃犲叧缁嗚妭銆?3. 涓ユ牸鎸夌収鏃堕棿椤哄簭姊崇悊锛屼笉寰楃渷鐣ヤ换鎰忎竴涓墖娈电殑浜嬩欢銆?4. 鎻忚堪闇€鍏蜂綋鏄庣‘锛岀姝㈡ā绯婃鎷細
   绂佹灏嗐€孉鎵撲簡B銆嶇畝鍐欎负銆孉涓嶣鍐茬獊銆嶏紝绂佹灏嗐€岃祼閲戝垱鑽啅銆嶇畝鍐欎负銆岀粰浜堣祻璧愩€嶏紱闇€娓呮櫚鍐欐槑浜虹墿+鍔ㄤ綔锛屼緥濡傝〃杩颁负[A鎵撲簡B]锛屼笉鍙啓涓篬B琚墦浜哴銆?5. 璇彞绱у噾绠€缁冿紝涓嶄娇鐢ㄥ啑闀夸慨楗板彞锛屼笉娣诲姞浠讳綍涓昏鑱旀兂鍐呭銆?6. 涓嶉仐婕忓叧閿汉鐗┿€佸叧閿姩浣滀笌鍏抽敭缁撴灉銆?7. 鎬荤粨璇彞鏈熬闇€鏍囨敞瀵瑰簲浜嬩欢鐨勭墖娈礗D锛涜嫢鍚屼竴浜嬩欢瀵瑰簲澶氫釜鐗囨ID锛岄渶鍏ㄩ儴鍒楀嚭銆?   绀轰緥锛氳緭鍏ヤ负{{"0":"A鍘籅瀹胯垗","1":"A鍜孊鍑哄幓鐜?}}锛屾€荤粨涓猴細A鍘籅瀹胯垗鍚嶽0]锛屼簩浜哄嚭鍘荤帺[1]銆?
# 2. 鏁村悎鍏抽敭璇嶏紙keywords锛?浠呬繚鐣欎互涓嬩袱涓瓧娈碉細
- `"implicit_info"`锛氭⒊鐞嗘墍鏈夐殣鍚俊鎭紝涓嶆鎷€佷笉鍒犲噺缁嗚妭锛屽弬鐓ф憳瑕佹牸寮忔爣娉ㄥ搴旂墖娈礗D銆傜ず渚嬶細鐗囨0闅愬惈淇℃伅涓衡€滄柊甯濈櫥鍩猴紝鏉冨姏鏇磋凯涔嬮檯鈥濓紝鐗囨1涓衡€滀簩浜哄湴浣嶆樉璧紝娣卞彈鏂板笣鍊氶噸鈥濓紝鏁村悎鍚庝负鈥滈泹姝ｇ櫥鍩哄紑鍚潈鍔涙洿杩璠0]锛岄殕绉戝涓庡勾缇瑰哀娣卞彈鏂板笣鍊氶噸[1]鈥濄€?- `"key_objects"`锛氬悎骞舵墍鏈夊叧閿墿浣撳苟鍘婚噸锛屼互鍒楄〃褰㈠紡杩斿洖銆?
# 鈿狅笍 杈撳嚭鏍煎紡瑕佹眰
1. 浠呰緭鍑哄悎娉旿SON鏍煎紡锛屼粎鍖呭惈`"description"`鍜宍"keywords"`涓や釜瀛楁銆?2. `keywords`鍐呬粎鍏佽瀛樺湪`"implicit_info"`銆乣"key_objects"`涓や釜瀛愬瓧娈点€?3. 鍏ㄧ▼浣跨敤绾腑鏂囷紝鏃犱换浣曞浣欐枃瀛椼€佹敞閲婂唴瀹广€?4. JSON鏍煎紡鏍囧噯瑙勮寖锛屾棤寮曞彿閿欒銆佹棤鏈熬澶氫綑閫楀彿銆?
# 馃挕 杈撳叆杈撳嚭绀轰緥
銆愯緭鍏ャ€?{{
  "0": {{
    "event": "鐢婚潰浠ラ泹瀹圭洓鏀剧殑绾㈢墶涓逛笌椋炴獝缈樿鐨勫彜鍏稿娈垮壀褰辩紦缂撳睍寮€锛屾湵绾㈠澧欎笌閹忛噾娈垮畤浜ょ粐鍑烘祿閮佺殑娓呭姘涘洿锛屼即闅忕潃搴勯噸鏃佺櫧瀹ｅ憡搴风啓鐨囧笣椹惧穿锛屾柊甯濋泹姝ｆ寮忕户鎵跨殗浣嶏紝寮€鍚竻鏈濇柊涓€杞殗鏉冩洿杩€?,
    "implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩箣闄?,
    "key_objects": ["绾㈢墶涓?, "鍙ゅ吀寤虹瓚"],
    "event_correlations": ["鑳屾櫙閾哄灚锛氬紩鍑洪泹姝ｇ櫥鍩虹殑鍘嗗彶鑺傜偣"]
  }},
  "1": {{
    "event": "闅嗙澶氫笌骞寸竟灏ц韩鐫€鍒跺紡瀹樻湇骞惰偐娌挎眽鐧界帀鐭抽樁鐧讳笂澶拰娈匡紝姝ュ叆閲戠ⅶ杈夌厡鐨勬鍐咃紱闆嶆甯濊韩鐫€鏄庨粍榫欒绔潗浜庨緳妞呬箣涓婏紝娈夸笅鏂囨鐧惧畼鏁撮綈鍒楅槦锛屼緷娆¤涓夊彥涔濇嫓涔嬬ぜ锛屽悜鏂板笣淇鏈濊春銆?,
    "implicit_info": "浜屼汉鍦颁綅鏄捐但锛屾繁鍙楁柊甯濆€氶噸",
    "key_objects": ["榫欐", "瀹樻湇"],
    "event_correlations": ["鎵挎帴澶у吀锛屽睍绀烘牳蹇冮噸鑷?]
  }}
}}

銆愯緭鍑恒€?{{
  "description": "绾㈢墶涓逛笌瀹鐐规槑娓呮湞鑳屾櫙[0]锛屽悍鐔欓┚宕╅泹姝ｇ櫥鍩猴紝闅嗙澶氫笌骞寸竟灏у叆娈匡紝闆嶆鎺ュ彈鐧惧畼琛岀ぜ[1]銆?,
  "keywords": {{
    "implicit_info": "闆嶆鐧诲熀寮€鍚潈鍔涙洿杩璠0]锛岄殕绉戝涓庡勾缇瑰哀娣卞彈鏂板笣鍊氶噸[1]",
    "key_objects": ["绾㈢墶涓?, "鍙ゅ吀寤虹瓚", "榫欐", "瀹樻湇"]
  }}
}}

# 馃寪 寰呭鐞嗘暟鎹?{caption_list}
"""
    return prompt_instructions


# def call_llm(client: OpenAI, model_name: str, question: str) -> str:
#     content = [{"type": "text", "text": question}]
#     response = client.chat.completions.create(
#         model=model_name,
#         messages=[{"role": "user", "content": content}],
#     )
#     return response.choices[0].message.content


def parse_output(output: str) -> Any:
    text = output or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.strip().replace("```json", "").replace("```", "")
    try:
        return json.loads(text)
    except Exception:
        l = text.find("{")
        r = text.rfind("}")
        if l != -1 and r != -1 and l < r:
            return json.loads(text[l : r + 1])
    return text


def summarize_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    idx, item, input_path, save_dir, model, api_key, base_url, l2_detail = task
    save_path = os.path.join(save_dir, f"{idx}.json")
    # save_path = get_long_path(save_path)
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as fr:
            return json.load(fr)

    prompt_input,len_input_list =map_input_for_prompt(item,l2_detail)
    print(f'len str(prompt_input):{len(str(prompt_input))}')
    question = get_prompt(prompt_input,len_input_list*40)
    print(f'len question:{len(question)}')
    client = OpenAI(api_key=api_key, base_url=base_url)
    raw_output = call_llm(client, model, question)
    if 'Error' in raw_output: 
        parsed_output = raw_output
    else:
        parsed_output = parse_output(raw_output)

    if isinstance(parsed_output, dict):
        summary_s1 = {
            "summary_S1_caption": parsed_output.get("description", ""),
            "summary_S1_keywords": parsed_output.get("keywords", {}),
            "summary_S1_title_list": item.get("title_list", []),
            "from_l2_brief_caption": item.get("from_l2_brief_caption", {}),
            "from_l2_brief_key_info": item.get("from_l2_brief_key_info", {}),
            "from_l2_brief_all_info": item.get("from_l2_brief_all_info", {}),
            "from_l2_brief_caption_id": item.get("from_l2_brief_caption_id", []),
        }
    else:
        summary_s1 = parsed_output

    out = {
        "summary_S1": summary_s1,
        "input_info_summary_S1": {
            "step2_merge_group_output_path": input_path,
            "prompt_full":question,
            "prompt_wo_input":get_prompt("",""),
            "prompt_input_key_mapped": prompt_input,
            "prompt_input_len": len_input_list,
            "raw_input_item": copy.deepcopy(item),
            "model": model,
        },
    }

    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(out, fw, ensure_ascii=False, indent=4)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step3: 鍩轰簬 merged_related_l2_info.json 鐢熸垚 summary S1")
    parser.add_argument(
        "--input-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step2_merge_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7\merged_related_l2_info.json",
    )
    parser.add_argument("--l2_detail_path", type=str, default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_detail.json")
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7_\v3",
    )
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    # parser.add_argument("--batch-limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("缂哄皯 API key锛岃閫氳繃 --api-key 鎴栫幆澧冨彉閲?OPENAI_API_KEY 鎻愪緵銆?)

    input_path = get_long_path(args.input_path)
    save_dir = get_long_path(os.path.join(args.save_dir, args.model))
    l2_detail_path = get_long_path(os.path.join(args.l2_detail_path))
    
    os.makedirs(save_dir, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as fr:
        data = json.load(fr)
    with open(l2_detail_path, "r", encoding="utf-8") as fr:
        l2_detail = json.load(fr)
    
    print(f'num related l2 info:{len(data)}')
    print(f'num l2 detail:{len(l2_detail)}')

    if not isinstance(data, list):
        raise TypeError("杈撳叆鏂囦欢蹇呴』鏄?list锛屾瘡涓厓绱犳槸涓€鏉?merged_related_l2_info銆?)

    prompt_inp_list=[]
    num_related_list=[]
    for item in data:
        num_related_list.append(len(item.get("related_l2_id_list", [])))
        prompt_inp=map_input_for_prompt(item,l2_detail)
        prompt_inp_list.append(prompt_inp)
    print(f'avg len(prompt_inp_list):{len(str(prompt_inp_list))/len(prompt_inp_list)}')
    print(f'max len(prompt_inp_list):{max(len(str(prompt_inp)) for prompt_inp in prompt_inp_list)}')
    print(f'avg num_related_list:{sum(num_related_list)/len(num_related_list)}')
    print(f'max num_related_list:{max(num_related_list)}')
    
    batch = [
        (idx, item, args.input_path, save_dir, args.model, args.api_key, args.base_url, l2_detail)
        for idx, item in enumerate(data[: args.batch_limit] if args.batch_limit else data)
    ]
    
    # batch=batch[:20]
    with Pool(args.pool_size) as pool:
        all_results = pool.map(summarize_one, batch)
    # all_results = []
    # for task in batch:
    #     all_results.append(summarize_one(task))

    # merged_save_path = get_long_path(os.path.join(save_dir, "summary_S1_all.json"))
    # with open(merged_save_path, "w", encoding="utf-8") as fw:
    #     json.dump(all_results, fw, ensure_ascii=False, indent=4)

    print(f"done. total={len(all_results)}")
    print(f"save_dir={save_dir}")
    # print(f"merged_file={merged_save_path}")


if __name__ == "__main__":
    main()
