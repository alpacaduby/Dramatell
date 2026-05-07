import argparse
import ast
import json
import os
import re
from multiprocessing.dummy import Pool

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

def get_prompt(l2_brief_caption, background_related_id_list, background_related_reason, background_caption_dict):
    """
    鐢熸垚浜嬩欢娣卞害鍒嗘瀽鎻愮ず璇嶏紙浼樺寲鐗堬級
    鍖呭惈澶氱淮搴︾殑Few-Shot绀轰緥鍜屼弗鏍肩殑鎬濈淮閾剧害鏉?    鏂板缁村害锛氫簨浠跺叧鑱旓紙鍥犳灉/浼忕瑪锛?    """
    prompt = f'''
# Role & Objective
浣犳槸涓€浣?*閫昏緫涓ュ瘑鐨勫彊浜嬩睛鎺?*銆?浣犵殑浠诲姟鏄垎鏋愩€愬綋鍓嶄簨浠?(Caption)銆戯紝骞剁粨鍚堛€愯儗鏅嚎绱㈠簱 (Background List)銆戞挵鍐欏綋鍓嶄簨浠剁殑闅愬惈淇℃伅銆佸叧閿墿浠朵互鍙婁簨浠堕棿鐨勯€昏緫鍏宠仈銆?鍏朵腑 related_background_id_list 鏄渶鏈夊彲鑳藉拰 Caption 鐩稿叧鐨勮儗鏅嚎绱㈢殑鑳屾櫙 id 鍒楄〃锛宺elated_background_reason 瑙ｉ噴浜嗚繖浜涜儗鏅嚎绱负浠€涔堝拰 Caption 鐩稿叧锛岃閲嶇偣鍏虫敞杩欎簺鑳屾櫙绾跨储銆?
# Analysis Dimensions (鍒嗘瀽缁村害)

1. **Implicit Info (闅愬惈淇℃伅/娼滃彴璇?**
   - **浠诲姟**锛氭彁鍙栤€滄病鏈夋槑璇翠絾鏄捐€屾槗瑙佲€濈殑淇℃伅銆備晶閲嶄簬**浜虹墿蹇冪悊銆佹儏缁姸鎬併€佹湭琛ㄨ揪鐨勬剰鍥?*鎴栦汉鐗╂€ф牸渚у啓銆?   - **瑙﹀彂鏉′欢**锛氬綋琛屼负鍙嶆槧浜嗕汉鐗╃殑蹇冪悊娲诲姩锛屾垨鑰呰儗鏅殫绀轰簡鏌愮瀵圭珛/鐖辨厱/闃磋皨鍏崇郴鏃躲€?   - **闄愬埗**锛氬繀椤讳粠鑳屾櫙涓垎鏋愬緱鍑猴紝涓嶈兘鍑┖鎹忛€犮€傚鏋滄槸鏄捐€屾槗瑙佺殑浜嬪疄鎻忓啓涓旀棤娣辨剰锛屾棤闇€鎻愬彇銆?   - **瀛楁暟**锛?0瀛椾互鍐呫€?
2. **Key Objects (鏍稿績鍏抽敭鐗?**
   - **浠诲姟**锛氭彁鍙栧鍓ф儏鎺ㄥ姩銆佷汉鐗╀氦浜掓湁鐗╃悊鎰忎箟鐨勫叿浣撶墿浣撱€?   - **瑙﹀彂鏉′欢**锛氭儏鑺傚拰鏌愮墿浣撳瘑鍒囩浉鍏筹紙濡傝瘉鐗┿€佸嚩鍣ㄣ€佷紶瀹跺疂銆佷簰鍔ㄧ墿鍝侊級銆?   - **闄愬埗**锛氬繀椤绘槸鍚嶈瘝銆傛帓闄よ儗鏅楗扮墿銆傚鏋滄病鏈夊叧閿墿浣擄紝杩斿洖绌哄垪琛?`[]`銆?
3. **Event Correlations (浜嬩欢鍏宠仈)**
   - **浠诲姟**锛氭槑纭寚鍑恒€愬綋鍓嶄簨浠躲€戜笌鍏朵粬銆愯儗鏅俊鎭€戜箣闂寸殑**缁撴瀯鎬ч€昏緫鍏崇郴**銆?   - **鍏虫敞鐐?*锛堝寘鎷絾涓嶉檺浜庡涓嬶級锛?     - **鍘熷洜 (Reason)**锛氳儗鏅腑鐨勬煇浜嬪鑷翠簡褰撳墠浜嬩欢鐨勫彂鐢熴€?     - **缁撴灉 (Result)**锛氬綋鍓嶄簨浠舵槸瀵硅儗鏅腑鏌愪簨鐨勫洖搴旀垨鐩存帴鍚庢灉銆?     - **浼忕瑪 (Foreshadowing)**锛氬綋鍓嶄簨浠剁粨鍚堣儗鏅紝鏆楃ず浜嗘湭鏉ョ殑鍓ф儏璧板悜鎴栨彮绀轰簡鏌愮闅愬柣銆?     - **浜虹墿蹇冪悊 (Psychologic)**锛氬綋鍓嶄簨浠惰〃鐜颁簡浜虹墿鐨勫績鐞嗗彉鍖栵紝鏆楃ず浜嗗仛鏌愪簨鐨勮涓哄姩鏈恒€?   - **鏍煎紡**锛氬瓧绗︿覆銆傞渶鎸囨槑鍏崇郴绫诲瀷銆備緥濡傦細"鍘熷洜锛氬洜涓鸿儗鏅腑鎻愬埌A鍙椾激锛屾墍浠ュ鑷村綋鍓岮璧拌矾璺涜剼銆? 鎴?"浼忕瑪锛氭澶勬彁鍒扮殑鏋紝鏆楃ず浜嗗悗缁殑澶嶄粐銆?
   - **闄愬埗**锛氬鏋滄病鏈夋槑鏄剧殑寮哄洜鏋滄垨浼忕瑪鍏崇郴锛岃杩斿洖绌哄瓧绗︿覆 ""銆?
# Note (娉ㄦ剰浜嬮」)
纭繚鎾板啓鐨勪俊鎭拰background鎻忚堪鍜屼簨浠舵弿杩扮浉绗︼紝濡傛灉涓嶇‘瀹氭煇浜涙帹鏂槸鍚︽纭紝闇€瑕佹敞鏄庘€滀笉纭畾姝ゆ帹璁烘槸鍚︽纭€濄€?
# Few-Shot Examples (鎬濈淮閾剧ず鑼?

## 绀轰緥 1锛氳儗鏅笌浜嬩欢寮虹浉鍏?(鎻愬彇鎴愬姛)
**Input:**
- Caption: "浼氳涓婏紝鏉庢槑榛橀粯鎶婅嚜宸辩殑鍜栧暋鎹㈢粰浜嗗紶鎬伙紝鎶婅嚜宸遍偅鏉病鍔ㄨ繃鐨勬嬁浜嗗洖鏉ャ€?
- Background List: ["鏉庢槑鍠滄鍠濊尪", "鏉庢槑姝ｅ湪鏋佸姏璁ㄥソ寮犳€讳互姹傚崌鑱?, "寮犳€诲垰鎵嶆姳鎬ㄥ挅鍟″噳浜?]
**Output Logic:**
{{
    "implicit_info": "鏉庢槑閫氳繃鎹㈢儹鍜栧暋鐨勭粏寰妇鍔ㄦ潵璁ㄥソ寮犳€伙紝鏈熸湜鑾峰緱鏅嬪崌鏈轰細銆?,
    "key_objects": ["鍜栧暋"],
    "event_correlations": "鍘熷洜/缁撴灉锛氬洜涓鸿儗鏅腑寮犳€绘姳鎬ㄥ挅鍟″噳浜嗭紝鐩存帴瀵艰嚧浜嗘潕鏄庢崲鍜栧暋杩欎竴琛屼负銆?
}}

## 绀轰緥 2锛氳儗鏅槸骞叉壈椤?(蹇呴』蹇界暐) -> 閲嶇偣鍙傝€?**Input:**
- Caption: "灏忕帇鍧愬湪闀挎涓婂彂鍛嗭紝鐪嬬潃澶╃┖銆?
- Background List: ["灏忕帇鏄ㄥぉ鍒氫腑浜嗕簲鐧句竾褰╃エ", "灏忕帇寰堣鍘屽悆棣欒彍", "闀挎鏄孩鑹茬殑"]
**Output Logic:**
{{
    "implicit_info": "灏忕帇鍙兘姝ｅ湪娑堝寲涓鐨勫法澶у枩鎮︼紝鎴栧浜庢煇绉嶈尗鐒剁姸鎬併€?,
    "key_objects": [],
    "event_correlations": "鍘熷洜锛氬皬鐜嬩腑褰╃エ鐨勮儗鏅槸瀵艰嚧浠栨鍒诲彂鍛嗙殑鍘熷洜銆?
}}
*(瑙ｉ噴锛氳櫧鐒惰儗鏅湁鈥滆鍘岄鑿溾€濓紝浣嗗拰鍙戝憜鏃犲叧銆備腑褰╃エ鏄彂鍛嗙殑鍘熷洜锛屾晠鍦ㄥ叧鑱斾腑鎸囧嚭銆?*

## 绀轰緥 3锛氫紡绗斾笌鎺ㄧ悊 (绮惧噯鎻愬彇)
**Input:**
- Caption: "渚︽帰鎴翠笂鎵嬪锛屾崱璧蜂簡鍦颁笂鐨勭儫澶淬€?
- Background List: ["渚︽帰鏄ㄥぉ鍜屽瀛愬惖鏋朵簡", "杩欐槸涓€涓鐑熺殑瀵嗗鏉€浜虹幇鍦?, "姝昏€呬笉鍚哥儫"]
**Output Logic:**
{{
    "implicit_info": "渚︽帰鍙戠幇浜嗙幇鍦虹殑寮傚父鐐癸紝鎺ㄦ柇鍑烘湁澶栦汉杩涘叆銆?,
    "key_objects": ["鐑熷ご"],
    "event_correlations": "浼忕瑪锛氱粨鍚堟鑰呬笉鍚哥儫鐨勮儗鏅紝鐑熷ご鐨勫嚭鐜版槸鎻ず鍑舵墜韬唤鐨勫叧閿紡绗斻€?
}}

# Current Inputs (寰呭鐞?
**Caption (褰撳墠浜嬩欢)**: "{l2_brief_caption}"
**Background List (鑳屾櫙绾跨储搴?**: {background_caption_dict}
**Related Background ID List (鐩稿叧鑳屾櫙绾跨储id鍒楄〃)**: {background_related_id_list}
**Related Background Reason (鐩稿叧鑳屾櫙绾跨储鍘熷洜)**: {background_related_reason}

# Output Format Requirements
1.  鐩存帴杈撳嚭涓€涓?JSON 瀛楀吀 (Dict)锛屼笉鏄痩ist!!!!!!
2.  涓嶈鍖呭惈 Markdown 鏍囪 (濡?```json)銆?3.  閿悕蹇呴』涓猴細 `"implicit_info"`, `"key_objects"`, `"event_correlations"`銆?寮€濮嬭緭鍑猴細
'''
    return prompt




def get_prompt_v2(text):
    prompt = f'''
淇杈撳叆鍐呭锛岀‘淇濊緭鍑虹鍚堜互涓?JSON Dict 鏍煎紡锛屽彲琚?json 瑙ｆ瀽銆?涓嶈鏀瑰啓鍘熸剰锛屼笉瑕佽緭鍑哄叾浠栧唴瀹广€?
{{
    "implicit_info": "",
    "key_objects": [],
    "event_correlations": ""
}}

杈撳叆涓猴細
{text}
'''
    return prompt


def chat_gpt_gemini(client, model_name, question, strip_mode_1=False, strip_mode_2=False):
    content = [{"type": "text", "text": question}]
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}]
    )
    r = response.choices[0].message.content
    if r is None:
        return ""
    r = str(r).strip()
    r = re.sub(r"^```(?:json)?\s*", "", r, flags=re.IGNORECASE)
    r = re.sub(r"\s*```$", "", r)
    return r.strip()


def extract_json_fragment(text):
    text = str(text).strip()
    if not text:
        return text

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]

    return text


def safe_load_json_like(text):
    candidate = extract_json_fragment(text)
    if candidate == "":
        return None

    try:
        return json.loads(candidate)
    except Exception:
        pass

    try:
        return ast.literal_eval(candidate)
    except Exception:
        return None


def is_implicit_info_dict(obj):
    if not isinstance(obj, dict):
        return False
    required_keys = {"implicit_info", "key_objects", "event_correlations"}
    return required_keys.issubset(set(obj.keys()))


def judge_implicit_info_parseable(client, raw_text, model):
    judge_prompt = f'''
鍒ゆ柇涓嬮潰鏂囨湰涓槸鍚﹀凡缁忓寘鍚竴涓彲瑙ｆ瀽涓轰互涓嬫牸寮忕殑 JSON Dict锛?{{
    "implicit_info": "",
    "key_objects": [],
    "event_correlations": ""
}}

濡傛灉鍙互锛岃緭鍑猴細{{"can_parse": true}}
濡傛灉涓嶅彲浠ワ紝杈撳嚭锛歿{"can_parse": false}}
涓嶈杈撳嚭浠讳綍鍏朵粬鍐呭銆?
寰呭垽鏂枃鏈細
{raw_text}
'''
    output = call_llm(client, model, judge_prompt)
    parsed = safe_load_json_like(output)
    if isinstance(parsed, dict):
        return bool(parsed.get("can_parse", False))
    return False


def continue_process(save_path):
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)
        save_info = data.get("l2_brief_implicit_info")
        if is_implicit_info_dict(save_info):
            return True
    return False


def process(inp):
    l2_brief_caption, background_related_id_list, background_related_reason, background_caption_dict, background_id_list, data, save_path, model, client = inp

    if continue_process(save_path):
        return

    question0 = get_prompt(
        l2_brief_caption,
        background_related_id_list,
        background_related_reason,
        background_caption_dict,
    )
    print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)

    ans = safe_load_json_like(output)
    if not is_implicit_info_dict(ans):
        ans = output

    data["l2_brief_implicit_info"] = ans
    input_info = data.setdefault("l2_brief_implicit_info_input_info", {})
    input_info["refine_model"] = model

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def process_refine(inp):
    raw_text, data, save_path, model, client = inp

    if continue_process(save_path):
        return

    question0 = get_prompt_v2(raw_text)
    print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)

    ans = safe_load_json_like(output)
    if not is_implicit_info_dict(ans):
        ans = output

    data["l2_brief_implicit_info"] = ans
    input_info = data.setdefault("l2_brief_implicit_info_input_info", {})
    input_info["refine_model"] = model

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


# def get_long_path(path):
#     abs_path = os.path.abspath(path)
#     if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
#         return f"\\\\?\\{abs_path}"
#     return abs_path


def main():
    parser = argparse.ArgumentParser(description='浜嬩欢鍒嗘瀽瑙ｆ瀽鍣?)
    parser.add_argument(
        '--api-key',
        default=os.environ.get("OPENAI_API_KEY", ""),
        help='OpenAI API瀵嗛挜'
    )
    parser.add_argument(
        '--input_dir',
        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step2_summary_implicit_info\v1_allbg\l3\gemini-3-pro-preview',
        help='杈撳叆鏂囦欢鐩綍'
    )
    parser.add_argument(
        '--output-dir',
        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine',
        help='杈撳嚭缁撴灉鐩綍'
    )
    parser.add_argument(
        '--base-url',
        default='https://api.pumpkinaigc.online/v1/',
        help='API鍩虹鍦板潃'
    )
    parser.add_argument(
        '--model',
        default='gpt-4.1-mini',
        help='鐢ㄤ簬鍒ゆ柇鍙В鏋愭€у拰 refine 鐨勬ā鍨?
    )
    parser.add_argument(
        '--replace_model',
        default='gpt-5.2-chat',
        help='褰撳師缁撴灉涓嶅彲瑙ｆ瀽鎴栬繃鐭椂锛屽洖閫€閲嶅仛浣跨敤鐨勬ā鍨?
    )
    parser.add_argument(
        '--max-workers',
        type=int,
        default=20,
        help='鏈€澶х嚎绋嬫暟'
    )

    args = parser.parse_args()

    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url
    )

    input_dir = get_long_path(args.input_dir)
    first_file = next((name for name in os.listdir(input_dir) if name.endswith(".json")), None)
    if first_file is None:
        raise FileNotFoundError(f"杈撳叆鐩綍涓嬫病鏈?json 鏂囦欢: {input_dir}")

    with open(os.path.join(input_dir, first_file), 'r', encoding='utf-8') as fr:
        sample_data = json.load(fr)

    tag = sample_data['l2_brief_implicit_info_input_info']['background_tag']
    model_or = os.path.basename(input_dir)
    output_dir = get_long_path(os.path.join(args.output_dir, tag, model_or))
    os.makedirs(output_dir, exist_ok=True)

    batch = []
    batch2 = []
    can_parse_cnt = {
        'true': 0,
        'false': 0,
    }

    for filename in os.listdir(input_dir):
        if not filename.endswith(".json"):
            continue

        input_path = os.path.join(input_dir, filename)
        save_path = os.path.join(output_dir, filename)

        if os.path.exists(save_path):
            with open(save_path, 'r', encoding='utf-8') as fr:
                data = json.load(fr)
        else:
            with open(input_path, 'r', encoding='utf-8') as fr:
                data = json.load(fr)

        l2_brief_implicit_info = data.get('l2_brief_implicit_info')
        if is_implicit_info_dict(l2_brief_implicit_info):
            with open(save_path, 'w', encoding='utf-8') as fw:
                json.dump(data, fw, indent=4, ensure_ascii=False)
            continue

        input_info = data['l2_brief_implicit_info_input_info']
        l2_brief_caption = data['l2_brief_caption']
        background_related_id_list = input_info['related_background_id_list']
        background_related_reason = input_info['related_background_reason']
        background_caption_dict = input_info['background_caption']
        background_id_list = input_info['background_id_list']

        related_bg = l2_brief_implicit_info
        if len(str(related_bg)) > 10:
            can_parse = judge_implicit_info_parseable(client, related_bg, model=args.model)
            print(can_parse)
            if can_parse:
                batch.append((related_bg, data, save_path, args.model, client))
                can_parse_cnt['true'] += 1
            else:
                batch2.append((
                    l2_brief_caption,
                    background_related_id_list,
                    background_related_reason,
                    background_caption_dict,
                    background_id_list,
                    data,
                    save_path,
                    args.replace_model,
                    client,
                ))
                can_parse_cnt['false'] += 1
        else:
            batch2.append((
                l2_brief_caption,
                background_related_id_list,
                background_related_reason,
                background_caption_dict,
                background_id_list,
                data,
                save_path,
                model_or,
                client,
            ))

    print('len(batch2)', len(batch2))
    print('len(batch)', len(batch))
    print('can_parse_cnt', can_parse_cnt)

    with Pool(args.max_workers) as p:
        p.map(process, batch2)
    with Pool(args.max_workers) as p:
        p.map(process_refine, batch)


if __name__ == '__main__':
    main()
