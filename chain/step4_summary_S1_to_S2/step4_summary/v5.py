import argparse
import copy
import json
import os
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Tuple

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


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def choose_title_text(item: Dict[str, Any]) -> str:
    title_candidates = ensure_list(item.get("summary_S2_title_candidates(tmp)", []))
    title_candidates = [str(x).strip() for x in title_candidates if str(x).strip()]
    if not title_candidates:
        return ""

    seen = set()
    deduped: List[str] = []
    for title in title_candidates:
        if title in seen:
            continue
        seen.add(title)
        deduped.append(title)
    return "锛?.join(deduped)


def id_sort_key(v: str):
    if v.isdigit():
        return (0, int(v))
    return (1, v)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def normalize_id(raw: Any) -> str:
    if isinstance(raw, int):
        return str(raw)
    return str(raw).strip()


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        ids = [normalize_id(v) for v in values]
    elif values in (None, ""):
        ids = []
    else:
        ids = [normalize_id(values)]
    ids = [v for v in ids if v]
    return sorted(set(ids), key=id_sort_key)


def collect_batch_files(input_root: str, selected_models: List[str]) -> List[str]:
    root = get_long_path(input_root)
    files: List[str] = []
    selected_models = selected_models or []

    for cur_root, _, names in os.walk(root):
        for name in names:
            if not (name.startswith("batch_") and name.endswith(".json")):
                continue
            full_path = os.path.join(cur_root, name)
            if selected_models and not any(model_name in full_path for model_name in selected_models):
                continue
            files.append(full_path)

    return sorted(files)


def extract_raw_s1_ids(rel_item: Dict[str, Any], summary_item: Dict[str, Any], related_ids: List[str]) -> List[str]:
    candidates: List[str] = []

    for key in ["from_summary_S1_id_list", "S1_id_list", "from_S1_id_list"]:
        value = rel_item.get(key)
        if value not in (None, ""):
            candidates.extend(normalize_id_list(value))

    for key in ["from_summary_S1_id_list", "S1_id_list", "from_S1_id_list"]:
        value = summary_item.get(key)
        if value not in (None, ""):
            candidates.extend(normalize_id_list(value))

    for key in ["from_summary_S1_caption", "from_summary_S1_keywords", "from_summary_S1_file"]:
        value = summary_item.get(key, {}) or {}
        if isinstance(value, dict):
            candidates.extend(normalize_id_list(list(value.keys())))

    if not candidates:
        candidates.extend(related_ids)

    return sorted(set(candidates), key=id_sort_key)


def extract_items_from_step1_dir(input_dir: str, selected_models: List[str]) -> List[Dict[str, Any]]:
    batch_files = collect_batch_files(input_dir, selected_models)
    if not batch_files:
        return []

    raw_items: List[Dict[str, Any]] = []
    for path in batch_files:
        try:
            data = load_json(path)
        except Exception as exc:
            print(f"skip unreadable file: {path}, err={exc}")
            continue

        related = data.get("related_summary_S1_id_list", []) or []
        summary = data.get("summary_S1_relation", []) or []
        if not isinstance(related, list):
            continue

        for idx, rel_item in enumerate(related):
            if not isinstance(rel_item, dict):
                continue
            related_ids = normalize_id_list(rel_item.get("caption_id", []))
            if not related_ids:
                continue

            summary_item = summary[idx] if idx < len(summary) and isinstance(summary[idx], dict) else {}
            raw_s1_ids = extract_raw_s1_ids(rel_item, summary_item, related_ids)

            title = rel_item.get("title", "")
            summary_brief = rel_item.get("summary_brief", "")
            raw_items.append(
                {
                    "related_summary_S1_id_list": related_ids,
                    "summary_S2_title_candidates(tmp)": [str(title)] if str(title).strip() else [],
                    "summary_S2_caption_candidates(tmp)": [str(summary_brief)] if str(summary_brief).strip() else [],
                    "from_summary_S1_caption": summary_item.get("from_summary_S1_caption", {}) or {},
                    "from_summary_S1_keywords": summary_item.get("from_summary_S1_keywords", {}) or {},
                    "from_summary_S1_file": summary_item.get("from_summary_S1_file", {}) or {},
                    "from_related_summary_S1_id_list_before_merge": [
                        {
                            "related_summary_S1_id_list": related_ids,
                            "S1_id_list": raw_s1_ids,
                        }
                    ],
                }
            )

    return raw_items


def map_input_for_prompt(item: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], int]:
    caption_map = item.get("from_summary_S1_caption", {}) or {}
    keyword_map = item.get("from_summary_S1_keywords", {}) or {}
    related_ids = item.get("related_summary_S1_id_list", []) or []

    id_list = [str(x) for x in related_ids if str(x).strip()]
    if not id_list:
        id_list = [str(k) for k in caption_map.keys()]
    id_list=list(set(id_list))
    id_list.sort(key=lambda x: int(x))

    prompt_input: Dict[str, Dict[str, Any]] = {}
    for sid in id_list:
        sid_int = int(sid) if sid.isdigit() else sid

        caption = caption_map.get(sid, caption_map.get(sid_int, ""))
        kw = keyword_map.get(sid, keyword_map.get(sid_int, {}))
        if not isinstance(kw, dict):
            kw = {}

        prompt_input[sid] = {
            "event": caption,
            "implicit_info": kw.get("implicit_info", ""),
            "key_objects": ensure_list(kw.get("key_objects", [])),
        }

    return prompt_input, len(prompt_input)


def get_prompt(caption_list, wordcnt, title):
    """
    鏍规嵁缁撴瀯鍖栨暟鎹敓鎴愯棰戞憳瑕丳rompt
    瑕佹眰锛氬叿浣撲笉妯＄硦 + 涓嶆紡浜嬩欢 + 鏋佸害绮剧畝銆佹棤澶氫綑淇グ + 闀垮害涓ユ牸鎺у埗
    杈撳嚭keywords浠呭寘鍚細implicit_info, key_objects
    """
    prompt_instructions = f"""
浣犳槸涓撲笟瑙嗛鍐呭鍒嗘瀽AI銆傝涓ユ牸鎸夎緭鍏ュ畬鎴愪袱椤逛换鍔★細鐢熸垚杩炶疮鎽樿锛坉escription锛夈€佹暣鍚堢粨鏋勫寲鍏抽敭璇嶏紙keywords锛夈€?

# 馃攽 杈撳叆鏍煎紡
- 杈撳叆 `caption_list` 涓哄瓧鍏革細{{"鐗囨ID": {{瀛楁}}}}锛宼itle涓烘憳瑕佷富绾夸俊鎭細{title}
- `caption_list`姣忎釜鐗囨鍥哄畾瀛楁锛?
  鈥?`event`锛氫簨浠舵弿杩?
  鈥?`implicit_info`锛氶殣鍚俊鎭?
  鈥?`key_objects`锛氬叧閿墿浣?
  鈥?`event_correlations`锛氫簨浠跺叧鑱?浼忕瑪

1. 鐢熸垚鎽樿
- 缁撳悎event鍜宨mplicit_info鐢熸垚鎽樿锛屾憳瑕佷腑鍙互閫傚綋浣撶幇閮ㄥ垎闅愬惈淇℃伅锛屼娇寰楁弿杩版洿鍏锋湁瑙ｉ噴鎬с€傚叾浣欐湭鍦ㄦ憳瑕佷腑浣撶幇鐨勯殣鍚俊鎭啓鍦╥mplicit_info涓€?
- 娉ㄦ剰锛歟vent鍜宨mplicit_info姣忓彞璇濈粨灏惧彲鑳介檮甯﹀ [0] 杩欑被鏍囪瘑锛岃鍕垮垹闄ゃ€傚鏋滄憳瑕佷腑鐨勬煇涓€鍙ヨ瘽鍙傝€冧簡涓嶅悓鏉ユ簮鐨勪俊鎭紝鍒欑粨灏鹃渶瑕佹爣娉ㄦ墍鏈夊嚭澶勶紝鏍煎紡涓篬0,1]銆備緥濡傝鎽樿鍙傝€冧簡event涓殑鈥淎鎵撲簡B[0]銆傗€濆拰implicit_info涓殑鈥淎瀵笲蹇冩€€涓嶆弧[2]銆傗€濓紝鐢熸垚鐨勬憳瑕佷负锛欰瀵笲蹇冩€€涓嶆弧[0]锛屾墍浠鎵撲簡B[2]銆傝绫绘爣璇嗕唬琛ㄦ椂闂翠俊鎭紝鏁板瓧瓒婂皬锛屽搴斿唴瀹瑰湪鍓ф儏涓嚭鐜扮殑鏃堕棿瓒婃棭銆傚彲渚濇嵁姝ゆ爣璇嗚鑼冩⒊鐞嗘€荤粨鏂囨湰鐨勬椂闂撮『搴忋€?
- **浠itle淇℃伅鐨勪负涓婚鎾板啓鎽樿锛屽拰涓婚鐩稿叧鐨勪簨浠跺彲浠ュ啓寰楁洿璇︾粏锛屽叾浠栧垯鍙互鏇寸畝鐣ョ敋鑷冲垹闄わ紝涓昏浠诲姟鏄氦浠ｆ竻妤氬拰涓婚鏈夊叧鐨勫墽鎯呫€?*濡傛灉浜嬩欢id1鍜宼itle鍏崇郴杈冨皬锛屼笖鍜屽叾浠栦竴浜涗簨浠讹紙濡俰d2锛夊叧绯昏緝涓虹揣瀵嗭紝鍒欐€荤粨鍚庡彞鏈彲鐢╗id1,id2]琛ㄧず銆?




# 馃摑 鎽樿鐢熸垚瑙勫垯
1. 瀛楁暟**涓ユ牸鎺у埗鍦?{wordcnt} 瀛楀乏鍙?*锛屽厑璁哥◢寰鍔犲瓧鏁帮紝浣嗗敖鍙兘淇濊瘉绠€娲併€?
2. 淇濈暀鏍稿績浜嬪疄锛氬垹闄や笉蹇呰鐨勫舰瀹硅瘝銆佸満鏅覆鏌擄紝涓嶅啓姘涘洿绛夋棤鍏崇粏鑺傘€?
3. 娉ㄦ剰锛?鐗囨ID*涓嶄竴瀹氳〃绀烘椂闂村厛鍚庨『搴忥紝缁撳悎event鍜宨mplicit_info涓彞瀛愭湯灏剧殑鏁板瓧鏍囪瘑鍒ゆ柇鏃堕棿锛屾暟瀛楄秺灏忎唬琛ㄦ椂闂磋秺鏃┿€?
4. 鎻忚堪蹇呴』鍏蜂綋锛岀姝㈡ā绯婃鎷細
   绂佹鎶娿€孉鎵撲簡B銆嶅啓鎴愩€孉涓嶣鍐茬獊銆嶏紱绂佹鎶娿€岃祼閲戝垱鑽啅銆嶅啓鎴愩€岀粰浜堣祻璧愩€嶏紱蹇呴』鍐欐竻浜虹墿+鍔ㄤ綔锛屼緥濡俒A鎵撲簡B]锛屼笉鑳藉啓鎴怺B琚墦浜哴銆?
5. 璇彞绱у噾绠€娲侊紝涓嶄娇鐢ㄩ暱淇グ鍙ワ紝涓嶆坊鍔犻澶栬仈鎯炽€?
6. 涓嶉仐婕忓叧閿儏鑺傘€佸叧閿汉鐗┿€佸叧閿姩浣溿€佸叧閿粨鏋溿€?
7. 鍙兘涓€涓簨浠剁偣鍦ㄥ涓墖娈典腑鍧囨湁鎻愬強锛岃浜嬩欢鐐瑰彧闇€瑕佸湪鎬荤粨涓彁鍙婁竴娆★紝娉ㄦ剰涓嶅悓浜嬩欢鐐圭殑鏃堕棿椤哄簭銆?
8. 浠旂粏妫€鏌ユ槸鍚﹀瓨鍦ㄩ噸瑕佹儏鑺傞仐婕忥紝濡傛湁闇€瑕佽ˉ鍏呫€?
9. 涓嶈閬楁紡浜嬩欢鐨勫墠鍥犲悗鏋滐紙濡傛湁浜や唬锛夛紝淇濊瘉閫昏緫鐨勬祦鐣呮€с€?
10. 鍦ㄦ渶缁堣緭鍑轰箣鍓嶏紝鍐嶆妫€鏌ユ槸鍚﹀瓨鍦ㄤ簨浠堕仐婕忥紝濡傛湁閬楁紡闇€瑕佽ˉ涓娿€?


# 2. 鏁村悎鍏抽敭璇嶏紙keywords锛?
浠呬繚鐣欎互涓嬩袱涓瓧娈碉細
- `"implicit_info"`锛?
    - 鏁寸悊**鏈湪鎬荤粨涓綋鐜?*鐨勯殣鍚俊鎭€?
    - 涓嶈鍜屾€荤粨涓殑淇℃伅閲嶅锛屽彧浣撶幇鎬荤粨涓湭鎻愬強鐨勪俊鎭紝涓旇淇℃伅搴旇淇濈暀鍘熸湁缁嗚妭锛屼笉鑳藉お妯＄硦銆?
    - 娉ㄦ剰锛氭瘡鍙ヨ瘽缁撳熬鍙兘闄勫甫濡?["0"] 杩欑被鏍囪瘑锛岃鍕垮垹闄ゃ€傝绫绘爣璇嗕唬琛ㄦ椂闂翠俊鎭紝鏁板瓧瓒婂皬锛屽搴斿唴瀹瑰湪鍓ф儏涓嚭鐜扮殑鏃堕棿瓒婃棭銆傚彲渚濇嵁姝ゆ爣璇嗚鑼冩⒊鐞嗘€荤粨鏂囨湰鐨勬椂闂撮『搴忋€?
    - 涓嶅疁杩囬暱锛堜笉寰楄秴杩囨€荤粨鐨?/2锛夛紝鍦ㄨ█绠€鎰忚祬鐨勬儏鍐典笅浜や唬娓呮櫚鍏蜂綋銆?
    - 娉ㄦ剰淇濆瓨鐨勬槸鈥滈殣鍚俊鎭€濓紝涓€鑸槸鎸囨湭鍦ㄥ墽鎯呬腑鐩存帴浣撶幇鐨勪俊鎭紝渚嬪鏌愭煇浜嬩欢浣撶幇浜嗘煇浜虹殑鎬ф牸銆佽浆鍙橈紝鏌愪簨浠舵槸浼忕瑪绛夌瓑銆傚彧鏀堕泦绗﹀悎闅愬惈淇℃伅瀹氫箟鐨勪俊鎭€?
- `"key_objects"`锛氬悎骞舵墍鏈夊叧閿墿浣撳苟鍘婚噸锛岃繑鍥炲垪琛?

# 鈿狅笍 杈撳嚭鏍煎紡
1. 鍙緭鍑?*鍚堟硶JSON**锛屼粎鍚?`"title"`銆?`"description"` 鍜?`"keywords"`
2. `keywords` 鍐呭彧鍏佽 `"implicit_info"`銆乣"key_objects"`
3. 绾腑鏂囷紝鏃犱换浣曞浣欐枃瀛椼€佹敞閲?
4. JSON鏍煎紡瑙勮寖锛屾棤鍙屽紩鍙烽敊璇€佹棤灏鹃€楀彿

# 馃挕 杈撳叆杈撳嚭绀轰緥
銆愯緭鍏ャ€?
title: "搴风啓鐨囧笣椹惧穿锛屾柊甯濋泹姝?,
caption_list:{{
  "0": {{
    "event": "鐢婚潰浠ラ泹瀹圭洓鏀剧殑绾㈢墶涓逛笌椋炴獝缈樿鐨勫彜鍏稿娈垮壀褰辩紦缂撳睍寮€锛屾湵绾㈠澧欎笌閹忛噾娈垮畤浜ょ粐鍑烘祿閮佺殑娓呭姘涘洿锛屼即闅忕潃搴勯噸鏃佺櫧瀹ｅ憡搴风啓鐨囧笣椹惧穿锛屾柊甯濋泹姝ｆ寮忕户鎵跨殗浣嶏紝寮€鍚竻鏈濇柊涓€杞殗鏉冩洿杩璠0]銆?,
    "implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩箣闄匸0]",
    "key_objects": ["绾㈢墶涓?, "鍙ゅ吀寤虹瓚"],
    "event_correlations": ["鑳屾櫙閾哄灚锛氬紩鍑洪泹姝ｇ櫥鍩虹殑鍘嗗彶鑺傜偣"]
  }},
  "1": {{
    "event": "闅嗙澶氫笌骞寸竟灏ц韩鐫€鍒跺紡瀹樻湇骞惰偐娌挎眽鐧界帀鐭抽樁鐧讳笂澶拰娈匡紝姝ュ叆閲戠ⅶ杈夌厡鐨勬鍐匸2]锛涢泹姝ｅ笣韬潃鏄庨粍榫欒绔潗浜庨緳妞呬箣涓婏紝娈夸笅鏂囨鐧惧畼鏁撮綈鍒楅槦锛屼緷娆¤涓夊彥涔濇嫓涔嬬ぜ锛屽悜鏂板笣淇鏈濊春[3]銆?,
    "implicit_info": "浜屼汉鍦颁綅鏄捐但锛屾繁鍙楁柊甯濆€氶噸[1]",
    "key_objects": ["榫欐", "瀹樻湇"],
    "event_correlations": ["鎵挎帴澶у吀锛屽睍绀烘牳蹇冮噸鑷?]
  }}
}}

銆愯緭鍑恒€?
{{
  "title": "闆嶆鐧诲熀锛岄殕绉戝涓庡勾缇瑰哀鍙楀€氶噸",
  "description": "绾㈢墶涓逛笌瀹鐐规槑娓呮湞鑳屾櫙锛屽悍鐔欓┚宕╅泹姝ｇ櫥鍩篬0]锛岄殕绉戝涓庡勾缇瑰哀鍏ユ[2]锛岄泹姝ｆ帴鍙楃櫨瀹樿绀糩3]銆?,
  "keywords": {{
    "implicit_info": "闆嶆鐧诲熀寮€鍚潈鍔涙洿杩璠0]锛岄殕绉戝涓庡勾缇瑰哀娣卞彈鏂板笣鍊氶噸[1]",
    "key_objects": ["绾㈢墶涓?, "鍙ゅ吀寤虹瓚", "榫欐", "瀹樻湇"]
  }}
}}

# 馃寪 寰呭鐞嗘暟鎹?
title: {title}
浜嬩欢鎻忚堪锛歿caption_list}

"""
    return prompt_instructions


# def call_llm(client: OpenAI, model_name: str, question: str) -> str:
#     # safety_settings = {
#     #     "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
#     #     "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
#     #     "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
#     #     "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE"
#     # }
#     try:
#         response = client.chat.completions.create(
#             model=model_name,
#             messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
#             # extra_headers={
#             #     "X-Gemini-Safety-Settings": str(safety_settings)  # 鍏蜂綋澶村瓧娈佃鍙傝€冧綘鐨勫吋瀹圭鐐规枃妗?
#             # }
#         )
#         content = response.choices[0].message.content or ""
#         if isinstance(content, list):
#             parts: List[str] = []
#             for item in content:
#                 if isinstance(item, dict) and item.get("type") == "text":
#                     parts.append(item.get("text", ""))
#                 else:
#                     parts.append(str(item))
#             return "".join(parts)
#         return str(content)
#     except Exception as e:
#         return 'Error Code ' + str(e)

def parse_output(output: str) -> Any:
    text = (output or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and l < r:
        try:
            return json.loads(text[l : r + 1])
        except Exception:
            return text
    return text


def summarize_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    idx, item, input_path, save_dir, model, api_key, base_url = task
    save_path = os.path.join(save_dir, f"{idx}.json")

    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as fr:
            return json.load(fr)

    prompt_input, n_events = map_input_for_prompt(item)
    target_words = n_events * 40
    title_text = choose_title_text(item)
    len_input_str=len(str(prompt_input))+len(title_text)
    print('input_str_len:',len_input_str)
    question = get_prompt(prompt_input, target_words, title_text)

    client = OpenAI(api_key=api_key, base_url=base_url)
    raw_output = call_llm(client, model, question)
    if 'Error' in raw_output:
        parsed_output = raw_output
    else:
        parsed_output = parse_output(raw_output)
    len_out_str=len(str(parsed_output))
    print('len_out_str:',len_out_str)

    if isinstance(parsed_output, dict):
        summary_s2 = {
            "summary_S2_title": parsed_output.get("title", ""),
            "summary_S2_caption": parsed_output.get("description", ""),
            "summary_S2_keywords": parsed_output.get("keywords", {}),
            "from_summary_S1_id_list": item.get("related_summary_S1_id_list", []),
            "from_summary_S1_caption": item.get("from_summary_S1_caption", {}),
            "from_summary_S1_keywords": item.get("from_summary_S1_keywords", {}),
            "from_summary_S1_file": item.get("from_summary_S1_file", {}),
            
            
        }
    else:
        summary_s2 = parsed_output

    out = {
        "summary_S2": summary_s2,
        "step4_step3_input_info_summary_S2": {
            "step2_merge_output_path": input_path,
            "prompt_full": question,
            "prompt_input": prompt_input,
            "prompt_title": title_text,
            "prompt_input_len": n_events,
            "raw_input_item": copy.deepcopy(item),
            "model": model,
        },
        "raw_model_output": raw_output,
        "len_input_str":len_input_str,
        "len_output_str":len_out_str,
    }

    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(out, fw, ensure_ascii=False, indent=4)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step4: 鍩轰簬 merged_related_summary_S1_info 鎴?step1 鐩綍鐢熸垚 summary_S2")
    parser.add_argument(
        "--input-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_v2_refine\chunk_size_30000_overlap_2000\gemini-3.1-pro-preview",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v5_wo_merge",
    )
    parser.add_argument(
        "--selected-models",
        nargs="+",
        default=["gemini-3.1-pro-preview"],
        help="褰?input-path 涓虹洰褰曟椂锛屼粎澶勭悊杩欎簺妯″瀷瀛愮洰褰曪紱浼犵┖鍒欏鐞嗗叏閮?,
    )
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    # parser.add_argument("--model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        # default="",#!tmp
        default="",
        # default="",#!tmp
        # default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        # default="https://api.pumpkinaigc.online/v1/",
        # default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    return parser.parse_args()

   
def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("缂哄皯 API key锛岃閫氳繃 --api-key 鎻愪緵")

    input_path = get_long_path(args.input_path)
    save_dir = get_long_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    if os.path.isdir(input_path):
        data = extract_items_from_step1_dir(input_path, args.selected_models)
        if not data:
            raise ValueError(f"杈撳叆鐩綍涓嬫湭鎵惧埌鍙鐞嗙殑 batch 鏂囦欢: {input_path}")
    else:
        with open(input_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)
    
    len_useful_d_list=[]
    num_related_S1_list=[]
    print(f"num related_S1 group: {len(data)}")
    for d in data: 
        useful_d,num_related_S1 = map_input_for_prompt(d)
        len_useful_d_list.append(len(str(useful_d)))
        num_related_S1_list.append(num_related_S1)
        
    print(f"max len_useful_d: {max(len_useful_d_list)}")
    print(f"avg len_useful_d: {sum(len_useful_d_list)/len(len_useful_d_list)}")
    print(f"max num_related_S1: {max(num_related_S1_list)}")
    print(f"avg num_related_S1: {sum(num_related_S1_list)/len(num_related_S1_list)}")
    
    if not isinstance(data, list):
        raise TypeError("杈撳叆鏂囦欢蹇呴』鏄?list")

    print(f"num merged summary_S1 groups: {len(data)}")

    work_items = data[: args.batch_limit] if args.batch_limit else data
    tasks = [
        (idx, item, args.input_path, save_dir, args.model, args.api_key, args.base_url)
        for idx, item in enumerate(work_items)
    ]

    print(f"task_len: {len(tasks)}")
    tasks=tasks[:10]
    with Pool(args.pool_size) as pool:
        all_results = pool.map(summarize_one, tasks)
    # all_results=[]
    # for task in tasks:
    #     all_results.append(summarize_one(task))
    len_input_str_list=[]
    len_output_str_list=[]
    for a in all_results: 
        len_input_str=a['len_input_str']
        len_output_str=a['len_output_str']
        len_input_str_list.append(len_input_str)
        len_output_str_list.append(len_output_str)
    avg_len_input_str=sum(len_input_str_list)/len(len_input_str_list)
    print(f"avg len_input_str: {avg_len_input_str}")
    avg_len_output_str=sum(len_output_str_list)/len(len_output_str_list)
    print(f"avg len_output_str: {avg_len_output_str}")  
    print(f"out/in ratio: {avg_len_output_str/avg_len_input_str}")
    

    print(f"done. total={len(all_results)}")
    print(f"save_dir={save_dir}")


if __name__ == "__main__":
    main()
