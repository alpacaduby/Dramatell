import argparse
import copy
import json
import os
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, Iterable, List, Optional, Tuple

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


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def id_sort_key(v: str) -> Tuple[int, Any]:
    if v.isdigit():
        return (0, int(v))
    return (1, v)


def normalize_key_objects(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def dedup_list(values: Iterable[Any]) -> List[Any]:
    seen: set = set()
    out: List[Any] = []
    for item in values:
        try:
            key = item if isinstance(item, (int, float, str, tuple)) else json.dumps(item, ensure_ascii=False, sort_keys=True)
        except Exception:
            key = str(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    return cleaned


def parse_json(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return payload


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("缂哄皯 API Key锛岃閫氳繃 --api-key 鎻愪緵")
    return OpenAI(api_key=api_key, base_url=base_url)


# def call_llm(model_name: str, question: str, client: OpenAI) -> str:
#     response = client.chat.completions.create(
#         model=model_name,
#         messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
#     )
#     content = response.choices[0].message.content or ""
#     if isinstance(content, list):
#         parts: List[str] = []
#         for item in content:
#             if isinstance(item, dict) and item.get("type") == "text":
#                 parts.append(item.get("text", ""))
#             else:
#                 parts.append(str(item))
#         return "".join(parts)
#     return str(content)


def load_summary_s2_from_dir(input_dir: str) -> Dict[str, Dict[str, Any]]:
    input_dir = get_long_path(input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    result: Dict[str, Dict[str, Any]] = {}
    for name in os.listdir(input_dir):
        if not name.endswith(".json"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem:
            continue

        path = os.path.join(input_dir, name)
        data = load_json(path)
        summary_s2 = data.get("summary_S2", {}) if isinstance(data, dict) else {}
        if not isinstance(summary_s2, dict):
            summary_s2 = {}

        title = summary_s2.get("summary_S2_title", "")
        caption = summary_s2.get("summary_S2_caption", "")
        keywords = summary_s2.get("summary_S2_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        result[stem] = {
            "summary_S2_title": title,
            "summary_S2_caption": caption,
            "summary_S2_keywords": keywords,
            "from_file": path,
        }

    return dict(sorted(result.items(), key=lambda x: id_sort_key(x[0])))


def split_dict_by_length(
    data: Dict[str, Dict[str, Any]],
    chunk_size: int = 30000,
    overlap: int = 0,
) -> List[Dict[str, Dict[str, Any]]]:
    result: List[Dict[str, Dict[str, Any]]] = []
    current_chunk: List[Tuple[str, Dict[str, Any]]] = []
    current_length = 0

    def get_overlap_elements(
        chunk: List[Tuple[str, Dict[str, Any]]],
        max_overlap: int,
    ) -> Tuple[List[Tuple[str, Dict[str, Any]]], int]:
        reversed_chunk = list(reversed(chunk))
        total = 0
        overlap_elements: List[Tuple[str, Dict[str, Any]]] = []
        for item in reversed_chunk:
            item_len = len(str(item[1]))
            if total + item_len > max_overlap:
                break
            overlap_elements.append(item)
            total += item_len
        return list(reversed(overlap_elements)), total

    for key, value in data.items():
        value2 = copy.deepcopy(value)
        if "from_file" in value2:
            value2.pop("from_file")
        item_length = len(str(value2))
        if current_chunk and current_length + item_length > chunk_size:
            result.append(dict(current_chunk))
            overlap_elements, overlap_len = get_overlap_elements(current_chunk, overlap)
            current_chunk = overlap_elements
            current_length = overlap_len

        current_chunk.append((key, value))
        current_length += item_length

    if current_chunk:
        result.append(dict(current_chunk))

    return result


def build_group_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return f"""
杈撳叆鐨勬瘡涓潯鐩幇鍦ㄤ篃鍙兘鍖呭惈 `title` 瀛楁銆傚垎缁勬椂璇峰悓鏃跺弬鑰?`title`銆乣caption`銆乣implicit_info` 鍜?`key_objects`銆?`caption_dict` 涓瘡涓潯鐩彲鑳藉寘鍚?`title` 瀛楁锛屽垎缁勬椂璇峰悓鏃跺弬鑰?`title`銆乣caption`銆乣implicit_info` 鍜?`key_objects`銆?浣犲皢寰楀埌涓€涓?caption 瀛楀吀 `caption_dict`锛屾牸寮忎负 {{"id": {{"title":"...","caption": "...", "implicit_info": "...", "key_objects": [...]}}}}銆?
# 浠诲姟
灏嗚繖浜?caption 鎸変簨浠堕噸鍚堢▼搴﹀垎缁勩€?
# 鍒嗙粍鏍囧噯
1. **姣忎釜 caption 鍙兘鍖呭惈澶氫釜浜嬩欢鐨勬弿杩?*
2. **鍒嗙粍鏉′欢**锛氬鏋滀袱涓?caption 鎻忚堪鐨勪簨浠舵湁 **50% 浠ヤ笂** 閲嶅悎锛堝嵆澶ч儴鍒嗕簨浠剁浉鍚岋紝鍙槸缁嗚妭鎴栨帾杈炰笉鍚岋級锛屽垯鍒嗕负鍚屼竴缁勩€備綘鍙互鐢ㄥ彞鏈殑caption_id锛屼緥濡俒0,1]浣滀负鍒ゆ柇鍙傝€冿紝渚嬪涓や釜caption閮芥湁0杩欎釜缂栧彿锛屼笖鎻忚堪鐨勬椂闂村樊涓嶅锛屽垯鍙互璁や负杩欎袱涓猚aption鍦?鍙蜂簨浠舵湁鎵€閲嶅悎銆?3. **璇箟鍒ゆ柇**锛氬熀浜庤涔夌悊瑙ｅ垽鏂簨浠舵槸鍚﹂噸鍚堬紝鏃犻渶鏄惧紡鎷嗗垎浜嬩欢杈圭晫

# 杈撳嚭瑕佹眰
1. 鍙緭鍑轰弗鏍煎悎娉曠殑 JSON銆?2. 杈撳嚭涓?list锛屽厓绱犱负 caption_id 鐨?list锛屼緥濡?[["0","2"],["1"]]銆?3. 姣忎釜 caption_id 蹇呴』鑷冲皯鍑虹幇鍦ㄤ竴涓垎缁勯噷銆?4. 鍏佽涓€涓?caption_id 鍑虹幇鍦ㄥ涓垎缁勶紙濡傛灉瀹冧笌澶氫釜缁勭殑浜嬩欢閲嶅悎搴﹂兘 > 50%锛夈€?5. 鍏佽鍗曞厓绱犲垎缁勶紙濡傛灉鏌愪釜 caption 涓庡叾浠栨墍鏈?caption 鐨勪簨浠堕噸鍚堝害閮?< 50%锛夈€?6. 鍙緭鍑?JSON锛屼笉瑕佷换浣曞叾瀹冩枃瀛椼€?
# 绀轰緥
杈撳叆:
{{
  "0": {{
    "title":"闆嶆鐧诲熀",
    "caption": "闆嶆鐧诲熀锛岀櫨瀹樻湞璐猴紝鑻忓煿鐩涘璇诲湥鏃╗0]銆?,
    "implicit_info": "鏂板笣鐧诲熀[0]銆?,
    "key_objects": ["榫欐", "鍦ｆ棬"]
  }},
  "1": {{
    "caption": "闆嶆鐧诲熀锛岀櫨瀹樻湞璐猴紝闅嗙澶氬彈灏乕2]銆?,
    "implicit_info": "閲嶇敤閲嶈嚕[2]銆?,
    "key_objects": ["榫欐", "瀹樺嵃"]
  }},
  "2": {{
    "caption": "骞寸竟灏у叧蹇冨崕濡冭繎鍐碉紝鑻忓煿鐩涘洖搴擺3]銆?,
    "implicit_info": "骞寸竟灏ф亙瀹犺€岄獎[3]銆?,
    "key_objects": ["鍗庡鐢诲儚"]
  }}
}}

杈撳嚭:
[["0", "1"], ["1","2"]]

# 寰呭鐞嗘暟鎹?{info_dict}
""".strip()

import json
from typing import Dict, Any

# def build_merge_prompt_thinking(group_info: Dict[str, Dict[str, Any]]) -> str:
#     # 蹇呴』灏嗗叾杞寲涓烘爣鍑嗙殑銆佸甫鏈夊弻寮曞彿鐨?JSON 瀛楃涓叉牸寮?#     group_info_str = json.dumps(group_info, ensure_ascii=False, indent=2)
    
#     return f"""
# 浣犲皢寰楀埌涓€缁?caption 鍙婂叾implicit_info锛屼笉鍚岀殑caption鎴栦笉鍚岀殑闅愬惈淇℃伅涔嬮棿鍙兘鏈夋墍閲嶅悎锛屼緥濡傦紝涓や釜caption澶氭彁鍒颁簡鍚屼竴浠朵簨锛屼笖浠栦滑琛ㄨ堪鐩镐技銆傝鎶婂畠浠?*鏁村悎**鎴愪竴涓洿杩炶疮鐨?caption锛屽苟鏁村悎闅愬惈淇℃伅銆傝姹備繚鐣欐墍鏈夌粏鑺傦紝涓嶉仐婕忎换浣曚俊鎭紝涓嶆柊澧炶緭鍏ヤ腑涓嶅瓨鍦ㄧ殑淇℃伅銆傚叾涓璫aption鐨勬牸寮忎负锛歿{caption_idx:caption}}, implicit_info鐨勬牸寮忎负锛歿{implicit_idx:implicit_info}}
# 銆愭牳蹇冨己鍒惰姹傦細蹇呴』灏嗘墍鏈夊唴瀹瑰悎骞朵负銆愪竴娈佃繛缁€佹棤鍒嗘銆佹棤鎷兼帴銆戠殑鏂囨湰锛岀粷瀵逛笉鑳戒繚鐣欏師杈撳叆鐨勫垎娈电粨鏋勶紒鏁村悎涓嶆槸鎷兼帴锛併€?
# 鏁村悎鐨勬剰鎬濇槸锛氬亣濡俢aption1鎻愬強浜嗕簨浠禔鍜孊锛宑aption2鎻愬強浜嗕簨浠禕鍜孋锛屼笖杩欏嚑涓簨浠剁殑鏃堕棿椤哄簭鏄疉<B<C銆傚垯搴斿綋鏁村悎涓猴細浜嬩欢A銆佷簨浠禕銆佷簨浠禖銆備簨浠禕涓嶈閲嶅浜や唬銆?
# # 鏍稿績鍘熷垯
# 1. **淇濈暀鎵€鏈夌粏鑺?*锛氭瘡涓?caption 鎴?implicit_info 涓彁鍒扮殑缁嗚妭閮藉繀椤讳繚鐣欍€?# 2. **浜掕ˉ鑰岄潪瑕嗙洊**锛氬鏋?caption1 瀵逛簨浠?A 鎻忚堪璇︾粏锛宑aption2 瀵逛簨浠?A 鎻忚堪绠€鐣ヤ絾琛ュ厖浜嗛澶栫粏鑺傦紝
#    鍒欏悎骞舵椂搴斾繚鐣?caption1 鐨勮缁嗘弿杩?+ caption2 鐨勯澶栫粏鑺傦紝涓斿簲褰撴暣鍚堜负涓€鍙ヨ瘽銆俰mplicit_info鍚岀悊銆?# 3. **鍘婚噸浣嗕笉鍒犲噺**锛氬悎骞朵笉鍚屾潵婧愮殑鐩镐技鐨勮涔夋弿杩帮紝渚嬪涓や釜鏂囨湰閮芥彁鍒颁簡浜嬩欢A锛屽垯涓嶈閲嶅璇存槑锛屼絾鏄笉瑕佸垹闄ょ粏鑺傘€?# 4. **褰诲簳鍘婚噸**锛氬畬鍏ㄩ噸澶嶇殑浜嬩欢鎻忚堪鍙繚鐣欎竴娆★紝缁濅笉閲嶅璇存槑銆?# 5. caption鍜宨mplicit_info鐨勫彞瀛愭湯灏惧瓨鍦ㄤ簨浠舵爣璇嗭紝渚嬪[0]锛屽湪鐢熸垚鎬荤粨鏃朵篃蹇呴』鍦ㄧ浉搴旂殑浜嬩欢鎬荤粨澶勪繚鐣欑浉鍚屾爣璇嗐€?# 6. caption鍜宨mplicit_info鐨勫彞瀛愭湯灏惧瓨鍦ㄤ簨浠舵爣璇嗭紝璇ヤ簨浠舵爣璇嗕唬琛ㄦ椂闂村厛鍚庨『搴忥紝浜嬩欢鏍囪瘑瓒婂皬锛屾椂闂磋秺鏃┿€?*鎸夌収璇ユ椂闂存彁绀洪『搴忕敓鎴愪簨浠舵弿杩般€傛墍鏈夊嚭鐜拌緝鏃╃殑浜嬩欢鏀惧墠闈紝杈冩櫄鐨勬斁鍚庨潰銆?*娉ㄦ剰锛屼笉鏄痗aption_idx鎴栬€卛mplicit_idx锛岃繖涓や釜涓嶄唬琛ㄦ椂闂存剰涔夛紝鏄繖涓よ€呭唴瀹逛腑[]涓槸鏁板瓧鎵嶄唬琛ㄦ椂闂达紒鍔″繀鍏堟悶娓呮鏃堕棿鏍囪瘑鍐嶅鐞嗗悗缁换鍔★紒
# 7. 蹇呰鏃讹紝鍙互閫傚綋鎶奿mplicit_info涓殑淇℃伅浣撶幇鍦╟aption涓紝implicit_info淇濈暀鍓╀笅鐨勪俊鎭€傜‘淇濅换浣曢殣鍚俊鎭涔堝湪merged_caption涓涔堝湪merged_implicit_info涓€?# 8. **鍔″繀**妫€鏌ユ槸鍚﹀仛鍒板悎骞朵笉鍚屾潵婧愮殑鐩镐技鐨勮涔夋弿杩帮紝浠ュ強鏄惁鎸夌収鏃堕棿椤哄簭鐢熸垚浜嬩欢鎻忚堪銆?# 9. **鍞竴涓€娈垫枃鏈?*锛歮erged_caption 蹇呴』鏄€愬崟涓€杩炵画娈佃惤銆戯紝绂佹鍒嗘垚澶氭銆佺姝㈢敤鍒嗗彿鎷兼帴鍘熸枃鏈€佺姝繚鐣欏師杈撳叆鐨勭粨鏋勮竟鐣岋紒鐩稿悓浜嬩欢涓€瀹氳鍘婚噸锛屽彧鑳戒繚鐣欐渶瀹屾暣鐨勪竴娆℃弿杩般€?
# # 杈撳嚭瑕佹眰
# 1. **鍏佽杈撳嚭鎬濊€冭繃绋?*锛氫綘鍙互鍦ㄦ寮忚緭鍑哄墠锛屽厛鍐欎笅浣犵殑鍒嗘瀽鍜屾€濊€冭繃绋嬶紙渚嬪鍒嗘瀽浜嬩欢鐨勬椂闂撮『搴忋€佹彁鍙栭噸澶嶄簨浠剁瓑锛夈€?# 2. **鏈€缁堝繀椤昏緭鍑?JSON**锛氭€濊€冪粨鏉熷悗锛?*蹇呴』**杈撳嚭涓€涓弗鏍煎悎娉曠殑 JSON 浠ｇ爜鍧楋紝涓斿繀椤荤敤 ```json 鍜?``` 鍖呰９銆?# 3. JSON 浠ｇ爜鍧楀彧鍖呭惈涓や釜瀛楁锛?#    - "merged_caption"
#    - "merged_implicit_info"
# 4. "merged_caption" 蹇呴』锛?#    - 瑕嗙洊鎵€鏈夎緭鍏?caption 鐨勬牳蹇冧簨浠?#    - 淇濈暀鎵€鏈?caption 鎻愬埌鐨勭粏鑺?#    - 鍙栨渶璇︾粏鐨勬弿杩板苟琛ュ厖鐙湁缁嗚妭
#    - 璇箟閫氶『銆侀€昏緫杩炶疮
# 5. "merged_implicit_info" 蹇呴』锛?#    - 鍖呭惈鍏ㄩ儴闅愬惈淇℃伅
#    - 涓嶈鍒犻櫎浠讳綍缁嗚妭
#    - 璇箟閫氶『鍗冲彲
# 6. 鎵€鏈夌殑瀛楃涓插€间腑濡傛灉鏈夊弻寮曞彿锛屽繀椤昏繘琛岃浆涔夛紙\\"锛夈€?
# # 绀轰緥
# 杈撳叆:
# {{
#   "cap_1": {{
#     "caption": "闆嶆鐧诲熀澶у吀鍦ㄧ传绂佸煄澶拰娈夸妇琛岋紝鏂囨鐧惧畼娌挎眽鐧界帀鐭抽樁鐧绘鏈濊春[0],鐧惧畼涓夊彥棣栬绀糩1]銆?,
#     "implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩璠0]銆?
#   }},
#   "cap_2": {{
#     "caption": "闆嶆鐧诲熀澶у吀涓捐锛岀櫨瀹樿绀糩1]銆傚お鍚庢壘鐨囧笣鍟嗛噺閫夌浜嬪疁[2]銆傜殗鍚庤鍗庡鍗忓姪涓捐閫夌浠紡[5]銆?,
#     "implicit_info": ""
#   }},
#   "cap_3": {{
#     "caption": "闆嶆鐧诲熀澶у吀涓捐[0]锛屾枃姝︾櫨瀹橀綈鑱氱传绂佸煄骞垮満锛岄殕绉戝涓庡勾缇瑰哀骞惰偐鐧婚樁[2]銆?,
#     "implicit_info": "浜屼汉鍦颁綅鏄捐但[2]銆?
#   }}
# }}

# 杈撳嚭:
# 鍙互鍖呭惈鎬濊€冭繃绋嬶紝渚嬪锛?# 1. 鏃堕棿杞村垎鏋愶細[0]鐧诲熀澶у吀鍦ㄥお鍜屾涓捐/鏂板笣鐧诲熀锛沎1]鐧惧畼涓夊彥棣栬绀硷紱[2]闅嗙澶氫笌骞寸竟灏х櫥闃?浜屼汉鍦颁綅鏄捐但/澶悗鍟嗛噺閫夌锛沎5]鐨囧悗璇峰崕濡冨崗鍔╅€夌銆?# 2. 閲嶅浜嬩欢鍘婚噸锛歝ap_1, cap_2, cap_3 閮芥彁鍒颁簡鐧诲熀澶у吀[0]鍜岀櫨瀹樿绀糩1]锛岄渶瑕佸悎骞剁粏鑺傘€?# 3. 鏋勫缓杩炵画娈佃惤锛氭寜鏃堕棿 0 -> 1 -> 2 -> 5 缁勫悎銆?# 浠ュ強json锛?# ```json
# {{
#   "merged_caption": "闆嶆鐧诲熀澶у吀鍦ㄧ传绂佸煄澶拰娈夸妇琛岋紝鏂囨鐧惧畼榻愯仛绱鍩庡箍鍦猴紝娌挎眽鐧界帀鐭抽樁鐧绘鏈濊春[0]锛岀櫨瀹樹笁鍙╅琛岀ぜ[1]锛岄殕绉戝涓庡勾缇瑰哀骞惰偐鐧婚樁[2]銆傚お鍚庢壘鐨囧笣鍟嗛噺閫夌浜嬪疁[2], 鐨囧悗璇峰崕濡冨崗鍔╀妇琛岄€夌浠紡[5]銆?,
#   "merged_implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩璠0]锛屽吀绀煎簞涓ヨ們绌嗭紝闅嗙澶氫笌骞寸竟灏т簩浜哄湴浣嶆樉璧玔2]銆傜殗鍚庡笇鏈涘€熷姪骞村鐨勮储鍔涘姙鍏哥ぜ锛屽噺杞诲浗搴撳帇鍔沎5]銆?
# }}
# 娉ㄦ剰锛歮erged_caption缁濆涓嶈兘鍐欐垚鎷兼帴褰㈠紡锛屼竴瀹氳鍋氬埌鎸夋椂闂撮『搴忔帓鍒楀拰褰诲簳鍘婚噸锛侊紒
# 寰呭鐞嗘暟鎹?# {group_info_str}
# """.strip()


import json
from typing import Dict, Any

def build_merge_prompt(group_info: Dict[str, Dict[str, Any]]) -> str:
    # 銆愪慨澶?銆戝繀椤诲皢鍏惰浆鍖栦负鏍囧噯鐨勩€佸甫鏈夊弻寮曞彿鐨?JSON 瀛楃涓叉牸寮?    group_info_str = json.dumps(group_info, ensure_ascii=False, indent=2)
    
    return f"""
浣犲皢寰楀埌涓€缁?caption 鍙婂叾implicit_info锛屼笉鍚岀殑caption鎴栦笉鍚岀殑闅愬惈淇℃伅涔嬮棿鍙兘鏈夋墍閲嶅悎锛屼緥濡傦紝涓や釜caption澶氭彁鍒颁簡鍚屼竴浠朵簨锛屼笖浠栦滑琛ㄨ堪鐩镐技銆傝鎶婂畠浠?*鏁村悎**鎴愪竴涓洿杩炶疮鐨?caption锛屽苟鏁村悎闅愬惈淇℃伅銆傝姹備繚鐣欐墍鏈夌粏鑺傦紝涓嶉仐婕忎换浣曚俊鎭紝涓嶆柊澧炶緭鍏ヤ腑涓嶅瓨鍦ㄧ殑淇℃伅銆傚叾涓璫aption鐨勬牸寮忎负锛歿{caption_idx:caption}}, implicit_info鐨勬牸寮忎负锛歿{implicit_idx:implicit_info}}
銆愭牳蹇冨己鍒惰姹傦細蹇呴』灏嗘墍鏈夊唴瀹瑰悎骞朵负銆愪竴娈佃繛缁€佹棤鍒嗘銆佹棤鎷兼帴銆戠殑鏂囨湰锛岀粷瀵逛笉鑳戒繚鐣欏師杈撳叆鐨勫垎娈电粨鏋勶紒鏁村悎涓嶆槸鎷兼帴锛併€?
鏁村悎鐨勬剰鎬濇槸锛氬姞鍏aption1鎻愬強浜嗕簨浠禔鍜孊锛宑aption2鎻愬強浜嗕簨浠禕鍜孋锛屼笖杩欏嚑涓簨浠剁殑鏃堕棿椤哄簭鏄疉<B<C銆傚垯搴斿綋鏁村悎涓猴細浜嬩欢A銆佷簨浠禕銆佷簨浠禖銆備簨浠禕涓嶈閲嶅浜や唬銆?
# 鏍稿績鍘熷垯
1. **淇濈暀鎵€鏈夌粏鑺?*锛氭瘡涓?caption 鎴?implicit_info 涓彁鍒扮殑缁嗚妭閮藉繀椤讳繚鐣欍€?2. **浜掕ˉ鑰岄潪瑕嗙洊**锛氬鏋?caption1 瀵逛簨浠?A 鎻忚堪璇︾粏锛宑aption2 瀵逛簨浠?A 鎻忚堪绠€鐣ヤ絾琛ュ厖浜嗛澶栫粏鑺傦紝
   鍒欏悎骞舵椂搴斾繚鐣?caption1 鐨勮缁嗘弿杩?+ caption2 鐨勯澶栫粏鑺傦紝涓斿簲褰撴暣鍚堜负涓€鍙ヨ瘽銆俰mplicit_info鍚岀悊銆?3. **鍘婚噸浣嗕笉鍒犲噺**锛氬悎骞朵笉鍚屾潵婧愮殑鐩镐技鐨勮涔夋弿杩帮紝渚嬪涓や釜鏂囨湰閮芥彁鍒颁簡浜嬩欢A锛屽垯涓嶈閲嶅璇存槑锛屼絾鏄笉瑕佸垹闄ょ粏鑺傘€?4. **褰诲簳鍘婚噸**锛氬畬鍏ㄩ噸澶嶇殑浜嬩欢鎻忚堪鍙繚鐣欎竴娆★紝缁濅笉閲嶅璇存槑銆?5. caption鍜宨mplicit_info鐨勫彞瀛愭湯灏惧瓨鍦ㄤ簨浠舵爣璇嗭紝渚嬪[0]锛屽湪鐢熸垚鎬荤粨鏃朵篃蹇呴』鍦ㄧ浉搴旂殑浜嬩欢鎬荤粨澶勪繚鐣欑浉鍚屾爣璇嗐€?6. caption鍜宨mplicit_info鐨勫彞瀛愭湯灏惧瓨鍦ㄤ簨浠舵爣璇嗭紝璇ヤ簨浠舵爣璇嗕唬琛ㄦ椂闂村厛鍚庨『搴忥紝浜嬩欢鏍囪瘑瓒婂皬锛屾椂闂磋秺鏃┿€?*鎸夌収璇ユ椂闂存彁绀洪『搴忕敓鎴愪簨浠舵弿杩般€傛墍鏈夊嚭鐜拌緝鏃╃殑浜嬩欢鏀惧墠闈紝杈冩櫄鐨勬斁鍚庨潰銆?*娉ㄦ剰锛屼笉鏄痗aption_idx鎴栬€卛mplicit_idx锛岃繖涓や釜涓嶄唬琛ㄦ椂闂存剰涔夛紝鏄繖涓よ€呭唴瀹逛腑[]涓槸鏁板瓧鎵嶄唬琛ㄦ椂闂达紒鍔″繀鍏堟悶娓呮鏃堕棿鏍囪瘑鍐嶅鐞嗗悗缁换鍔★紒
7. 蹇呰鏃讹紝鍙互閫傚綋鎶奿mplicit_info涓殑淇℃伅浣撶幇鍦╟aption涓紝implicit_info淇濈暀鍓╀笅鐨勪俊鎭€傜‘淇濅换浣曢殣鍚俊鎭涔堝湪merged_caption涓涔堝湪merged_implicit_info涓€?8. **鍔″繀**妫€鏌ユ槸鍚﹀仛鍒板悎骞朵笉鍚屾潵婧愮殑鐩镐技鐨勮涔夋弿杩帮紝浠ュ強鏄惁鎸夌収鏃堕棿椤哄簭鐢熸垚浜嬩欢鎻忚堪銆?9. **鍞竴涓€娈垫枃鏈?*锛歮erged_caption 蹇呴』鏄€愬崟涓€杩炵画娈佃惤銆戯紝绂佹鍒嗘垚澶氭銆佺姝㈢敤鍒嗗彿鎷兼帴鍘熸枃鏈€佺姝繚鐣欏師杈撳叆鐨勭粨鏋勮竟鐣岋紒鐩稿悓浜嬩欢涓€瀹氳鍘婚噸锛屽彧鑳戒繚鐣欐渶瀹屾暣鐨勪竴娆℃弿杩般€傘€愪慨澶?锛氳ˉ鍏ㄤ簡鎴柇鐨勫彞瀛愩€?
# 杈撳叆鏍煎紡
{{"id": {{"caption": "...", "implicit_info": "..."}}}}

# 杈撳嚭瑕佹眰
1. 鍙緭鍑轰弗鏍煎悎娉曠殑 JSON銆傜粷瀵逛笉瑕佽緭鍑?Markdown 鏍煎紡鐨勪唬鐮佸潡鏍囪锛堝 ```json 鍜?```锛夛紝鐩存帴杈撳嚭 JSON 鏂囨湰鏈韩锛併€愪慨澶?锛氱姝㈣緭鍑篗arkdown浠ｇ爜鍧椼€?2. JSON 鍙寘鍚袱涓瓧娈碉細
   - "merged_caption"
   - "merged_implicit_info"
3. "merged_caption" 蹇呴』锛?   - 瑕嗙洊鎵€鏈夎緭鍏?caption 鐨勬牳蹇冧簨浠?   - **淇濈暀鎵€鏈?caption 鎻愬埌鐨勭粏鑺?*锛屽嵆浣挎煇浜涚粏鑺傚湪澶氫釜 caption 涓噸澶嶅嚭鐜?   - 褰撳涓?caption 鎻忚堪鍚屼竴浜嬩欢鏃讹紝鍙栨渶璇︾粏鐨勬弿杩帮紝骞惰ˉ鍏呭叾浠?caption 涓嫭鏈夌殑缁嗚妭
   - 璇箟閫氶『銆侀€昏緫杩炶疮
4. "merged_implicit_info" 蹇呴』锛?   - 鍖呭惈鍏ㄩ儴闅愬惈淇℃伅
   - 涓嶈鍒犻櫎浠讳綍缁嗚妭
   - 璇箟閫氶『鍗冲彲
5. 鎵€鏈夌殑瀛楃涓插€间腑濡傛灉鏈夊弻寮曞彿锛屽繀椤昏繘琛岃浆涔夛紙\\"锛夈€傘€愪慨澶?锛氶槻姝㈠唴閮ㄥ紩鍙风牬鍧廕SON銆?
# 绀轰緥
杈撳叆:
{{
  "cap_1": {{
    "caption": "闆嶆鐧诲熀澶у吀鍦ㄧ传绂佸煄澶拰娈夸妇琛岋紝鏂囨鐧惧畼娌挎眽鐧界帀鐭抽樁鐧绘鏈濊春[0],鐧惧畼涓夊彥棣栬绀糩1]銆?,
    "implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩璠0]銆?
  }},
  "cap_2": {{
    "caption": "闆嶆鐧诲熀澶у吀涓捐锛岀櫨瀹樿绀糩1]銆傚お鍚庢壘鐨囧笣鍟嗛噺閫夌浜嬪疁[2]銆傜殗鍚庤鍗庡鍗忓姪涓捐閫夌浠紡[5]銆?,
    "implicit_info": ""
  }},
  "cap_3": {{
    "caption": "闆嶆鐧诲熀澶у吀涓捐[0]锛屾枃姝︾櫨瀹橀綈鑱氱传绂佸煄骞垮満锛岄殕绉戝涓庡勾缇瑰哀骞惰偐鐧婚樁[2]銆?,
    "implicit_info": "浜屼汉鍦颁綅鏄捐但[2]銆?
  }}
}}

杈撳嚭:
{{
  "merged_caption": "闆嶆鐧诲熀澶у吀鍦ㄧ传绂佸煄澶拰娈夸妇琛岋紝鏂囨鐧惧畼榻愯仛绱鍩庡箍鍦猴紝娌挎眽鐧界帀鐭抽樁鐧绘鏈濊春[0]锛岀櫨瀹樹笁鍙╅琛岀ぜ[1]锛岄殕绉戝涓庡勾缇瑰哀骞惰偐鐧婚樁[2]銆傚お鍚庢壘鐨囧笣鍟嗛噺閫夌浜嬪疁[2], 鐨囧悗璇峰崕濡冨崗鍔╀妇琛岄€夌浠紡[5]銆?,
  "merged_implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩璠0]锛屽吀绀煎簞涓ヨ們绌嗭紝闅嗙澶氫笌骞寸竟灏т簩浜哄湴浣嶆樉璧玔2]銆傜殗鍚庡笇鏈涘€熷姪骞村鐨勮储鍔涘姙鍏哥ぜ锛屽噺杞诲浗搴撳帇鍔沎5]銆?
}}

娉ㄦ剰锛歮erged_caption**缁濆涓嶈兘**鍐欐垚锛氶泹姝ｇ櫥鍩哄ぇ鍏稿湪绱鍩庡お鍜屾涓捐锛屾枃姝︾櫨瀹樻部姹夌櫧鐜夌煶闃剁櫥娈挎湞璐篬0],鐧惧畼涓夊彥棣栬绀糩1]銆傞泹姝ｇ櫥鍩哄ぇ鍏镐妇琛岋紝鐧惧畼琛岀ぜ[1]銆傚お鍚庢壘鐨囧笣鍟嗛噺閫夌浜嬪疁[2]銆傜殗鍚庤鍗庡鍗忓姪涓捐閫夌浠紡[5]銆傞泹姝ｇ櫥鍩哄ぇ鍏稿湪绱鍩庡お鍜屾涓捐[0]锛屾枃姝︾櫨瀹橀綈鑱氱传绂佸煄骞垮満锛岄殕绉戝涓庡勾缇瑰哀骞惰偐鐧婚樁[2]銆備竴瀹氳鍋氬埌鎸夋椂闂撮『搴忔帓鍒楀拰鍘婚噸锛侊紒

# 寰呭鐞嗘暟鎹?{group_info_str}
""".strip()






def normalize_group_output(parsed: Any, id_list: List[str]) -> List[List[str]]:
    id_set = set(id_list)
    groups: List[List[str]] = []

    if isinstance(parsed, list):
        for g in parsed:
            if isinstance(g, list):
                ids = [str(x).strip() for x in g if str(x).strip()]
            else:
                ids = [str(g).strip()] if str(g).strip() else []
            ids = [i for i in ids if i in id_set]
            if ids:
                groups.append(sorted(set(ids), key=id_sort_key))

    present = set()
    for g in groups:
        present.update(g)
    for missing in id_list:
        if missing not in present:
            groups.append([missing])

    seen = set()
    dedup: List[List[str]] = []
    for g in groups:
        t = tuple(g)
        if t in seen:
            continue
        seen.add(t)
        dedup.append(g)
    return dedup


def build_group_prompt_input(batch: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    prompt_input: Dict[str, Dict[str, Any]] = {}
    for sid, item in batch.items():
        keywords = item.get("summary_S2_keywords", {}) or {}
        if not isinstance(keywords, dict):
            keywords = {}
        prompt_input[sid] = {
            "title": item.get("summary_S2_title", ""),
            "caption": item.get("summary_S2_caption", ""),
            "implicit_info": keywords.get("implicit_info", ""),
            "key_objects": normalize_key_objects(keywords.get("key_objects", [])),
        }
    return prompt_input


def process_group_chunk(task: Tuple[Any, ...], client: OpenAI) -> Dict[str, Any]:
    chunk_index, chunk_info, model, save_path = task
    
    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt_input = build_group_prompt_input(chunk_info)
    prompt = build_group_prompt(prompt_input)

    raw_output: Optional[str] = None
    parsed_output: Any = None
    final_groups: List[List[str]] = []
    error: Optional[str] = None

    try:
        raw_output = call_llm( client,model, prompt,)
        parsed_output = parse_json(raw_output)
        id_list = sorted(prompt_input.keys(), key=id_sort_key)
        final_groups = normalize_group_output(parsed_output, id_list)
    except Exception as exc:
        error = str(exc)
        if raw_output is None:
            raw_output = ""
        parsed_output = raw_output
        id_list = sorted(prompt_input.keys(), key=id_sort_key)
        final_groups = [[i] for i in id_list]

    out = {
        "chunk_index": chunk_index,
        "chunk_caption_ids": sorted(prompt_input.keys(), key=id_sort_key),
        "groups_raw": parsed_output,
        "groups_final": final_groups,
        "step4_step4_group_info": {
            "prompt": prompt,
            "prompt_input": prompt_input,
            "model": model,
        },
        "raw_model_output": raw_output,
        "error": error,
    }
    dump_json(save_path, out)
    return out


def process_merge_group(task: Tuple[Any, ...], client: OpenAI) -> Dict[str, Any]:
    (
        group_index,
        chunk_index,
        group_ids,
        all_info,
        model,
        save_path,
    ) = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    group_ids_sorted = sorted(set(group_ids), key=id_sort_key)
    group_info_for_prompt: Dict[str, Dict[str, Any]] = {}
    from_title: Dict[str, Any] = {}
    from_caption: Dict[str, Any] = {}
    from_keywords: Dict[str, Any] = {}
    from_file: Dict[str, Any] = {}
    all_key_objects: List[Any] = []

    for sid in group_ids_sorted:
        item = all_info.get(sid, {})
        title = item.get("summary_S2_title", "")
        caption = item.get("summary_S2_caption", "")
        keywords = item.get("summary_S2_keywords", {}) or {}
        if not isinstance(keywords, dict):
            keywords = {}
        implicit_info = keywords.get("implicit_info", "")
        key_objects = normalize_key_objects(keywords.get("key_objects", []))
        all_key_objects.extend(key_objects)

        group_info_for_prompt[sid] = {
            "title": title,
            "caption": caption,
            "implicit_info": implicit_info,
        }
        from_title[sid] = title
        from_caption[sid] = caption
        from_keywords[sid] = keywords
        from_file[sid] = item.get("from_file", "")

    merged_title = ""
    merged_caption = ""
    merged_implicit = ""
    raw_output: Optional[str] = None
    parsed_output: Any = None
    error: Optional[str] = None

    if len(group_ids_sorted) == 1:
        prompt = ""
        only_id = group_ids_sorted[0]
        merged_title = from_title.get(only_id, "")
        merged_caption = from_caption.get(only_id, "")
        merged_implicit = (from_keywords.get(only_id, {}) or {}).get("implicit_info", "")
    else:
        prompt = build_merge_prompt(group_info_for_prompt)
        print(f'prompt len: {len(prompt)}')
        try:
            raw_output = call_llm( client,model, prompt,)
            parsed_output = parse_json(raw_output)
            if isinstance(parsed_output, dict):
                merged_title = parsed_output.get("merged_title", "") or ""
                merged_caption = parsed_output.get("merged_caption", "") or ""
                merged_implicit = parsed_output.get("merged_implicit_info", "") or ""
            else:
                merged_title = ""
                merged_caption = raw_output
                merged_implicit = raw_output
        except Exception as exc:
            error = str(exc)
            if raw_output is None:
                raw_output = ""
            parsed_output = raw_output
            merged_title = ""
            merged_caption = ""
            merged_implicit = ""

    # if not merged_caption:
    #     merged_caption = "锛?.join([from_caption.get(sid, "") for sid in group_ids_sorted if from_caption.get(sid, "")])
    # if not merged_implicit:
    #     merged_implicit = "锛?.join(
    #         [
    #             (from_keywords.get(sid, {}) or {}).get("implicit_info", "")
    #             for sid in group_ids_sorted
    #             if (from_keywords.get(sid, {}) or {}).get("implicit_info", "")
    #         ]
    #     )

    merged_keywords = {
        "implicit_info": merged_implicit,
        "key_objects": dedup_list(all_key_objects),
    }

    out = {
        "merged_summary_S2": {
            "summary_S2_title": merged_title,
            "summary_S2_caption": merged_caption,
            "summary_S2_keywords": merged_keywords,
            "from_summary_S2_id_list": group_ids_sorted,
            "from_summary_S2_title": from_title,
            "from_summary_S2_caption": from_caption,
            "from_summary_S2_keywords": from_keywords,
            "from_summary_S2_file": from_file,
        },
        "step4_step4_merge_info": {
            "group_index": group_index,
            "chunk_index": chunk_index,
            "group_ids": group_ids_sorted,
            "prompt_full": prompt,
            "prompt_input": group_info_for_prompt,
            "model": model,
        },
        "raw_model_output": raw_output,
        "parsed_model_output": parsed_output,
        "error": error,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step4: 鍚堝苟璇箟閲嶅鐨?summary_S2 caption")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_summary_tmp\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v4\gemini-3.1-pro-preview",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary3",
    )
    parser.add_argument("--chunk-size", type=int, default=30000)
    parser.add_argument("--overlap", type=int, default=0)
    # parser.add_argument("--group-model", type=str, default="gemini-3.1-pro-preview")
    # parser.add_argument("--merge-model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--group-model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--merge-model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        # default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    summary_s2_all = load_summary_s2_from_dir(args.input_dir)
    print(f"num summary_S2: {len(summary_s2_all)}")
    if not summary_s2_all:
        raise ValueError("鏈湪 input-dir 涓壘鍒板彲鐢ㄧ殑 *.json summary_S2 鏂囦欢")

    batches = split_dict_by_length(summary_s2_all, chunk_size=args.chunk_size, overlap=args.overlap)
    print(f"total_batches: {len(batches)}")

    group_root = os.path.join(
        args.save_dir,
        f"step1_chunk_size_{args.chunk_size}_overlap_{args.overlap}",
        "group",
        args.group_model,
    )
    merge_root = os.path.join(
        args.save_dir,
        f"step1_chunk_size_{args.chunk_size}_overlap_{args.overlap}",
        "merge",
        args.merge_model,
    )
    group_root=get_long_path(group_root)
    merge_root=get_long_path(merge_root)
    os.makedirs(group_root, exist_ok=True)
    os.makedirs(merge_root, exist_ok=True)

    group_tasks: List[Tuple[Any, ...]] = []
    group_outputs: List[Dict[str, Any]] = []

    if args.batch_limit is not None:
        batches = batches[: args.batch_limit]
    for i, batch in enumerate(batches):
        save_path = os.path.join(group_root, f"chunk_{i}.json")
        if os.path.exists(save_path):
            group_outputs.append(load_json(save_path))
            continue
        group_tasks.append((i, batch, args.group_model, save_path))

    if group_tasks:
        worker = partial(process_group_chunk, client=client)
        with Pool(args.pool_size) as pool:
            group_outputs.extend(pool.map(worker, group_tasks))
        # for group_task in group_tasks:
        #     group_outputs.append(process_group_chunk(group_task, client=client))

    group_outputs = sorted(group_outputs, key=lambda x: x.get("chunk_index", 10**9))

    merge_tasks: List[Tuple[Any, ...]] = []
    global_group_index = 0
    for group_data in group_outputs:
        chunk_index = group_data.get("chunk_index", -1)
        for ids in group_data.get("groups_final", []) or []:
            save_path = os.path.join(merge_root, f"group_{global_group_index}.json")
            merge_tasks.append(
                (global_group_index, chunk_index, ids, summary_s2_all, args.merge_model, save_path)
            )
            global_group_index += 1

    merge_results: List[Dict[str, Any]] = []
    if merge_tasks:
        merge_worker = partial(process_merge_group, client=client)
        with Pool(args.pool_size) as pool:
            merge_results = pool.map(merge_worker, merge_tasks)
        # for merge_task in merge_tasks:
        #     merge_results.append(process_merge_group(merge_task, client=client))

    # merged_all_path = os.path.join(merge_root, "merged_summary_S2_all.json")
    # dump_json(merged_all_path, merge_results)
    print(f"done. merged_groups={len(merge_results)}")
    print(f"group_dir={group_root}")
    print(f"merge_dir={merge_root}")


if __name__ == "__main__":
    main()
