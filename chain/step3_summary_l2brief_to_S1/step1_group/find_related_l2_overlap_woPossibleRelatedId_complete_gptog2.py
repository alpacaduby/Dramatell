import argparse
import copy
import json
import os
import re
from collections import defaultdict
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, Iterable, List, Optional, Tuple

from openai import OpenAI
from typing import Dict, Any
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆? # 鍏抽敭淇敼锛氬崟澶ф嫭鍙封啋鍙屽ぇ鎷彿
- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鐩磋鎻忚堪銆?  - `implicit_info`: 璇ョ墖娈靛彲鑳介殣鍚殑淇℃伅銆?  - `key_objects`: 璇ョ墖娈典腑鐨勫叧閿璞★紙鍙兘涓嶅叏锛夈€?  - `event_correlations`: 璇ヨ棰戠墖娈典笌鍏朵粬瑙嗛鐗囨鐨?*鍙兘**瀛樺湪鐨勫叧鑱旓紙涓嶄竴瀹氬噯纭級銆?# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛岀悊瑙ｆ墍鏈夎棰戠墖娈典箣闂寸殑鍐呭湪鑱旂郴銆?2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨勯€昏緫浜嬩欢銆?3.  鍑嗙‘鍒楀嚭鏋勬垚姣忎釜浜嬩欢鐨勬墍鏈夌墖娈垫爣璇嗭紙`idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?4.  涓烘瘡涓簨浠舵挵鍐欎竴涓€荤粨 (`summary_brief`),瀛楁暟澶х害涓?40*璇ヤ簨浠剁殑鐗囨鏁?瀛椼€備緥濡傦紝璇ヤ簨浠朵腑鍖呭惈5涓墖娈碉紝鍒欐€诲瓧鏁扮害涓?00瀛椼€傛€荤粨鐨勯噸鐐规斁鍦ㄥ墽鎯呬氦浠ｄ笂锛岃浣撶幇鎵€鏈夌殑鏍稿績鎯呰妭锛岄€傚綋鍖呭惈缁嗚妭锛屽苟涓斿簲褰撳寘鍚竴浜涘叧浜庨殣鍚俊鎭殑鎻忚堪銆傛€荤粨涓渶濂借兘浣撶幇鍝彞璇濈敱鍝鍓ф儏鐢熸垚锛堟爣娉↖D锛夈€?5.  灏藉彲鑳藉鐨勫垪鍑哄鏍风殑鐗囨搴忓彿闆嗗悎銆備緥濡傦紝涓€涓簨浠秈dx鍙互浠庡睘浜庡涓泦鍚堛€?6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{a0:A蹇冩儏涓嶅ソ, a1:A鍦ㄨ彍甯傚満涔拌彍, a2:A鍜岃彍甯傚満鎽婁富鍚垫灦, a3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[a0,a1,a2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负a0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?
# 鍒嗙粍涓庢弿杩拌鍒?鍦ㄦ墽琛屼换鍔℃椂锛岃涓ユ牸閬靛惊浠ヤ笅瑙勫垯锛?1.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, `key_objects`, `event_correlations` 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€備緥濡傦紝`event_correlations` 涓彁鍒扮殑鍥犳灉鍏崇郴鏄瀯寤轰簨浠堕摼鏉＄殑鏍稿績渚濇嵁銆?2.  **璇嗗埆澶氱淮搴︾殑浜嬩欢鍏宠仈**锛氫负浜嗗噯纭湴鍒嗙粍锛屼綘蹇呴』璇嗗埆骞剁悊瑙ｇ墖娈典箣闂寸殑澶氱閫昏緫鍏宠仈銆備竴涓畬鏁寸殑浜嬩欢鍙兘鏄敱浠ヤ笅涓€绉嶆垨澶氱鍏崇郴鏋勬垚鐨勶細
    *   **鍥犳灉鍏崇郴 (Cause-and-Effect)**
    *   **鐩殑/浠诲姟鍏崇郴 (Goal-Oriented)**
    *   **鏃剁┖杩炵画鎬?(Spatio-temporal Continuity)**
    *   **浜虹墿鏁呬簨绾?(Character Arc)**
    *   **鐗╀綋杩借釜 (Object-based Coherence)**
    *   **骞跺垪/瀵规瘮鍏崇郴 (Parallel/Contrast)**
3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?*
4.  **ID寮哄埗鏍￠獙瑙勫垯**锛?    *   浠呬娇鐢╜info_dict`涓?*鐪熷疄瀛樺湪鐨勫瓧绗︿覆idx**锛屼弗绂佺敓鎴愪换浣曡緭鍏ヤ腑娌℃湁鐨勬爣璇嗐€?    *   绂佹灏嗗瓧绗︿覆idx杞崲涓烘暟瀛椼€佺畝鍐欍€佹浛鎹㈠瓧绗︼紝蹇呴』瀹屽叏鍘熸牱澶嶅埗銆?
# 杈撳嚭鏍煎紡瑕佹眰
1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅涓や釜閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆?3.  **鏍煎紡绀轰緥**锛?    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊鍦ㄨ溅涓?}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "summary_brief": "A鍜孊涓€鍚屼箻杞︼紝寮€杞﹀墠寰€鍏洯锛屼簩浜哄悓琛岀殑琛岀▼杩炶疮灞曞紑"}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?
鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?{info_dict}
""".strip()


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    """鍒濆鍖?LLM 瀹㈡埛绔€?""
    if not api_key:
        raise ValueError("缂哄皯 API Key銆傝閫氳繃 --api_key 鎴栫幆澧冨彉閲?OPENAI_API_KEY 鎻愪緵銆?)
    return OpenAI(api_key=api_key, base_url=base_url)


def get_prompt(info_dict: Dict[int, Dict[str, Any]]) -> str:
    """鏋勯€犵粰妯″瀷鐨勬彁绀鸿瘝銆?""
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


def extract_json_payload(text: str, prefer_list: bool = True) -> str:
    """
    浠庢ā鍨嬭繑鍥炴枃鏈腑灏介噺鎻愬彇 JSON 涓讳綋銆?
    鍘熻剼鏈洿鎺ュ垹鎹㈣銆佸垹鍙嶅紩鍙枫€佹寜 `[`/`]` 鎴?`{`/`}` 绮楁毚鎴柇锛?    寰堝鏄撴妸姝ｅ父鍐呭鍓潖銆傝繖閲屾敼鎴愶細
    1. 鍘绘帀 markdown 浠ｇ爜鍧楀寘瑁癸紱
    2. 浼樺厛鎶藉彇鏈€澶栧眰鍒楄〃锛?    3. 澶辫触鏃跺啀閫€鍥炴娊鍙栨渶澶栧眰瀵硅薄銆?    """
    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()

    search_order = [("[", "]"), ("{", "}")]
    if not prefer_list:
        search_order.reverse()

    for left, right in search_order:
        start = cleaned.find(left)
        end = cleaned.rfind(right)
        if start != -1 and end != -1 and end >= start:
            return cleaned[start : end + 1]
    return cleaned


# def call_llm(model_name: str, question: str, client: OpenAI) -> str:
#     """璋冪敤妯″瀷骞惰繑鍥炵粡杩囧熀纭€娓呮礂鍚庣殑鏂囨湰銆?""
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
#         content = "".join(parts)
#     return extract_json_payload(str(content), prefer_list=True)


def check_caption_len(save_l2_info_list: Dict[int, Any], key_int_id_value_l2_id_dict: Dict[int, str]) -> None:
    """杈呭姪鎵撳嵃姣忔潯鏁版嵁鐨勫瓧绗﹂暱搴︺€備繚鐣欏師鑴氭湰璋冭瘯鑳藉姏銆?""
    for cnt, cap in save_l2_info_list.items():
        idx = key_int_id_value_l2_id_dict[cnt]
        print(f"idx:len(caption)   {cnt},{idx}:{len(str(cap))}")
    print("len_total:", len(str(save_l2_info_list)))



def split_dict_v3(
    data: Dict[str, Dict[str, Any]],
    chunk_num: int
) -> List[Dict[str, Dict[str, Any]]]:
    """
    鎸夋寚瀹氬厓绱犱釜鏁板垎鍓插瓧鍏搞€?    
    Args:
        data: 瑕佸垎鍓茬殑瀛楀吀
        chunk_num: 姣忎釜鍧椾腑鍖呭惈鐨勫厓绱犱釜鏁?        
    Returns:
        鍖呭惈鍒嗗壊鍚庡瓧鍏哥殑鍒楄〃
        
    Example:
        濡傛灉 data={'a': ..., 'b': ..., 'c': ..., 'd': ..., 'e': ...}锛宑hunk_num=2锛?        鍒欒緭鍑轰负 [{'a': ..., 'b': ...}, {'c': ..., 'd': ...}, {'e': ...}]
    """
    if chunk_num <= 0:
        raise ValueError("chunk_num must be greater than 0")
    
    items = list(data.items())
    total_items = len(items)
    
    if chunk_num >= total_items:
        # 濡傛灉姣忓潡鐨勫厓绱犳暟澶т簬绛変簬鎬诲厓绱犳暟锛屾暣涓瓧鍏镐綔涓轰竴鍧楄繑鍥?        return [dict(items)]
    
    result: List[Dict[str, Dict[str, Any]]] = []
    
    # 鎸夌収姣忓潡chunk_num涓厓绱犺繘琛屽垎鍓?    for i in range(0, total_items, chunk_num):
        chunk_items = items[i:i + chunk_num]
        chunk_dict = dict(chunk_items)
        result.append(chunk_dict)
    
    return result

def split_dict_v2(
    data: Dict[int, Dict[str, Any]],
    chunk_size: int = 10000,
    overlap: int = 0,
) -> List[Dict[int, Dict[str, Any]]]:
    """
    鎸夊瓧绗﹂暱搴︽媶鍒嗗瓧鍏革紝骞跺湪鐩搁偦鍧椾箣闂翠繚鐣欏熬閮ㄩ噸鍙犲唴瀹广€?
    杩欓噷涓嶅啀渚濊禆 `key_int_id_value_l2_id_dict`锛屽洜涓哄師閫昏緫鐢ㄥ悓涓€浠芥槧灏勫仛
    `!=` 鍒ゆ柇瀹為檯涓婃病鏈変换浣曟湁鏁堜俊鎭紝灞炰簬浼潯浠讹紝瀹规槗璁╀汉璇В銆?    """
    result: List[Dict[int, Dict[str, Any]]] = []
    current_chunk: List[Tuple[int, Dict[str, Any]]] = []
    current_length = 0

    def get_overlap_elements(
        chunk: List[Tuple[int, Dict[str, Any]]],
        max_overlap: int,
    ) -> Tuple[List[Tuple[int, Dict[str, Any]]], int]:
        reversed_chunk = list(reversed(chunk))
        total = 0
        overlap_elements: List[Tuple[int, Dict[str, Any]]] = []
        for item in reversed_chunk:
            item_len = len(str(item[1]))
            if total + item_len > max_overlap:
                break
            overlap_elements.append(item)
            total += item_len
        return list(reversed(overlap_elements)), total

    for key, value in data.items():
        item_length = len(str(value))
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


def merge_similar_lists(input_list: List[List[int]], threshold: float = 0.5) -> List[List[int]]:
    """
    鎸?Jaccard 鐩镐技搴﹀悎骞剁浉杩戝垎缁勩€?
    鍘熻剼鏈繑鍥炵粨鏋勯噷杩樺甫鏈?source_dict锛屼絾鍚庣画瀹屽叏娌＄敤鍒般€?    杩欓噷鐩存帴杩斿洖鍚堝苟鍚庣殑 id 鍒楄〃锛屽噺灏戞棤鏁堝鏉傚害銆?    """
    merged_groups: List[set] = []
    for target_list in input_list:
        target_set = set(target_list)
        if not target_set:
            continue

        merged = False
        for idx, existing in enumerate(merged_groups):
            union = existing | target_set
            if not union:
                continue
            similarity = len(existing & target_set) / len(union)
            if similarity > threshold:
                merged_groups[idx] = union
                merged = True
                break

        if not merged:
            merged_groups.append(set(target_set))

    return [sorted(group) for group in merged_groups]


def merge_smaller_group(groups: List[List[int]]) -> List[List[int]]:
    """绉婚櫎瀹屽叏琚叾浠栫粍鍖呭惈鐨勫瓙闆嗙粍銆?""
    merged_groups: List[List[int]] = []
    group_sets = [set(group) for group in groups]
    for i, current_ids in enumerate(group_sets):
        is_subset = False
        for j, other_ids in enumerate(group_sets):
            if i == j:
                continue
            if current_ids.issubset(other_ids):
                is_subset = True
                break
        if not is_subset:
            merged_groups.append(sorted(current_ids))
    return merged_groups


def load_json(path: str) -> Any:
    """缁熶竴鐨?JSON 璇诲彇鍑芥暟銆?""
    with open(path, "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    """缁熶竴鐨?JSON 鍐欏叆鍑芥暟銆?""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_l2_id(raw_id: str) -> str:
    """鍏煎浼犲叆鍙兘鑷甫 `.json` 鎵╁睍鍚嶇殑鎯呭喌銆?""
    return raw_id[:-5] if raw_id.endswith(".json") else raw_id


def build_l3_to_l2_mapping(l2_idx_list: Iterable[str]) -> Dict[str, List[str]]:
    """
    灏?L3 id 鏄犲皠鍒板睘浜庡畠鐨?L2 id 鍒楄〃銆?
    鍘熻剼鏈€氳繃 `__` 鍒囧垎鎺ㄥ鐖剁骇 id锛岃繖閲屼繚鐣欒绾﹀畾銆?    """
    result: Dict[str, List[str]] = defaultdict(list)
    for l2_id in l2_idx_list:
        normalized = normalize_l2_id(l2_id)
        l3_id = "_".join(normalized.split("__")[:-1])
        result[l3_id].append(normalized)
    return result


def build_background_info(input_info: Dict[str, Any]) -> Dict[str, Any]:
    """浠庡師濮嬭緭鍏ラ噷鎻愬彇闇€瑕佷繚鐣欑殑鑳屾櫙瀛楁銆傜己瀛楁鏃剁粰鍑哄畨鍏ㄩ粯璁ゅ€笺€?""
    return {
        "related_background_id_list": input_info.get("related_background_id_list", []),
        "related_background_reason": input_info.get("related_background_reason", []),
        "background_caption": input_info.get("background_caption", []),
        "background_id_list": input_info.get("background_id_list", []),
        "background_tag": input_info.get("background_tag", []),
        "illustration": input_info.get("illustration", ""),
    }


def load_l2_brief_info(
    input_dir: str,
    l2_idx_list: List[str],
    key_l3_id_value_l2_id_list: Dict[str, List[str]],
) -> Tuple[
    Dict[int, Dict[str, Any]],
    Dict[int, Dict[str, Any]],
    Dict[int, str],
    Dict[str, int],
]:
    """
    璇诲彇 L2 鏁版嵁锛屾瀯寤哄悗缁鐞嗘墍闇€鐨勫嚑濂楁槧灏勩€?
    杩斿洖鍊硷細
    - save_l2_info_list: 淇濆瓨鐢ㄧ殑瀹屾暣淇℃伅
    - process_l2_info_list: 閫佺粰妯″瀷鐨勭簿绠€淇℃伅
    - key_int_id_value_l2_id_dict: int 绱㈠紩 -> l2_id
    - key_int_id_value_l2_id_dict_reverse: l2_id -> int 绱㈠紩
    """
    save_l2_info_list: Dict[int, Dict[str, Any]] = {}
    process_l2_info_list: Dict[int, Dict[str, Any]] = {}
    key_int_id_value_l2_id_dict: Dict[int, str] = {}
    key_int_id_value_l2_id_dict_reverse: Dict[str, int] = {}

    cnt = 0
    for raw_l2_id in l2_idx_list:
        l2_id = normalize_l2_id(raw_l2_id)
        file_path = get_long_path(os.path.join(input_dir, f"{l2_id}.json"))
        if not os.path.exists(file_path):
            print(f"Skip missing file: {file_path}")
            continue

        data = load_json(file_path)
        implicit_info = data.get("l2_brief_implicit_info", {})
        related_background_info = data.get("l2_brief_related_background_info", [])
        input_info = data.get("l2_brief_implicit_info_input_info", {})

        l2_brief_info = {
            "l2_id": l2_id,
            "caption": data.get("l2_brief_caption", ""),
            "implicit_info": implicit_info.get("implicit_info", ""),
            "key_objects": implicit_info.get("key_objects", []),
            "event_correlations": implicit_info.get("event_correlations", ""),
            "possible_related_l2_id": [],
        }

        for idx, item in enumerate(related_background_info):
            background_id = item.get("background_id")
            possible_related_l2_id = key_l3_id_value_l2_id_list.get(background_id, [])
            l2_brief_info["possible_related_l2_id"].extend(possible_related_l2_id)
            if isinstance(item, dict):
                related_background_info[idx]["possible_related_l2_id"] = possible_related_l2_id

        # 鍘婚噸骞舵帓搴忥紝閬垮厤杈撳嚭椤哄簭涓嶇ǔ瀹氥€?        l2_brief_info["possible_related_l2_id"] = sorted(set(l2_brief_info["possible_related_l2_id"]))

        new_data = copy.deepcopy(data)
        new_data.pop("l2_brief_implicit_info_input_info", None)
        new_data["background_info"] = build_background_info(input_info)

        save_l2_info_list[cnt] = new_data
        process_l2_info_list[cnt] = l2_brief_info
        key_int_id_value_l2_id_dict[cnt] = l2_id
        key_int_id_value_l2_id_dict_reverse[l2_id] = cnt
        cnt += 1

    return (
        save_l2_info_list,
        process_l2_info_list,
        key_int_id_value_l2_id_dict,
        key_int_id_value_l2_id_dict_reverse,
    )

def expand_batch_with_related_ids_ref(
    batch: Dict[str, Dict[str, Any]],
    all_items: Dict[str, Dict[str, Any]],
    max_total_chars: int,
    original_l2_id_list: List[str],
    times=2
) -> Dict[str, Dict[str, Any]]:
    """
    灏嗗綋鍓?batch 涓殑 `possible_related_l2_id` 灞曞紑涓哄疄闄呮潯鐩€?    杩欓噷鏄惧紡鍋氭繁鎷疯礉锛岄伩鍏嶅師鑴氭湰鍦ㄥ鐞嗗叡浜瓧鍏稿紩鐢ㄥ悗琚殣鎬ф薄鏌撱€?    """
    expanded_batch = copy.deepcopy(batch)
    has_new_entries = True
    cur_t=0
    
    # current_items = list(expanded_batch.items())
    # for _, item in current_items:
    #     item['init_circle']=0

    # while cur_t<times and has_new_entries:
    #     has_new_entries = False
    #     current_items = list(expanded_batch.items())
    #     for _, item in current_items:
    #         if item['init_circle']>=times-1: 
    #             continue
    #         possible_related_ids = item.get("possible_related_l2_id", [])
    #         possible_related_ids_resolved: List[str] = []
    #         for related_l2_id in possible_related_ids:
    #             normalized_related_l2_id = normalize_l2_id(str(related_l2_id))
    #             if not normalized_related_l2_id:
    #                 continue
    #             possible_related_ids_resolved.append(normalized_related_l2_id)
    #             if normalized_related_l2_id not in expanded_batch and normalized_related_l2_id in all_items:
    #                 if cur_t+1>=times: 
    #                     continue
    #                 expanded_batch[normalized_related_l2_id] = copy.deepcopy(all_items[normalized_related_l2_id])
    #                 expanded_batch[normalized_related_l2_id]['init_circle']=cur_t+1
    #                 has_new_entries = True
    #                 # if len(str(expanded_batch)) > max_total_chars: 
    #                 #     break

    #         item["possible_related_l2_id_resolved"] = sort_l2_ids_by_original_order(
    #             set(possible_related_ids_resolved), original_l2_id_list
    #         )
    #     cur_t+=1
    
    current_items = list(expanded_batch.items())
    for _, item in current_items:
        possible_related_ids = item.get("possible_related_l2_id", [])
        possible_related_ids_resolved: List[str] = []
        for related_l2_id in possible_related_ids:
            normalized_related_l2_id = normalize_l2_id(str(related_l2_id))
            if not normalized_related_l2_id:
                continue
            possible_related_ids_resolved.append(normalized_related_l2_id)
            if normalized_related_l2_id not in expanded_batch and normalized_related_l2_id in all_items:
                expanded_batch[normalized_related_l2_id] = copy.deepcopy(all_items[normalized_related_l2_id])
                

        item["possible_related_l2_id_resolved"] = sort_l2_ids_by_original_order(
            set(possible_related_ids_resolved), original_l2_id_list
        )

    sorted_expanded_keys = sort_l2_ids_by_original_order(expanded_batch.keys(), original_l2_id_list)
    expanded_batch = {k: expanded_batch[k] for k in sorted_expanded_keys}
    
    return expanded_batch

def expand_batch_with_related_ids(
    batch: Dict[int, Dict[str, Any]],
    all_items: Dict[int, Dict[str, Any]],
    reverse_mapping: Dict[str, int],
    max_total_chars: int,
) -> Dict[int, Dict[str, Any]]:
    """
    灏嗗綋鍓?batch 涓殑 `possible_related_l2_id` 灞曞紑涓虹湡瀹炴潯鐩€?
    杩欓噷鏄惧紡鍋氭繁鎷疯礉锛岄伩鍏嶅師鑴氭湰鍦ㄥ澶勫叡浜瓧鍏稿紩鐢ㄥ悗琚殣寮忔薄鏌撱€?    """
    expanded_batch = copy.deepcopy(batch)
    has_new_entries = True

    # while has_new_entries and len(str(expanded_batch)) < max_total_chars:
    # while has_new_entries:
    #     has_new_entries = False
    #     current_items = list(expanded_batch.items())
    #     for _, item in current_items:
    #         possible_related_ids = item.get("possible_related_l2_id", [])
    #         possible_related_int_ids: List[int] = []
    #         for related_l2_id in possible_related_ids:
    #             related_int_id = reverse_mapping.get(related_l2_id)
    #             if related_int_id is None:
    #                 continue
    #             possible_related_int_ids.append(related_int_id)
    #             if related_int_id not in expanded_batch and related_int_id in all_items:
    #                 expanded_batch[related_int_id] = copy.deepcopy(all_items[related_int_id])
    #                 has_new_entries = True

    #         item["possible_related_l2_id_int"] = sorted(set(possible_related_int_ids))
    # return {k: expanded_batch[k] for k in sorted(expanded_batch)}

    current_items = list(expanded_batch.items())
    for _, item in current_items:
        possible_related_ids = item.get("possible_related_l2_id", [])
        possible_related_int_ids: List[int] = []
        for related_l2_id in possible_related_ids:
            related_int_id = reverse_mapping.get(related_l2_id)
            if related_int_id is None:
                continue
            possible_related_int_ids.append(related_int_id)
            if related_int_id not in expanded_batch and related_int_id in all_items:
                expanded_batch[related_int_id] = copy.deepcopy(all_items[related_int_id])
                has_new_entries = True

        item["possible_related_l2_id_int"] = sorted(set(possible_related_int_ids))
    return {k: expanded_batch[k] for k in sorted(expanded_batch)}

    

def prepare_prompt_input(cur_l2_brief_info: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    浠庢壒娆′俊鎭腑瑁佸壀鍑虹湡姝ｉ€佺粰妯″瀷鐨勫瓧娈点€?
    鍘熻剼鏈洿鎺?`del` 涓変釜瀛楁锛岃嫢瀛楁缂哄け浼氭姏寮傚父銆?    杩欓噷鏀规垚瀹夊叏鍒犻櫎銆?    """
    prompt_input = copy.deepcopy(cur_l2_brief_info)
    for value in prompt_input.values():
        value.pop("l2_id", None)
        value.pop("possible_related_l2_id", None)
        value.pop("possible_related_l2_id_int", None)
    return prompt_input


def parse_summary_items(output: str) -> Any:
    """
    灏濊瘯鎶婃ā鍨嬭緭鍑鸿В鏋愭垚 Python 瀵硅薄銆?
    澶辫触鏃朵繚鐣欏師濮嬫枃鏈紝鏂逛究鎺掓煡銆?    """
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        extracted = extract_json_payload(output, prefer_list=True)
        return json.loads(extracted)


def decorate_summary_result(
    summary_items: Any,
    cur_l2_brief_info: Dict[int, Dict[str, Any]],
    cur_key_int_id_value_l2_id_dict: Dict[int, str],
) -> Any:
    """
    缁欐ā鍨嬭繑鍥炵粨鏋滆ˉ鍏呮潵婧愪俊鎭紝鏂逛究鍚庣画浜哄伐鏍告煡銆?
    濡傛灉杩斿洖鍊间笉鏄鏈熺殑鍒楄〃缁撴瀯锛屽垯鐩存帴鍘熸牱杩斿洖銆?    """
    if not isinstance(summary_items, list):
        return summary_items

    decorated_items: List[Dict[str, Any]] = []
    for item in summary_items:
        if not isinstance(item, dict):
            decorated_items.append({"raw_item": item})
            continue

        caption_ids_raw = item.get("caption_id", [])
        if not isinstance(caption_ids_raw, list):
            caption_ids_raw = [caption_ids_raw]

        related_caption_list: Dict[int, Any] = {}
        related_info_list: Dict[int, Any] = {}
        related_caption_id_map: Dict[int, str] = {}
        related_keyword_list: Dict[str, List[Any]] = defaultdict(list)
        normalized_caption_ids: List[int] = []

        for raw_caption_id in caption_ids_raw:
            try:
                caption_id = int(raw_caption_id)
            except (TypeError, ValueError):
                continue

            if caption_id not in cur_l2_brief_info:
                continue

            normalized_caption_ids.append(caption_id)
            info = cur_l2_brief_info[caption_id]
            related_info_list[caption_id] = info
            related_caption_list[caption_id] = info.get("caption", "")
            related_caption_id_map[caption_id] = cur_key_int_id_value_l2_id_dict.get(caption_id, "")

            for key in ["implicit_info", "event_correlations"]:
                value = info.get(key)
                if value:
                    related_keyword_list[key].append(value)

            for key in ["key_objects", "possible_related_l2_id"]:
                value = info.get(key, [])
                if isinstance(value, list):
                    related_keyword_list[key].extend(value)

        decorated_items.append(
            {
                "from_l2_brief_caption": related_caption_list,
                "from_l2_brief_key_info": dict(related_keyword_list),
                "from_l2_brief_caption_id_map": related_caption_id_map,
                "from_l2_brief_all_info": related_info_list,
                "from_l2_brief_caption_id": normalized_caption_ids,
                "summary_S1_caption_brief(tmp)": item.get("summary_brief", ""),
            }
        )

    return decorated_items


def summary_S1(task: Tuple[Any, ...], client: OpenAI) -> None:
    """
    鍗曚釜 batch 鐨勬墽琛屽嚱鏁般€?
    淇濈暀绾跨▼姹犲鐞嗘柟寮忥紝浣嗘妸杈撳叆銆佽緭鍑哄拰寮傚父閮芥暣鐞嗘竻妤氥€?    """
    (
        batch_index,
        cur_l2_brief_info,
        cur_key_int_id_value_l2_id_dict,
        model,
        save_path,
    ) = task

    cur_l2_brief_info_input={}
    cur_l2_brief_info_copy=copy.deepcopy(cur_l2_brief_info)
    for k,v in cur_l2_brief_info_copy.items(): 
        del v['possible_related_l2_id']
        del v['l2_id']
        cur_l2_brief_info_input[k]=v
    prompt_input = prepare_prompt_input(cur_l2_brief_info_input)
    prompt = get_prompt(prompt_input)
    print(f"Processing batch {batch_index}, prompt length: {len(prompt)}")

    raw_output: Optional[str] = None
    parsed_output: Any = None
    summary_S1_output: Any = None
    error_message: Optional[str] = None

    try:
        raw_output = call_llm(model, prompt, client=client)
        parsed_output = parse_summary_items(raw_output)
        summary_S1_output = decorate_summary_result(
            parsed_output,
            cur_l2_brief_info=cur_l2_brief_info,
            cur_key_int_id_value_l2_id_dict=cur_key_int_id_value_l2_id_dict,
        )
    except Exception as exc:
        error_message = str(exc)
        print(f"Error processing batch {batch_index}: {error_message}")
        if raw_output is None:
            raw_output = ""
        parsed_output = raw_output
        summary_S1_output = raw_output

    out = {
        "related_l2_id_list": parsed_output,
        "summary_S1": summary_S1_output,
        "input_info_summary_S1": {
            "prompt": prompt,
            "l2_brief_info_part": cur_l2_brief_info,
            "l2_brief_info_part_info": prompt_input,
            "key_int_id_value_l2_id_dict_part": cur_key_int_id_value_l2_id_dict,
            "illustration": (
                "l2_brief_info_part 鏄鎵规鐨勫畬鏁磋緭鍏ワ紱"
                "l2_brief_info_part_info 鏄疄闄呴€佸叆 prompt 鐨勮鍓増锛?
                "key_int_id_value_l2_id_dict_part 鏄湰鎵规 int 绱㈠紩鍒扮湡瀹?l2_id 鐨勬槧灏勩€?
            ),
        },
        "raw_model_output": raw_output,
        "error": error_message,
    }
    dump_json(save_path, out)


def parse_args() -> argparse.Namespace:
    """鍛戒护琛屽弬鏁板畾涔夈€傚敖閲忎繚鎸佷笌鍘熻剼鏈吋瀹广€?""
    parser = argparse.ArgumentParser(description="L2 浜嬩欢鍒嗙粍涓?level1 summary 鐢熸垚宸ュ叿")

    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine\l3\gpt-5.3-chat-latest",
        help="Step2 杈撳嚭鐩綍",
    )
    parser.add_argument(
        "--save_l2_brief_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\l2_brief",
        help="L2 涓棿缁撴灉淇濆瓨鐩綍",
    )
    parser.add_argument(
        "--l2_idx_list_path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_detail_idxlist.json",
        help="L2 绱㈠紩 JSON",
    )
    parser.add_argument(
        "--l3_idx_list_path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l3_detail_idxlist.json",
        help="淇濈暀璇ュ弬鏁颁互鍏煎鍘熻剼鏈紝鐩墠鏈剼鏈笉渚濊禆瀹冨弬涓庤绠?,
    )
    parser.add_argument(
        "--overlap_size",
        type=int,
        default=1000,
        help="鐩搁偦 chunk 鐨勯噸鍙犲瓧绗﹂暱搴?,
    )
    parser.add_argument(
        "--chunk_num",
        type=int,
        default=2,
        help="Character overlap between adjacent chunks",
    )
    parser.add_argument(
        "--save_level1_dir_base",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog",
        help="涓荤粨鏋滀繚瀛樼洰褰?,
    )
    parser.add_argument(
        "--similar_threshold",
        type=float,
        default=0.7,
        help="鐩歌繎鍒嗙粍鍚堝苟闃堝€?,
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    parser.add_argument(
        "--model_list",
        nargs="+",
        # default=[ "gpt-5.3-chat-latest","claude-sonnet-4-5-20250929-thinking"],
        default=[ "claude-3-7-sonnet-20250219-thinking"],
        help="瑕佽皟鐢ㄧ殑妯″瀷鍒楄〃",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=3000,
        help="鍗曚釜 chunk 鐨勭洰鏍囧瓧绗﹂暱搴?,
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=10,
        help="绾跨▼姹犲ぇ灏?,
    )
    return parser.parse_args()


def main() -> None:
    """涓绘祦绋嬪叆鍙ｃ€?""
    args = parse_args()

    save_level1_dir_base = get_long_path(args.save_level1_dir_base)
    save_l2_brief_dir = get_long_path(args.save_l2_brief_dir)
    client = init_openai_client(args.api_key, args.base_url)

    l2_idx_list = load_json(args.l2_idx_list_path)
    # 涓哄吋瀹瑰師鑴氭湰淇濈暀璇ヨ鍙栧姩浣滐紱鍗充娇褰撳墠閫昏緫鏈娇鐢紝涔熻兘灏芥棭鏆撮湶璺緞闂銆?    _ = load_json(args.l3_idx_list_path)

    key_l3_id_value_l2_id_list = build_l3_to_l2_mapping(l2_idx_list)
    (
        save_l2_info_list,
        process_l2_info_list,
        key_int_id_value_l2_id_dict,
        key_int_id_value_l2_id_dict_reverse,
    ) = load_l2_brief_info(
        input_dir=args.input_dir,
        l2_idx_list=l2_idx_list,
        key_l3_id_value_l2_id_list=key_l3_id_value_l2_id_list,
    )

    l2_out = {
        "l2_brief_info": save_l2_info_list,
        "l2_brief_info_for_prompt": process_l2_info_list,
        "l2_brief_mapping": key_int_id_value_l2_id_dict,
        "from_l2_brief_path": args.input_dir,
    }
    dump_json(os.path.join(save_l2_brief_dir, "l2_brief_info.json"), l2_out)

    # initial_batches = split_dict_v2(
    #     process_l2_info_list,
    #     chunk_size=args.chunk_size,
    #     overlap=args.overlap_size,
    # )
    
    initial_batches = split_dict_v3(
        process_l2_info_list,
        chunk_num=args.chunk_num,
    )

    expanded_batches: List[Dict[int, Dict[str, Any]]] = []
    for batch in initial_batches:
        expanded_batches.append(
            expand_batch_with_related_ids(
                batch=batch,
                all_items=process_l2_info_list,
                reverse_mapping=key_int_id_value_l2_id_dict_reverse,
                max_total_chars=args.chunk_size * 2,
            )
        )

    batch_id_groups = [list(batch.keys()) for batch in expanded_batches]
    merged_id_groups = merge_similar_lists(batch_id_groups, threshold=args.similar_threshold)
    merged_id_groups = merge_smaller_group(merged_id_groups)

    final_batches: List[Dict[int, Dict[str, Any]]] = []
    final_batch_mappings: List[Dict[int, str]] = []
    for id_group in merged_id_groups:
        id_group=list(set(id_group))
        id_group.sort()
        current_batch = {idx: copy.deepcopy(process_l2_info_list[idx]) for idx in id_group}
        print(f'batch len: {len(str(current_batch))}')
        final_batches.append(current_batch)
        final_batch_mappings.append({idx: key_int_id_value_l2_id_dict[idx] for idx in id_group})

    for model in args.model_list:
        save_qa_dir = os.path.join(
            save_level1_dir_base,
            # f"chunk_size_{args.chunk_size}",
            # f"overlap_size_{args.overlap_size}",
            f"chunk_num_{args.chunk_num}",
            f"merge_similar_thresh_{args.similar_threshold}",
            model,
        )
        os.makedirs(save_qa_dir, exist_ok=True)

        tasks: List[Tuple[Any, ...]] = []
        for batch_index, (cur_batch, cur_mapping) in enumerate(zip(final_batches, final_batch_mappings)):
            save_path = os.path.join(save_qa_dir, f"batch_{batch_index}.json")
            if os.path.exists(save_path):
                print(f"Skip existing file: {save_path}")
                continue
            tasks.append((batch_index, cur_batch, cur_mapping, model, save_path))

        if not tasks:
            print(f"No batches to process for model {model}")
            continue

        print(f"Processing model {model} with {len(tasks)} batches, {args.processes} processes")
        partial_summary = partial(summary_S1, client=client)
        # tasks = tasks[:10]
        with Pool(args.processes) as pool:
            pool.map(partial_summary, tasks)
        # for task in tasks:
        #     summary_S1(task,client=client)


if __name__ == "__main__":
    main()
