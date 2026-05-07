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


PROMPT_TEMPLATE = """
鎴戝皢鎻愪緵缁欎綘涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?
# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{idx: id_info}`銆?- `idx` 鏄墖娈电殑鏁存暟搴忓彿锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪銆?- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鏄惧紡鎻忚堪銆?  - `implicit_info`: 璇ョ墖娈靛彲鑳介殣鍚殑淇℃伅銆?  - `key_objects`: 璇ョ墖娈典腑鐨勫叧閿墿浣擄紙鍙兘涓嶅叏锛夈€?  - `event_correlations`: 璇ヨ棰戠墖娈典笌鍏朵粬瑙嗛鐗囨鐨?*鍙兘**瀛樺湪鐨勮仈绯伙紙涓嶄竴瀹氬噯纭級銆?
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛岀悊瑙ｆ墍鏈夎棰戠墖娈典箣闂寸殑鍐呭湪鑱旂郴銆?2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨勯€昏緫浜嬩欢銆?3.  鍑嗙‘鍒楀嚭鏋勬垚姣忎釜浜嬩欢鐨勬墍鏈夌墖娈靛簭鍙凤紙`idx`锛夈€?4.  涓烘瘡涓簨浠舵挵鍐欎竴涓畝鐭€荤粨 (`summary_brief`)銆?5.  灏藉彲鑳藉鐨勫垪鍑哄鏍风殑鐗囨搴忓彿闆嗗悎銆備緥濡傦紝涓€涓簨浠秈dx鍙互浠庡睘浜庡涓泦鍚堛€?6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{0:A蹇冩儏涓嶅ソ, 1:A鍦ㄨ彍甯傚満涔拌彍, 2:A鍜岃彍甯傚満鎽婁富鍚垫灦, 3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[0,1,2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?
# 鍒嗙粍涓庢弿杩拌鍒?鍦ㄦ墽琛屼换鍔℃椂锛岃涓ユ牸閬靛惊浠ヤ笅瑙勫垯锛?
1.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, `key_objects`, `event_correlations` 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€備緥濡傦紝`event_correlations` 涓彁鍒扮殑鍥犳灉鍏崇郴鏄瀯寤轰簨浠堕摼鏉＄殑鏍稿績渚濇嵁銆?
2.  **璇嗗埆澶氱淮搴︾殑浜嬩欢鍏宠仈**锛氫负浜嗗噯纭湴鍒嗙粍锛屼綘蹇呴』璇嗗埆骞剁悊瑙ｇ墖娈典箣闂寸殑澶氱閫昏緫鍏宠仈銆備竴涓畬鏁寸殑浜嬩欢鍙兘鏄敱浠ヤ笅涓€绉嶆垨澶氱鍏崇郴鏋勬垚鐨勶細
    *   **鍥犳灉鍏崇郴 (Cause-and-Effect)**锛氫竴涓墖娈垫槸鍙︿竴涓墖娈电殑鍘熷洜鎴栫粨鏋溿€備緥濡傦細`[0: 鍑嗗椋熸潗] -> [3: 鐑归オ鑿滆偞] -> [5: 浜敤缇庨]` 鏋勬垚涓€涓€滃仛楗€濅簨浠躲€?    *   **鐩殑/浠诲姟鍏崇郴 (Goal-Oriented)**锛氬涓笉涓€瀹氳繛缁殑鐗囨鍏卞悓鏈嶅姟浜庝竴涓槑纭殑鐩爣鎴栦换鍔°€備緥濡傦細`[1: 鎵撳寘琛屾潕]`, `[4: 鍓嶅線鏈哄満]`, `[8: 鐧绘満]` 鍏卞悓鏋勬垚鈥滃嚭宸梾琛屸€濅簨浠躲€?    *   **鏃剁┖杩炵画鎬?(Spatio-temporal Continuity)**锛氬涓墖娈靛湪鏃堕棿鎴栫┖闂翠笂绱у瘑鐩歌繛锛屾弿杩颁簡鍚屼竴鍦烘櫙涓嬬殑杩炵画鍔ㄤ綔銆?    *   **浜虹墿鏁呬簨绾?(Character Arc)**锛氬洿缁曞悓涓€涓牳蹇冧汉鐗╂垨缇や綋鐨勮涓恒€佺粡鍘嗘垨鐘舵€佸彉鍖栧睍寮€锛屽嵆浣垮満鏅拰鏃堕棿璺宠穬銆?    *   **鐗╀綋杩借釜 (Object-based Coherence)**锛氬洿缁曞悓涓€涓叧閿墿浣撶殑娴佽浆銆佸埗浣滄垨鍙樺寲杩囩▼灞曞紑銆備緥濡傦細`[2: 鍐欎俊]`, `[7: 鎶曢€掍俊浠禲`, `[11: 鏀跺埌淇′欢]` 鏋勬垚鈥滀竴灏佷俊鐨勬梾绋嬧€濅簨浠躲€?    *   **骞跺垪/瀵规瘮鍏崇郴 (Parallel/Contrast)**锛氫袱涓垨澶氫釜鐗囨鍦ㄥ唴瀹逛笂褰㈡垚骞跺垪灞曠ず鎴栭矞鏄庡姣旓紝鍏卞悓琛ㄨ揪涓€涓富棰樸€?
3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?* 渚嬪锛岀墖娈?`[5: A鍜孊鍦ㄩ鍘呭悆楗璢` 鍙兘鏃㈠睘浜庘€淎鐨勭敓鏃ュ簡绁濃€濅簨浠讹紝涔熷睘浜庘€淏鐨勯」鐩唇璋堚€濅簨浠躲€?
# 杈撳嚭鏍煎紡瑕佹眰
1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅涓や釜閿細
    -   `"caption_id"`: (list of integers) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑搴忓彿鍒楄〃銆?    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨锛?*闀垮害鍦?0涓瓧-50涓瓧涔嬮棿**銆?3.  **鏍煎紡绀轰緥**锛?    -   杈撳叆: `{{'0': {{'caption': 'A鍜孊鍦ㄨ溅涓?}}, '1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯'}}, '2': {{'caption': 'C鍦ㄥ叕鍥敱姝?}}, '3': {{'caption': 'A鍜孊鍦ㄥ叕鍥噹椁?}}}}`
    -   杈撳嚭: `[{{"caption_id": [0, 1, 3], "summary_brief": "A鍜孊寮€杞﹀幓鍏洯閲庨"}}, {{"caption_id": [2], "summary_brief": "C鍦ㄥ叕鍥敱姝?}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆?
鐜板湪璇峰鐞嗕互涓?`info_dict`锛?{info_dict}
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


def call_llm(model_name: str, question: str, client: OpenAI) -> str:
    """璋冪敤妯″瀷骞惰繑鍥炵粡杩囧熀纭€娓呮礂鍚庣殑鏂囨湰銆?""
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
    )
    content = response.choices[0].message.content or ""
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        content = "".join(parts)
    return extract_json_payload(str(content), prefer_list=True)


def check_caption_len(save_l2_info_list: Dict[int, Any], key_int_id_value_l2_id_dict: Dict[int, str]) -> None:
    """杈呭姪鎵撳嵃姣忔潯鏁版嵁鐨勫瓧绗﹂暱搴︺€備繚鐣欏師鑴氭湰璋冭瘯鑳藉姏銆?""
    for cnt, cap in save_l2_info_list.items():
        idx = key_int_id_value_l2_id_dict[cnt]
        print(f"idx:len(caption)   {cnt},{idx}:{len(str(cap))}")
    print("len_total:", len(str(save_l2_info_list)))


def get_long_path(path: str) -> str:
    """
    鍦?Windows 涓婅ˉ闀胯矾寰勫墠缂€锛岄伩鍏嶆繁灞傜洰褰曞啓鏂囦欢鏃舵姤閿欍€?
    宸茬粡甯﹀墠缂€鏃剁洿鎺ヨ繑鍥烇紝閬垮厤閲嶅杩藉姞 `\\\\?\\`銆?    """
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path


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
    while has_new_entries:
        has_new_entries = False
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

    prompt_input = prepare_prompt_input(cur_l2_brief_info)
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
        "--save_level1_dir_base",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete",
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
        help="LLM API Key銆傞粯璁や粠鐜鍙橀噺 OPENAI_API_KEY 璇诲彇銆?,
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API Base URL",
    )
    parser.add_argument(
        "--model_list",
        nargs="+",
        default=["claude-sonnet-4-6", "gpt-5.3-chat-latest"],
        help="瑕佽皟鐢ㄧ殑妯″瀷鍒楄〃",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=20000,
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

    initial_batches = split_dict_v2(
        process_l2_info_list,
        chunk_size=args.chunk_size,
        overlap=args.overlap_size,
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
        current_batch = {idx: copy.deepcopy(process_l2_info_list[idx]) for idx in id_group}
        final_batches.append(current_batch)
        final_batch_mappings.append({idx: key_int_id_value_l2_id_dict[idx] for idx in id_group})

    for model in args.model_list:
        save_qa_dir = os.path.join(
            save_level1_dir_base,
            f"chunk_size_{args.chunk_size}",
            f"overlap_size_{args.overlap_size}",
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
        # with Pool(args.processes) as pool:
        #     pool.map(partial_summary, tasks)
        for task in tasks:
            summary_S1(task,client=client)


if __name__ == "__main__":
    main()
