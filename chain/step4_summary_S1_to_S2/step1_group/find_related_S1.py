import argparse
import copy
import json
import os
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?
# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?
- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?
- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鐩磋鎻忚堪銆?
  - `implicit_info`: 璇ョ墖娈靛彲鑳介殣鍚殑淇℃伅銆?
  - `key_objects`: 璇ョ墖娈典腑鐨勫叧閿璞★紙鍙兘涓嶅叏锛夈€?
  
# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛岀悊瑙ｆ墍鏈夎棰戠墖娈典箣闂寸殑鍐呭湪鑱旂郴銆?
2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨勯€昏緫浜嬩欢銆?
3.  鍑嗙‘鍒楀嚭鏋勬垚姣忎釜浜嬩欢鐨勬墍鏈夌墖娈垫爣璇?
4.  涓烘瘡涓簨浠舵挵鍐欎竴涓€荤粨 (`summary_brief`),瀛楁暟澶х害涓?40*璇ヤ簨浠剁殑鐗囨鏁?瀛椼€備緥濡傦紝璇ヤ簨浠朵腑鍖呭惈5涓墖娈碉紝鍒欐€诲瓧鏁扮害涓?00瀛椼€傛€荤粨鐨勯噸鐐规斁鍦ㄥ墽鎯呬氦浠ｄ笂锛岃浣撶幇鎵€鏈夌殑鏍稿績鎯呰妭锛岄€傚綋鍖呭惈缁嗚妭锛屽苟涓斿簲褰撳寘鍚竴浜涘叧浜庨殣鍚俊鎭殑鎻忚堪銆傛€荤粨涓渶濂借兘浣撶幇鍝彞璇濈敱鍝鍓ф儏鐢熸垚锛堟爣娉↖D锛夈€?
5.  灏藉彲鑳藉鐨勫垪鍑哄鏍风殑鐗囨搴忓彿闆嗗悎銆備緥濡傦紝涓€涓簨浠秈dx鍙互浠庡睘浜庡涓泦鍚堛€?
6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{a0:A蹇冩儏涓嶅ソ, a1:A鍦ㄨ彍甯傚満涔拌彍, a2:A鍜岃彍甯傚満鎽婁富鍚垫灦, a3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[a0,a1,a2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负a0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?
7. 娉ㄦ剰锛岃緭鍏info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?id_info鍖呭惈caption鍜宨mplicit_info銆傝繖浜涙枃鏈殑鍙ユ湯涓彲鑳芥湁鏁板瓧鏍囪瘑[0,1]锛岃**鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝璇?*鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝鍙牴鎹甶dx杩涜鍒嗙被锛屽彧鏍规嵁idx杩涜鍒嗙被锛佷緥濡傝緭鍏ヤ负锛?
info_dict = {{
    17: {{
        "caption": "鐨囧笣鑳ょ鍓嶅線鏅粊瀹湅鏈涚殗鍚庯紝鍗庡澶囪喅钀界┖寮哄繊灞堣颈[0]",
        "implicit_info": "鍗庡浜夊疇澶辫触锛屽唴蹇冨厖婊′笉鐢樹笌鎬ㄦ€糩1]"
    }},
    26: {{
        "caption": "閫夌缁撴潫鐢勫瑳涓庣湁搴勬儨鍒紝鐨囧笣瀵圭攧瀣涘績鐢熷叴瓒2]",
        "implicit_info": "鐢勫瑳鍒濆叆瀹环灏卞紩璧峰笣鐜嬪叧娉紝鍛借繍鎮勭劧鏀瑰彉[2]"
    }},
    36: {{
        "caption": "鍗庡寰楃煡鐢勫瑳浣忓瀹夋帓锛屽績鐢熶笉婊℃殫涓墦鍘媅4]",
        "implicit_info": "鍗庡蹇屾儺鐢勫瑳锛屽紑濮嬩富鍔ㄩ拡瀵规柊浜篬4]"
    }}
}}
濡傛灉浣犺涓?7鍜?6鏈夊叧绯伙紝鍒欏垎缁勫簲琛ㄧず涓篬17,36]锛屼笉鍙互鍐欐垚[0,1,4]


# 鍒嗙粍涓庢弿杩拌鍒?
鍦ㄦ墽琛屼换鍔℃椂锛岃涓ユ牸閬靛惊浠ヤ笅瑙勫垯锛?
1.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, `key_objects`, `event_correlations` 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€備緥濡傦紝`event_correlations` 涓彁鍒扮殑鍥犳灉鍏崇郴鏄瀯寤轰簨浠堕摼鏉＄殑鏍稿績渚濇嵁銆?
2.  **璇嗗埆澶氱淮搴︾殑浜嬩欢鍏宠仈**锛氫负浜嗗噯纭湴鍒嗙粍锛屼綘蹇呴』璇嗗埆骞剁悊瑙ｇ墖娈典箣闂寸殑澶氱閫昏緫鍏宠仈銆備竴涓畬鏁寸殑浜嬩欢鍙兘鏄敱浠ヤ笅涓€绉嶆垨澶氱鍏崇郴鏋勬垚鐨勶細
    *   **鍥犳灉鍏崇郴 (Cause-and-Effect)**
    *   **鐩殑/浠诲姟鍏崇郴 (Goal-Oriented)**
    *   **鏃剁┖杩炵画鎬?(Spatio-temporal Continuity)**
    *   **浜虹墿鏁呬簨绾?(Character Arc)**
    *   **鐗╀綋杩借釜 (Object-based Coherence)**
    *   **骞跺垪/瀵规瘮鍏崇郴 (Parallel/Contrast)**
3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?
    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?*
4.  **ID寮哄埗鏍￠獙瑙勫垯**锛?
    *   浠呬娇鐢╜info_dict`涓?*鐪熷疄瀛樺湪鐨勫瓧绗︿覆idx**锛屼弗绂佺敓鎴愪换浣曡緭鍏ヤ腑娌℃湁鐨勬爣璇嗐€?
    *   绂佹灏嗗瓧绗︿覆idx杞崲涓烘暟瀛椼€佺畝鍐欍€佹浛鎹㈠瓧绗︼紝蹇呴』瀹屽叏鍘熸牱澶嶅埗銆?

# 杈撳嚭鏍煎紡瑕佹眰锛坄idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?
1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?
2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅涓や釜閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?
    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆?
3.  **鏍煎紡绀轰緥**锛?
    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊鍦ㄨ溅涓?}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "summary_brief": "A鍜孊涓€鍚屼箻杞︼紝寮€杞﹀墠寰€鍏洯锛屼簩浜哄悓琛岀殑琛岀▼杩炶疮灞曞紑"}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?
5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?
6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?

鍐嶆妫€鏌ヤ换鍔?鏈夋病鏈夊畬鎴愶紒

鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?
{info_dict}
""".strip()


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


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip().replace("```json", "```").replace("```JSON", "```")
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


def parse_llm_output(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return payload


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("缂哄皯 API Key锛岃閫氳繃 --api-key 鎻愪緵")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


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


def normalize_key_objects(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def load_summary_s1_from_dir(input_dir: str) -> Dict[int, Dict[str, Any]]:
    input_dir = get_long_path(input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    result: Dict[int, Dict[str, Any]] = {}
    for name in os.listdir(input_dir):
        if not name.endswith(".json"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            continue

        idx = int(stem)
        path = os.path.join(input_dir, name)
        data = load_json(path)
        summary_s1 = data.get("summary_S1", {}) if isinstance(data, dict) else {}
        if not isinstance(summary_s1, dict):
            summary_s1 = {}

        caption = summary_s1.get("summary_S1_caption", "")
        keywords = summary_s1.get("summary_S1_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        result[idx] = {
            "summary_S1_caption": caption,
            "summary_S1_keywords": keywords,
            # "raw_summary_S1": summary_s1,
            "from_file": path,
        }

    return {k: result[k] for k in sorted(result)}

def split_dict_v2(
    data: Dict[int, Dict[str, Any]],
    chunk_size: int = 10000,
    overlap: int = 0,
) -> List[Dict[int, Dict[str, Any]]]:
    """
    鎸夊瓧绗﹂暱搴︽媶鍒嗗瓧鍏革紝骞跺湪鐩搁偦鍧椾箣闂翠繚鐣欏熬閮ㄩ噸鍙犲唴瀹广€?

    杩欓噷涓嶅啀渚濊禆 `key_int_id_value_l2_id_dict`锛屽洜涓哄師閫昏緫鐢ㄥ悓涓€浠芥槧灏勫仛
    `!=` 鍒ゆ柇瀹為檯涓婃病鏈変换浣曟湁鏁堜俊鎭紝灞炰簬浼潯浠讹紝瀹规槗璁╀汉璇В銆?
    """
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
        value2=copy.deepcopy(value)
        if 'from_file' in value2:
            value2.pop('from_file')
        item_length = len(str(value2))
        if current_chunk and current_length + item_length > chunk_size:
            print('chunk_len: ',current_length)
            result.append(dict(current_chunk))
            overlap_elements, overlap_len = get_overlap_elements(current_chunk, overlap)
            current_chunk = overlap_elements
            current_length = overlap_len

        current_chunk.append((key, value))
        current_length += item_length

    if current_chunk:
        result.append(dict(current_chunk))

    return result

def split_dict_v3(data: Dict[int, Dict[str, Any]], chunk_num: int) -> List[Dict[int, Dict[str, Any]]]:
    if chunk_num <= 0:
        raise ValueError("chunk_num must be > 0")
    items = list(data.items())
    if not items:
        return []
    if chunk_num >= len(items):
        return [dict(items)]

    out: List[Dict[int, Dict[str, Any]]] = []
    for i in range(0, len(items), chunk_num):
        out.append(dict(items[i : i + chunk_num]))
    return out


def map_summary_s1_for_prompt(batch: Dict[int, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    # print('batch_len:',len(str(batch)))
    for idx, item in batch.items():
        keywords = item.get("summary_S1_keywords", {}) or {}
        implicit_info = keywords.get("implicit_info", "") if isinstance(keywords, dict) else ""
        key_objects = normalize_key_objects(keywords.get("key_objects", [])) if isinstance(keywords, dict) else []

        info_dict[str(idx)] = {
            "caption": item.get("summary_S1_caption", ""),
            "implicit_info": implicit_info,
            "key_objects": key_objects
        }
    return info_dict


def decorate_relations(
    parsed_output: Any,
    batch_raw_info: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        return []

    decorated: List[Dict[str, Any]] = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        raw_ids = item.get("caption_id", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        normalized_ids: List[int] = []
        from_caption: Dict[int, Any] = {}
        from_keywords: Dict[int, Any] = {}
        from_file: Dict[int, Any] = {}

        for rid in raw_ids:
            try:
                idx = int(rid)
            except Exception:
                continue
            if idx not in batch_raw_info:
                continue
            normalized_ids.append(idx)
            from_caption[idx] = batch_raw_info[idx].get("summary_S1_caption", "")
            from_keywords[idx] = batch_raw_info[idx].get("summary_S1_keywords", {})
            from_file[idx] = batch_raw_info[idx].get("from_file", "")
            # from_all_info[idx] = batch_raw_info[idx].get("raw_summary_S1", {})

        normalized_ids = sorted(set(normalized_ids))
        # if len(normalized_ids) < 2:
        #     continue

        decorated.append(
            {
                "related_summary_S1_id_list": normalized_ids,
                "len_related_summary_S1_id_list": len(normalized_ids),
                'summary_S2_caption(tmp)':item.get("summary_brief", ""),
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_file": from_file,
                
            }
        )

    return decorated


def process_one_batch(task: Tuple[Any, ...], client: OpenAI) -> None:
    batch_index, batch_info, model, save_path = task

    prompt_input = map_summary_s1_for_prompt(batch_info)
    print('len(str(prompt_input)):',len(str(prompt_input)))
    prompt = get_prompt(prompt_input)
    print('len(prompt):',len(prompt))


    raw_output: Optional[str] = None
    parsed_output: Any = None
    relation_output: List[Dict[str, Any]] = []
    error: Optional[str] = None

    try:
        raw_output = call_llm(client,model, prompt,)
        parsed_output = parse_llm_output(raw_output)
        relation_output = decorate_relations(parsed_output, batch_info)
    except Exception as exc:
        error = str(exc)
        if raw_output is None:
            raw_output = ""
        parsed_output = raw_output

    out = {
        "related_summary_S1_id_list": parsed_output,
        "summary_S1_relation": relation_output,
        "step4_input_info_summary_S1_relation": {
            "prompt": prompt,
            "prompt_input": prompt_input,
            "batch_index": batch_index,
            "batch_summary_S1_ids": sorted(batch_info.keys()),
            "batch_summary_S1_info": copy.deepcopy(batch_info),
            "model": model,
        },
        "raw_model_output": raw_output,
        "error": error,
    }
    dump_json(save_path, out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step4: 鏌ユ壘澶氫釜 summary_S1 涔嬮棿鐨勫叧绯?)
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7\gpt-5.3-chat-latest",
        help="step3_summary/v1.py 鐨勮緭鍑虹洰褰曪紙鍖呭惈 0.json,1.json,...锛?,
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_tmp",
    )
    parser.add_argument("--chunk-num", type=int, default=60, help="鎸夐『搴忓垎缁勶紝姣忕粍鍖呭惈鐨?summary_S1 涓暟")
    parser.add_argument(
        "--model_list",
        nargs="+",
        # default=[ ],
        default=[ "gpt-5.3-chat-latest","claude-sonnet-4-5-20250929-thinking","claude-3-7-sonnet-20250219-thinking",
                 ],
        help="瑕佽皟鐢ㄧ殑妯″瀷鍒楄〃",
    )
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
    
    parser.add_argument("--chunk-size", type=int, default=20000, help="鎸夐『搴忓垎缁勶紝姣忕粍鍖呭惈鐨?summary_S1 涓暟")
    parser.add_argument("--overlap", type=int, default=2000, help="鍒嗙粍涔嬮棿鐨勯噸鍙犳暟閲?)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    summary_s1_all = load_summary_s1_from_dir(args.input_dir)
    print(f"num summary_S1: {len(summary_s1_all)}")
    if not summary_s1_all:
        raise ValueError("鏈湪 input-dir 涓壘鍒板彲鐢ㄧ殑 *.json summary_S1 鏂囦欢")

    # batches = split_dict_v3(summary_s1_all, chunk_num=args.chunk_num)
    batches = split_dict_v2(summary_s1_all, chunk_size=args.chunk_size,
                            overlap=args.overlap)
    if args.batch_limit is not None:
        batches = batches[: args.batch_limit]
    
    print('total_batches:',len(batches))
    
    for model in args.model_list:
        # model_save_dir = os.path.join(args.save_dir, f"chunk_num_{args.chunk_num}", model)
        model_save_dir = os.path.join(args.save_dir, f"chunk_size_{args.chunk_size}_overlap_{args.overlap}", model)
        model_save_dir=get_long_path(model_save_dir)
        os.makedirs(model_save_dir, exist_ok=True)

        tasks: List[Tuple[Any, ...]] = []
        for i, batch in enumerate(batches):
            save_path = os.path.join(model_save_dir, f"batch_{i}.json")
            if os.path.exists(save_path):
                print(f"skip existing: {save_path}")
                continue
            tasks.append((i, batch, model, save_path))

        if tasks:
            print(f"processing {len(tasks)} batches")
            worker = partial(process_one_batch, client=client)
            with Pool(args.pool_size) as pool:
                pool.map(worker, tasks)
            # for task in tasks:
            #     process_one_batch(task, client=client)
        else:
            print("no new batches to process")

        # merged: List[Dict[str, Any]] = []
        # for name in os.listdir(get_long_path(model_save_dir)):
        #     if not name.startswith("batch_") or not name.endswith(".json"):
        #         continue
        #     data = load_json(os.path.join(model_save_dir, name))
        #     for item in data.get("summary_S1_relation", []) or []:
        #         if isinstance(item, dict):
        #             merged.append(item)

        # merged = sorted(merged, key=lambda x: x.get("related_summary_S1_id_list", [10**9])[0])
        # merged_save_path = os.path.join(model_save_dir, "merged_related_summary_S1_info.json")
        # dump_json(merged_save_path, merged)

        # print(f"done. merged_relations={len(merged)}")
        # print(f"save_dir={model_save_dir}")


if __name__ == "__main__":
    main()
