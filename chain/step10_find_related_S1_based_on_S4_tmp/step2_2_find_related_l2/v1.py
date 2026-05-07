import argparse
import copy
import json
import os
import sys
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
浣犳槸涓€涓祫娣辩殑褰辫鍓ф湰鍒嗘瀽甯堛€佹晠浜嬭В鏋勪笓瀹跺拰鍑洪浜恒€傛垜灏嗕负浣犳彁渚涗竴涓弿杩拌棰戠墖娈典俊鎭殑瀛楀吀 `info_dict`銆?
# 杈撳叆鏁版嵁鏍煎紡涓庤В鏋愯鍒?- 鏁版嵁鏍煎紡锛歚{{idx: id_info}}`銆?- `idx`锛氱墖娈电殑**鍞竴瀛楃涓叉爣璇?*銆傜粷瀵逛笉鍙慨鏀广€佷笉鍙缉鍐欍€佷笉鍙浆涓烘暟瀛椼€?- `id_info` 鍖呭惈锛?  - `caption`: 鐗囨鐨勮〃灞傜敾闈㈡弿杩般€?  - `implicit_info`: 鐗囨闅愬惈鐨勬繁灞備俊鎭垨娼滃彴璇嶃€?- **鏃堕棿绾胯В鏋愯鍒?*锛氭枃鏈彞鏈殑 `[鏁板瓧]` 浠ｈ〃浜嬩欢鍙戠敓鐨勬椂闂达紙鏁板瓧瓒婂皬鏃堕棿瓒婃棭锛夈€?*娉ㄦ剰锛氫綘蹇呴』鍒╃敤杩欎釜鏁板瓧鏉ユ帹瀵间簨浠剁殑鍓嶅悗閫昏緫涓庡洜鏋滃叧绯伙紝浣嗗湪鏈€缁堣緭鍑烘椂锛岀粷瀵圭姝㈠皢杩欎簺鏁板瓧褰撳仛鐗囨鐨処D锛屽彧鑳借緭鍑哄瓧绗︿覆 `idx`锛?*

# 鏍稿績浠诲姟锛氭繁搴︽帹鐞嗕笌鍒涙柊鎬т富棰樻彁鍙?涓嶈鍋滅暀鍦ㄨ〃闈㈢殑娴佹按璐﹀彊浜嬶紒浣犻渶瑕佸儚渚︽帰鍜岀紪鍓т竴鏍凤紝浜ゅ弶姣斿璺ㄥ害鏋佸ぇ鐨勭墖娈碉紝缁撳悎 `caption` 鍜?`implicit_info`锛屾寲鎺樺嚭**鈥滈渶瑕佹繁搴︽€濊€冩墠鑳藉彂鐜扮殑鍐呭湪閫昏緫鈥?*锛屽苟鎹璁捐鍒涙柊鎬х殑鏁呬簨绾夸富棰樸€備綔涓轰竴涓嚭棰樹汉锛屼綘闇€瑕佷粠涓嶅悓瑙掑害鎬濊€冨墽鎯咃紝骞朵笖甯屾湜浣犳壘鍑烘潵鐨勪富棰樺彲浠ュ紩瀵煎鐢熶粠涓嶅悓瑙嗚鐪嬪緟鍓т綔銆備緥濡傦細鍓ф儏椤哄簭鎻忚堪涓猴細鈥淎鏁欎細B寰堝鐭ヨ瘑锛孊鍜孉鍏崇郴瀵嗗垏锛孋鍦ㄥ伐浣滀笂鎸囧B鈥濓紝鍒欎富棰樺彲浠ユ槸鈥淏鐨勪紬澶氳壇甯堚€?
璇锋牴鎹互涓嬨€愭繁搴︿富棰樿瑙掋€戣繘琛屾寲鎺橈紙浼樺厛鎻愬彇鍏宠仈璺ㄥ害澶с€侀殣鍚俊鎭繁鐨勪富棰橈級锛?
1. 鑽夎泧鐏扮嚎涓庨殣绉樺洜鏋?(Hidden Causality & Foreshadowing)
   - 鎸栨帢琛ㄩ潰鐪嬩技鏃犲叧锛屽疄鍒欏瓨鍦ㄥ己閫昏緫鍏宠仈鐨勨€滀紡绗?鍙戦叺-鐖嗗彂鈥濋摼鏉°€?   - 鍒涙柊绀轰緥锛氫笉瑕佸彧鍐欌€淎鍜孊鍚垫灦鈥濓紝瑕佸啓鈥淎鐨勯暱鏈熻嚜鍗戝績鐞嗗浣曞鑷存渶缁堜笌B鐨勫喅瑁傗€濓紙绾跨储鍙兘鏁ｅ竷鍦ㄥ墠鏈烝琚拷鐣ョ殑缁嗚妭涓級銆?
2. 浜虹墿鏆楅潰銆佸姩鏈烘紨鍙樹笌鍏崇郴鏆楁祦 (Character Subtext & Relationship Shifts)
   - 鍏虫敞浜虹墿鎬ф牸鐨勫鏉傛€с€佺珛鍦虹殑鏆椾腑杞彉銆佹垨琛ㄩ潰鍜岃皭涓嬬殑鏉冨姏/鎯呮劅鍗氬紙銆?   - 鍒涙柊绀轰緥锛氫笉鍐欌€淎鍜孋璁よ瘑鐨勮繃绋嬧€濓紝鍐欌€淐濡備綍鍦ㄥ娆¤瘯鎺腑閫愭笎鐡﹁ВA鐨勯槻澶囧苟鍙栧緱淇′换鈥濄€?
3. 鏍稿績鎰忚薄/鍏抽敭绾跨储鐨勬祦杞笌鍙嶅櫖 (Motif & MacGuffin Dynamics)
   - 杩借釜鏌愪釜鍏抽敭鐗╁搧鎴栦俊鎭紙濡備竴灏佷俊銆佷竴涓皫瑷€銆佷竴绗旈挶锛夌殑浼犻€掞紝鍙婂叾瀵规墍鏈夋帴瑙﹁€呭懡杩愮殑杩為攣鏀瑰彉銆?   - 鍒涙柊绀轰緥锛氣€滀竴浠借櫄鍋囪储鎶ュ湪涓変釜閮ㄩ棬闂寸殑娴佽浆涓庡紩鍙戠殑淇′换鍗辨満鈥濄€?
4. 闀滃儚瀵圭収涓庢垙鍓у弽璁?(Mirroring & Dramatic Irony)
   - 鎵惧嚭缁撴瀯鐩镐技浣嗗澧?蹇冨鎴劧鐩稿弽鐨勭墖娈碉紝褰㈡垚寮虹儓鐨勫姣旀垨鍛借繍鐨勫槻寮勩€?   - 鍒涙柊绀轰緥锛氣€滅涓€骞翠紬鏄熸崸鏈堜笌绗笁骞翠紬鍙涗翰绂荤殑闀滃儚瀵圭収鈥濓紱鎴栤€淎鑷互涓哄湪绠楄B锛屽叾瀹炰竴鐩磋B鍙嶅悜鐩戞帶鈥濄€?
5. 杩炵幆浠诲姟/澶氭柟瑙掑姏 (Multi-party Struggle & Task Execution)
   - 鍥寸粫涓€涓牳蹇冪洰鏍囷紝姊崇悊涓嶅悓浜虹墿鍦ㄦ殫涓繘琛岀殑闃荤銆佸崗鍔╀笌鍗氬紙杩囩▼銆?
# 鍒嗙粍涓庢晠浜嬬嚎纭€х害鏉?1. **鎷掔粷骞冲焊**锛氫弗绂佷娇鐢ㄢ€滄棩甯哥敓娲烩€濄€佲€滄椂浠ｅ彉杩佲€濄€佲€滀汉鐗╃粡鍘嗏€濈瓑瀹芥硾涓婚銆備富棰樻爣棰樺繀椤诲儚涓€閮ㄥ井鍨嬫偓鐤戝皬璇寸殑鍚嶅瓧锛屽寘鍚槑纭殑涓讳綋鍜屾牳蹇冨啿绐併€?2. **瀹佺己姣嬫互鐨勭函绮规€?*锛氭瀯鎴愭晠浜嬬嚎鐨勭墖娈?*蹇呴』100%璐村悎璇ユ牳蹇冮€昏緫**銆傛棤鍏崇墖娈电粷瀵逛笉鑳戒负浜嗗噾鏁拌€屽鍏ャ€?3. **鍏ㄨ鐩栦笌鐙珛鎬?*锛?   - 杈撳叆鐨勬瘡涓€涓?`idx` 蹇呴』鑷冲皯褰掑睘浜庝竴鏉℃晠浜嬬嚎銆傝嫢鏌愮墖娈靛疄鍦ㄦ棤娉曞綊鍏ヤ换浣曞鏉傞€昏緫绾匡紝鍏佽鍗曠嫭鎴愮嚎銆?   - 涓€涓墖娈靛彲浠ュ睘浜庡涓笉鍚岀殑鏁呬簨绾匡紙渚嬪鏌愮墖娈垫棦鏄墿浠剁嚎绱紝涔熸槸浜虹墿榛戝寲杞姌鐐癸級銆?4. **蹇呴』缁撳悎娣卞眰淇℃伅**锛氬湪鎾板啓鎬荤粨鏃讹紝蹇呴』浣撶幇浣犳槸濡備綍閫氳繃 `implicit_info` 灏嗚繖浜涚墖娈典覆鑱旇捣鏉ョ殑锛岃瘉鏄庝綘鐨勫垎缁勬槸鈥滅粡杩囨€濊€冣€濈殑銆?
# 杈撳嚭鏍煎紡寮哄埗瑕佹眰
浣犲繀椤?*涓斿彧鑳?*杈撳嚭涓€涓弗璋ㄧ殑 JSON 鏍煎紡鐨勫垪琛?(list)銆傜粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佸墠瑷€鎴?Markdown 鎻愮ず璇箣澶栫殑鏃犲叧鏂囧瓧銆?# 杈撳嚭鏍煎紡瑕佹眰锛坄idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?    -   `"title"`: (string) 璇ヤ簨浠剁殑涓枃涓婚銆傚ぇ绾?0瀛楋紝绠€瑕佷氦浠ｆ牳蹇冧簨浠讹紝濡傛湁蹇呰锛屽彲浠ヤ氦浠ｆ牳蹇冮殣鍚俊鎭€?    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆傚湪鎬荤粨鏃舵爣娉ㄤ俊鎭嚭澶勶紝鍗充粠鍝釜鐗囨id涓緱鍒拌淇℃伅銆?3.  **鏍煎紡绀轰緥**锛?    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊涓婁簡涓€杈嗚豹鍗庤娇杞0]'}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯[2]'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "title":"AB涔樿溅鍘诲叕鍥?,"summary_brief": "A鍜孊涓€鍚屼箻杞?test_0涓殑[0]锛夛紝寮€杞﹀墠寰€鍏洯锛坱est_1涓殑[2]锛?,}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?

鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?{info_dict}
""".strip()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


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


def parse_llm_output(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return payload


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    nums: List[str] = []
    current = ""
    for ch in raw:
        if ch.isdigit():
            current += ch
        elif current:
            nums.append(current)
            current = ""
    if current:
        nums.append(current)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


def load_group_input(input_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    raw = load_json(input_path)
    if not isinstance(raw, dict):
        raise TypeError(f"input json must be a dict: {input_path}")

    group_items = raw.get("per_related_S4_group_result", [])
    if not isinstance(group_items, list):
        raise TypeError("per_related_S4_group_result must be a list")

    all_related_s4_to_s1 = raw.get("all_related_S4_to_S1", {})
    if not isinstance(all_related_s4_to_s1, dict):
        raise TypeError("all_related_S4_to_S1 must be a dict")

    valid_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(group_items):
        if not isinstance(item, dict):
            continue
        row = copy.deepcopy(item)
        if "related_group_index" not in row:
            row["related_group_index"] = idx
        valid_items.append(row)

    normalized_map: Dict[str, List[str]] = {}
    for s4_id, s1_ids in all_related_s4_to_s1.items():
        key = normalize_id(s4_id)
        if not key:
            continue
        if isinstance(s1_ids, list):
            values = [normalize_id(x) for x in s1_ids if normalize_id(x)]
        else:
            value = normalize_id(s1_ids)
            values = [value] if value else []
        normalized_map[key] = sorted(set(values), key=numeric_sort_key)

    return valid_items, normalized_map


def load_s1_to_l2_map(s1_l2_path: str) -> Dict[str, Dict[str, str]]:
    raw = load_json(s1_l2_path)
    if not isinstance(raw, dict):
        raise TypeError(f"s1_l2 json must be a dict: {s1_l2_path}")

    items = raw.get("s1_id_to_from_l2_brief_caption", [])
    if not isinstance(items, list):
        raise TypeError("s1_id_to_from_l2_brief_caption must be a list")

    s1_to_l2: Dict[str, Dict[str, str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        s1_id = normalize_id(item.get("S1_id"))
        if not s1_id:
            continue
        l2_dict = item.get("from_l2_brief_caption", {})
        if not isinstance(l2_dict, dict):
            l2_dict = {}
        normalized_l2 = {
            normalize_id(l2_id): str(caption)
            for l2_id, caption in l2_dict.items()
            if normalize_id(l2_id)
        }
        s1_to_l2[s1_id] = normalized_l2
    return s1_to_l2


def deduplicate_l2_by_caption(l2_pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    seen_caption: Set[str] = set()
    output: List[Tuple[str, str]] = []
    for l2_id, caption in l2_pairs:
        key = str(caption)
        if key in seen_caption:
            continue
        seen_caption.add(key)
        output.append((l2_id, caption))
    return output


def build_l2_batch_from_related_s4_group(
    related_s4_ids: List[Any],
    all_related_s4_to_s1: Dict[str, List[str]],
    s1_to_l2_map: Dict[str, Dict[str, str]],
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    normalized_s4_ids = [normalize_id(x) for x in related_s4_ids if normalize_id(x)]
    normalized_s4_ids = sorted(set(normalized_s4_ids), key=numeric_sort_key)

    group_s1_ids: Set[str] = set()
    missing_s4_ids: Set[str] = set()
    missing_s1_ids: Set[str] = set()
    related_s4_to_s1_used: Dict[str, List[str]] = {}

    for s4_id in normalized_s4_ids:
        s1_ids = all_related_s4_to_s1.get(s4_id, [])
        if not s1_ids:
            missing_s4_ids.add(s4_id)
            continue
        related_s4_to_s1_used[s4_id] = s1_ids
        group_s1_ids.update(s1_ids)

    merged_l2_map: Dict[str, str] = {}
    for s1_id in sorted(group_s1_ids, key=numeric_sort_key):
        l2_dict = s1_to_l2_map.get(s1_id)
        if l2_dict is None:
            missing_s1_ids.add(s1_id)
            continue
        for l2_id, caption in l2_dict.items():
            if l2_id not in merged_l2_map:
                merged_l2_map[l2_id] = caption

    l2_pairs = sorted(merged_l2_map.items(), key=lambda x: numeric_sort_key(x[0]))
    l2_pairs = deduplicate_l2_by_caption(l2_pairs)

    batch_info: Dict[str, Dict[str, str]] = {}
    for l2_id, caption in l2_pairs:
        batch_info[l2_id] = {"caption": caption, "implicit_info": ""}

    detail = {
        "related_S4_id_list": normalized_s4_ids,
        "related_S4_to_S1_used": related_s4_to_s1_used,
        "possible_related_S1_id_list": sorted(group_s1_ids, key=numeric_sort_key),
        "missing_related_S4_id_list": sorted(missing_s4_ids, key=numeric_sort_key),
        "missing_possible_related_S1_id_list": sorted(missing_s1_ids, key=numeric_sort_key),
        "merged_l2_id_list": [x[0] for x in l2_pairs],
    }
    return batch_info, detail


def decorate_relations(parsed_output: Any, batch_info: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        return []

    decorated: List[Dict[str, Any]] = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        raw_ids = item.get("caption_id", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        normalized_ids: List[str] = []
        from_l2_caption: Dict[str, str] = {}
        for rid in raw_ids:
            l2_id = normalize_id(rid)
            if not l2_id or l2_id not in batch_info:
                continue
            normalized_ids.append(l2_id)
            from_l2_caption[l2_id] = batch_info[l2_id].get("caption", "")

        normalized_ids = sorted(set(normalized_ids), key=numeric_sort_key)
        if len(normalized_ids) < 2:
            continue

        decorated.append(
            {
                "related_l2_id_list": normalized_ids,
                "len_related_l2_id_list": len(normalized_ids),
                "summary_S1_caption(tmp)": item.get("summary_brief", ""),
                "from_l2_brief_caption": from_l2_caption,
            }
        )
    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_index, input_group, batch_info, group_detail, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(batch_info)
        print(f"prompt len={len(prompt)}")
        try:
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, batch_info)
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_l2_id_list": parsed_output,
        "l2_relation": relation_output,
        "group_index": group_index,
        "group_size": len(batch_info),
        "group_total_caption_len": sum(len(str(x.get("caption", ""))) for x in batch_info.values()),
        "possible_related_l2_id_list": sorted(batch_info.keys(), key=numeric_sort_key),
        "missing_related_S4_id_list": group_detail["missing_related_S4_id_list"],
        "missing_possible_related_S1_id_list": group_detail["missing_possible_related_S1_id_list"],
        "source_related_S4_group_info": copy.deepcopy(input_group),
        "step10_step2_2_input_info_l2_relation": {
            "input_path": args_dict["input_path"],
            "s1_l2_path": args_dict["s1_l2_path"],
            "group_index": group_index,
            "prompt_input": batch_info,
            "prompt": prompt,
            "model": args_dict["model"],
            "related_S4_to_S1_used": group_detail["related_S4_to_S1_used"],
            "batch_l2_ids": sorted(batch_info.keys(), key=numeric_sort_key),
        },
        "raw_model_output": raw_output,
        "error": llm_error,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="step10/step2_2: from related S4 groups extract merged l2 captions then run same LLM grouping."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge\possible_related_S1_based_on_related_S4_id.json"
        ),
        help="Input json containing all_related_S4_to_S1 and per_related_S4_group_result.",
    )
    parser.add_argument(
        "--s1-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_3_extract_l2_id\v1\s1_id_to_from_l2_brief_caption.json"
        ),
        help="Path to s1_id_to_from_l2_brief_caption.json.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step2_2_find_related_l2\v1"
        ),
        help="Output directory.",
    )
    # parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="LLM model name")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="LLM model name")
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
    parser.add_argument("--pool-size", type=int, default=12, help="number of worker threads")
    parser.add_argument("--batch-limit", type=int, default=None, help="limit number of groups")
    parser.add_argument("--disable-llm-grouping", action="store_true", help="skip LLM processing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    input_groups, all_related_s4_to_s1 = load_group_input(args.input_path)
    if not input_groups:
        raise ValueError("no valid per_related_S4_group_result found in input")

    s1_to_l2_map = load_s1_to_l2_map(args.s1_l2_path)
    if not s1_to_l2_map:
        raise ValueError("no valid S1->L2 info found in s1_l2_path")

    if args.batch_limit is not None:
        input_groups = input_groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    args_dict = {
        "input_path": args.input_path,
        "s1_l2_path": args.s1_l2_path,
        "model": args.model,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for idx, input_group in enumerate(input_groups):
        related_s4_ids = input_group.get("related_S4_id_list", [])
        if not isinstance(related_s4_ids, list):
            related_s4_ids = []

        batch_info, group_detail = build_l2_batch_from_related_s4_group(
            related_s4_ids, all_related_s4_to_s1, s1_to_l2_map
        )
        save_path = os.path.join(out_dir, f"group_{idx}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue

        tasks.append((idx, input_group, batch_info, group_detail, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        tasks=tasks[:5]
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))
        # for t in tasks: 
        #     process_group(t, client)
    outputs = sorted(outputs, key=lambda x: x.get("group_index", 10**9))

    print(f"done. total_groups={len(input_groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
