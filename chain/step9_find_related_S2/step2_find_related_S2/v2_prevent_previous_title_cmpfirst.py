import argparse
import copy
import json
import os
import sys
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`鍜岀姝㈢敓鎴愮殑涓婚`prevent_titles`銆?
# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?
- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?
- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鐩磋鎻忚堪銆?
  - `implicit_info`: 璇ョ墖娈靛彲鑳介殣鍚殑淇℃伅銆?
- `prevent_titles` 鏄竴涓垪琛紝鍖呭惈鎵€鏈夌姝㈢敓鎴愮殑涓婚锛屾瘡涓富棰樻槸涓€涓瓧绗︿覆銆?
  
# 鏍稿績浠诲姟
# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夎棰戠墖娈电殑鏃堕棿绾夸笌鍐呭湪閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿锛屾暟瀛楄秺灏忥紝鏃堕棿瓒婃棭銆?
2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夋⒊鐞嗗苟鍒掑垎涓哄鏉?*缁煎悎鐨勬晠浜嬬嚎/閫昏緫閾?*銆?*瑕佹眰浜嬩欢閾剧殑鏃堕棿璺ㄥ害灏藉彲鑳藉ぇ锛屽泭鎷敖鍙兘澶氱殑淇℃伅锛屽嵆渚胯繖浜涗俊鎭寘鍚涓富棰樸€傚嵆濡傛灉涓や釜閫昏緫閾句箣闂磋繕瀛樺湪鍏崇郴锛屽垯鍙互杩涗竴姝ュ悎骞躲€?*浣嗘槸绂佹鐢熸垚prevent_titles涓瀹氱殑涓婚銆?* **浣?*蹇呴』浠庝互涓嬬淮搴?*杩涜鎸栨帢鍜屽垎缁勶紝涓ユ牸閬靛畧浠ヤ笅纭€ц姹傦細


    1锛夐暅鍍忕粨鏋勶細骞宠
    - 鏍稿績瀹氫箟锛?鎵惧嚭鍦ㄧ粨鏋勩€佸満鏅€佹儏鎰熴€佽寰嬫垨涓婚涓婄浉浼肩殑鐗囨锛屽皢瀹冧滑骞剁疆锛屼互褰㈡垚寮虹儓鐨勫懠搴旀晥鏋滐紝娣卞寲涓婚銆?
    - 鍏抽敭鐗瑰緛锛?
        缁撴瀯鐩镐技鎬э細 涓や釜鎴栧涓墖娈靛彲鑳藉彂鐢熷湪鐩镐技鐨勫湴鐐广€佹椂闂达紙濡傞兘鏄啲澶╋級锛屾垨鍖呭惈鐩镐技鐨勫姩浣?瀵硅瘽锛屾垨鑰呯浉浼肩殑浜虹墿鍏崇郴鎴栦簨浠跺彂灞曘€?
    - 绀轰緥鈥淎瀵笲鍜屽C鐨勬€佸害鐩镐技锛岄兘鏄厛濂藉悗鍧忊€?鈥淎缁忓巻鐨勫嚑浠朵簨鎯呴兘浣撶幇鍑哄ス鍧氶煣鐨勬€ф牸鈥?

    2锛夐暅鍍忕粨鏋勶細瀵圭収涓庡弽璁?
    - 鏍稿績瀹氫箟锛?鎵惧嚭鍦ㄧ粨鏋勩€佸満鏅€佹儏鎰熸垨涓婚涓婄浉鍙嶇殑鐗囨锛屽皢瀹冧滑骞剁疆锛屼互褰㈡垚寮虹儓鐨勫姣斻€佸懠搴旀垨鍙嶈鏁堟灉锛屾繁鍖栦富棰樸€?
    - 鍏抽敭鐗瑰緛锛?
        缁撴瀯鐩镐技鎬э細 涓や釜鎴栧涓墖娈靛彲鑳藉彂鐢熷湪鐩镐技鐨勫湴鐐广€佹椂闂达紙濡傞兘鏄啲澶╋級锛屾垨鍖呭惈鐩镐技鐨勫姩浣?瀵硅瘽锛屾垨鑰呯浉浼肩殑浜虹墿鍏崇郴鎴栦簨浠跺彂灞曘€?
        鍐呮兜宸紓鎬э細 灏界澶栭儴缁撴瀯鐩镐技锛屼絾浜虹墿鐨勫績澧冦€佸叧绯汇€佸澧冨嵈鍙戠敓浜嗗法澶у彉鍖栵紝浠庤€屼骇鐢熸垙鍓у紶鍔涖€?
    - 绀轰緥鈥滅涓€骞寸殑鍐ぉ鍜岀涓夊勾鐨勫啲澶╅兘寰堝瘨鍐凤紝绗竴骞村ぇ瀹堕綈鑱氫竴鍫傦紝绗笁骞村嵈娌″嚑涓汉鍥炲銆傗€?
    

    **鏁呬簨绾跨‖鎬х害鏉?*锛?
    - **涓ョ浣跨敤瀹芥硾涓婚**锛堝鏃朵唬宸ㄥ彉銆佸搴敓娲汇€佺ぞ浼氬彉杩佺瓑锛夛紝涓婚蹇呴』鍍忎笂杩扮ず渚嬩竴鏍峰叿浣撱€佹湁鏄庣‘鐨勪富浣撳拰璧板悜銆?
    - 鏁呬簨绾块摼鏉″簲灏藉彲鑳介暱涓斿畬鏁淬€備緥濡傦紝鍏充簬鈥滃鍐槬鈥濈殑鏁呬簨绾匡紝蹇呴』鎶婂ス娆鸿礋浜恒€佽鍛婂彂銆佽璐ｇ綒鐨勬墍鏈夌浉鍏崇墖娈靛叏閮ㄦ敹褰曪紝涓嶈兘鍙綏鍒椾竴鍗娿€傚鏋滀袱鏉＄嚎鏈夋繁搴︿氦闆嗭紝鍙互鍚堝苟涓轰竴涓洿瀹屾暣鐨勪富棰樸€?
    - 涓€涓墖娈靛彲褰掑睘澶氫釜涓嶅悓鐨勬晠浜嬬嚎锛堜緥濡傛煇鐗囨鏃㈠睘浜庣墿浠剁嚎锛屼篃灞炰簬浜虹墿鍏崇郴绾匡級锛屼竴鏉℃晠浜嬬嚎鍙寘鍚笉杩炵画鐨勭墖娈点€?

3.  鍑嗙‘鍒楀嚭鏋勬垚姣忔潯鏁呬簨绾跨殑鎵€鏈夌墖娈垫爣璇嗐€?
4.  涓烘瘡鏉℃晠浜嬬嚎鎾板啓鎬荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ュ垎缁勭殑鐗囨鏁帮紝閲嶇偣浜や唬鍓ф儏鑴夌粶锛岃鐩栨墍鏈夋牳蹇冩儏鑺?缁嗚妭+闅愬惈淇℃伅锛?*蹇呴』鏍囨敞瀵瑰簲鐗囨ID锛堝ID:xxx锛?*锛岃鍦ㄦ€荤粨涓槑纭偣鍑哄摢涓墖娈礽d瀵瑰簲鍝釜淇℃伅銆?
5.  纭繚杈撳叆鐨勬瘡涓€涓猧dx閮借鍒嗛厤缁欒嚦灏戜竴鏉℃晠浜嬬嚎锛屽鏋滄病鏈夊悎閫傜殑绾匡紝蹇呴』鍗曠嫭鎴愪竴鏉°€?
6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{a0:A蹇冩儏涓嶅ソ, a1:A鍦ㄨ彍甯傚満涔拌彍, a2:A鍜岃彍甯傚満鎽婁富鍚垫灦, a3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[a0,a1,a2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负a0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?
7. 娉ㄦ剰锛岃緭鍏info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?id_info鍖呭惈caption鍜宨mplicit_info銆傝繖浜涙枃鏈殑鍙ユ湯涓彲鑳芥湁鏁板瓧鏍囪瘑[0,1]銆傝繖浜涙暟瀛椾唬琛ㄤ簨浠跺彂鐢熺殑鏃堕棿锛屾暟瀛楄秺灏忔椂闂磋秺鏃┿€傝**鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝璇?*鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝鍙牴鎹甶dx杩涜鍒嗙被锛屽彧鏍规嵁idx杩涜鍒嗙被锛?

# 鍒嗙粍涓庢弿杩板己鍒惰鍒?
0.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€?
1.  **涓婚鍛藉悕瑙勫垯**锛氫富棰樺繀椤诲寘鍚叿浣撶殑浜虹墿/鐗╀欢/琛屼负璧板悜锛岀姝㈠娉涚缁熴€?
2.  **鐗囨鍖归厤瑙勫垯**锛氫粎淇濈暀璐村悎褰撳墠鏁呬簨绾夸富棰樼殑鐗囨锛屾棤鍏崇墖娈靛繀椤诲墧闄ゃ€?
3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?
    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?*
4.  **ID寮哄埗鏍￠獙瑙勫垯**锛?
    *   浠呬娇鐢╜info_dict`涓?*鐪熷疄瀛樺湪鐨勫瓧绗︿覆idx**锛屼弗绂佺敓鎴愪换浣曡緭鍏ヤ腑娌℃湁鐨勬爣璇嗐€?
    *   绂佹灏嗗瓧绗︿覆idx杞崲涓烘暟瀛椼€佺畝鍐欍€佹浛鎹㈠瓧绗︼紝蹇呴』瀹屽叏鍘熸牱澶嶅埗銆?

# 杈撳嚭鏍煎紡瑕佹眰锛坄idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?
1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?
2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?
    -   `"title"`: (string) 璇ヤ簨浠剁殑涓枃涓婚銆傚ぇ绾?0瀛楋紝绠€瑕佷氦浠ｆ牳蹇冧簨浠讹紝濡傛湁蹇呰锛屽彲浠ヤ氦浠ｆ牳蹇冮殣鍚俊鎭€?
    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆傚湪鎬荤粨鏃舵爣娉ㄤ俊鎭嚭澶勶紝鍗充粠鍝釜鐗囨id涓緱鍒拌淇℃伅銆?
3.  **鏍煎紡绀轰緥**锛?
    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊涓婁簡涓€杈嗚豹鍗庤娇杞0]'}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯[2]'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "title":"AB涔樿溅鍘诲叕鍥?,"summary_brief": "A鍜孊涓€鍚屼箻杞?test_0涓殑[0]锛夛紝寮€杞﹀墠寰€鍏洯锛坱est_1涓殑[2]锛?,}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?
5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?
6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?

鐜板湪锛岃澶勭悊浠ヤ笅鍐呭
`prevent_title`:
{prevent_title}
info_dict锛?
{info_dict}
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


def normalize_s2_id(value: Any) -> str:
    raw = str(value or "").strip()
    return raw


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = str(value or "").strip()
    nums = []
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


def get_prompt(info_dict: Dict[str, Dict[str, Any]],previous_titles: List[str]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict,prevent_title=previous_titles)


def load_s2_info_map(s2_info_path: str) -> Dict[str, Dict[str, Any]]:
    raw = load_json(s2_info_path)
    if not isinstance(raw, list):
        raise TypeError(f"S2_info.json must be a list: {s2_info_path}")

    s2_info_map: Dict[str, Dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        s2_id = normalize_s2_id(item.get("S2_id"))
        if not s2_id:
            continue
        s2_info_map[s2_id] = item
    return s2_info_map


def load_s2_previous_title_map(s2_title_path: str) -> Dict[str, List[str]]:
    raw = load_json(s2_title_path)
    if not isinstance(raw, dict):
        raise TypeError(f"s2 title json must be a dict: {s2_title_path}")

    items = raw.get("s2_id_to_title", [])
    if not isinstance(items, list):
        raise TypeError("s2_id_to_title must be a list")

    s2_title_map: Dict[str, List[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue

        s2_id = normalize_s2_id(item.get("S2_id"))
        if not s2_id:
            continue

        title_list = item.get("title_list", [])
        if not isinstance(title_list, list):
            title_list = [title_list]

        normalized_title_list: List[str] = []
        for title in title_list:
            title_str = str(title or "").strip()
            if title_str:
                normalized_title_list.append(title_str)
        if normalized_title_list:
            s2_title_map[s2_id] = normalized_title_list
        else:
            s2_title_map[s2_id] = []
    return s2_title_map


def load_input_groups(input_path: str) -> List[Dict[str, Any]]:
    raw = load_json(input_path)
    if not isinstance(raw, dict):
        raise TypeError(f"input json must be a dict: {input_path}")

    items = raw.get("per_related_S4_group_result", [])
    if not isinstance(items, list):
        raise TypeError("per_related_S4_group_result must be a list")

    valid_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        row = copy.deepcopy(item)
        if "related_group_index" not in row:
            row["related_group_index"] = idx
        valid_items.append(row)
    return valid_items


def map_summary_s2_for_prompt(
    batch_info: Dict[str, Dict[str, Any]],
    s2_previous_title_map: Dict[str, List[str]],
) -> Dict[str, Dict[str, Any]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    previous_titles=[]
    for s2_id, item in sorted(batch_info.items(), key=lambda x: numeric_sort_key(x[0])):
        keywords = item.get("summary_S2_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        info_dict[s2_id] = {
            "title": item.get("summary_S2_title", ""),
            "caption": item.get("summary_S2_caption", ""),
            "implicit_info": keywords.get("implicit_info", ""),
            # "previous_title": {
            #     s2_id: s2_previous_title_map.get(s2_id, [])
            # },
        }
        previous_titles.extend(s2_previous_title_map.get(s2_id, []))
    previous_titles=list(set(previous_titles))
    return info_dict,previous_titles


def build_batch_info_from_possible_s2_ids(
    possible_s2_ids: List[Any],
    s2_info_map: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    batch_info: Dict[str, Dict[str, Any]] = {}
    missing_ids: List[str] = []

    for raw_id in possible_s2_ids:
        s2_id = normalize_s2_id(raw_id)
        if not s2_id:
            continue
        if s2_id not in s2_info_map:
            missing_ids.append(s2_id)
            continue
        batch_info[s2_id] = s2_info_map[s2_id]

    return batch_info, sorted(set(missing_ids), key=numeric_sort_key)


def decorate_relations(
    parsed_output: Any,
    batch_raw_info: Dict[str, Dict[str, Any]],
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

        normalized_ids: List[str] = []
        from_title: Dict[str, Any] = {}
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_s1_ids: Dict[str, Any] = {}
        from_s1_caption: Dict[str, Any] = {}
        from_s1_keywords: Dict[str, Any] = {}
        from_s1_file: Dict[str, Any] = {}

        for rid in raw_ids:
            s2_id = normalize_s2_id(rid)
            if not s2_id or s2_id not in batch_raw_info:
                continue

            normalized_ids.append(s2_id)
            raw_item = batch_raw_info[s2_id]
            from_title[s2_id] = raw_item.get("summary_S2_title", "")
            from_caption[s2_id] = raw_item.get("summary_S2_caption", "")
            from_keywords[s2_id] = raw_item.get("summary_S2_keywords", {})
            from_s1_ids[s2_id] = raw_item.get("from_summary_S1_id_list", [])
            from_s1_caption[s2_id] = raw_item.get("from_summary_S1_caption", {})
            from_s1_keywords[s2_id] = raw_item.get("from_summary_S1_keywords", {})
            from_s1_file[s2_id] = raw_item.get("from_summary_S1_file", {})

        normalized_ids = sorted(set(normalized_ids), key=numeric_sort_key)
        if not normalized_ids:
            continue

        decorated.append(
            {
                "related_summary_S2_id_list": normalized_ids,
                "len_related_summary_S2_id_list": len(normalized_ids),
                "summary_S3_title(tmp)": item.get("title", ""),
                "summary_S3_caption(tmp)": item.get("summary_brief", ""),
                "from_summary_S2_title": from_title,
                "from_summary_S2_caption": from_caption,
                "from_summary_S2_keywords": from_keywords,
                "from_summary_S1_id_list": from_s1_ids,
                "from_summary_S1_caption": from_s1_caption,
                "from_summary_S1_keywords": from_s1_keywords,
                "from_summary_S1_file": from_s1_file,
            }
        )

    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_index, input_group, batch_info, missing_ids, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt_input,previous_titles = map_summary_s2_for_prompt(batch_info, args_dict["s2_previous_title_map"])
    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(prompt_input,previous_titles)
        print(f"prompt len={len(prompt)}")
        try:
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, batch_info)
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_summary_S2_id_list": parsed_output,
        'previous_S2_titles': previous_titles,
        "summary_S2_relation": relation_output,
        "group_index": group_index,
        "group_size": len(batch_info),
        "group_total_caption_len": sum(len(str(x.get("summary_S2_caption", ""))) for x in batch_info.values()),
        "possible_related_S2_id_list": sorted(batch_info.keys(), key=numeric_sort_key),
        "missing_possible_related_S2_id_list": missing_ids,
        "source_related_S4_group_info": copy.deepcopy(input_group),
        "step9_step2_input_info_summary_S2_relation": {
            "input_path": args_dict["input_path"],
            "s2_info_path": args_dict["s2_info_path"],
            "s2_previous_title_path": args_dict["s2_previous_title_path"],
            "group_index": group_index,
            "prompt_input": prompt_input,
            "prompt": prompt,
            "model": args_dict["model"],
            "batch_summary_S2_ids": sorted(batch_info.keys(), key=numeric_sort_key),
            "batch_summary_S2_info": copy.deepcopy(batch_info),
        },
        "raw_model_output": raw_output,
        "error": llm_error,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step9/step2: find related S2 groups inside each possible_related_S2_id_list")
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step1_find_possible_related_S2_based_on_related_S4_id\possible_related_S2_based_on_related_S4_id.json"
        ),
        help="Input json containing per_related_S4_group_result.",
    )
    parser.add_argument(
        "--s2-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step5_summary_S2_to_S3\step0_preprocess_S2\S2_info.json"
        ),
        help="Path to S2_info.json.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step2_find_related_S2\v2_prevent_previous_title_cmpfirst"
        ),
        help="Output directory.",
    )
    parser.add_argument(
        "--s2-previous-title-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step9_find_related_S2\step1_2_extract_S2_title\v1\s2_id_to_title_up.json"
        ),
        help="Path to S2_id -> previous title mapping json.",
    )
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest", help="LLM model name")
    # parser.add_argument("--model", type=str, default="gemini-3.1-pro-preview", help="LLM model name")
    # parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="LLM model name")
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

    input_groups = load_input_groups(args.input_path)
    if not input_groups:
        raise ValueError("no valid per_related_S4_group_result found in input")

    s2_info_map = load_s2_info_map(args.s2_info_path)
    if not s2_info_map:
        raise ValueError("no valid S2 info found in S2_info.json")

    s2_previous_title_map = load_s2_previous_title_map(args.s2_previous_title_path)

    if args.batch_limit is not None:
        input_groups = input_groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    args_dict = {
        "input_path": args.input_path,
        "s2_info_path": args.s2_info_path,
        "s2_previous_title_path": args.s2_previous_title_path,
        "s2_previous_title_map": s2_previous_title_map,
        "model": args.model,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for idx, input_group in enumerate(input_groups):
        possible_s2_ids = input_group.get("possible_related_S2_id_list", [])
        if not isinstance(possible_s2_ids, list):
            possible_s2_ids = []

        batch_info, missing_ids = build_batch_info_from_possible_s2_ids(possible_s2_ids, s2_info_map)
        save_path = os.path.join(out_dir, f"group_{idx}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue

        tasks.append((idx, input_group, batch_info, missing_ids, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        tasks=tasks[:5]
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))
        # for worker in tasks:
        #     outputs.append(process_group(worker, client=client))

    outputs = sorted(outputs, key=lambda x: x.get("group_index", 10**9))

    print(f"done. total_groups={len(input_groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
