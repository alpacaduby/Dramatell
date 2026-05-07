import argparse
import json
import os
import sys
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import call_llm, get_long_path


DEFAULT_INPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step3_summary\v4_wo_merge_small_theme_refine"
)
DEFAULT_OUTPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
    r"\step6_summary_S3_to_S4\step1_summary"
)


def load_prompt_template() -> str:
    prompt_path = os.path.join(papth0, "prompt.txt")
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"prompt template not found: {prompt_path}")

    with open(prompt_path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if text.startswith("PROMPT_TEMPLATE ="):
        _, rhs = text.split("=", 1)
        text = rhs.strip()
        if text.startswith('"""') and text.endswith('""".strip()'):
            text = text[3 : -len('""".strip()')]
        elif text.startswith('"""') and text.endswith('"""'):
            text = text[3:-3]
    return text.strip()


PROMPT_TEMPLATE = load_prompt_template()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(normalize_text(item) for item in value)
    if isinstance(value, dict):
        return "".join(normalize_text(v) for v in value.values())
    return str(value)


def count_chars(value: Any) -> int:
    text = normalize_text(value)
    return sum(1 for ch in text if not ch.isspace())


def list_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for entry in os.scandir(get_long_path(input_dir)):
        if entry.is_file() and entry.name.endswith(".json"):
            files.append(os.path.join(input_dir, entry.name))
    files.sort()
    return files


def resolve_input_dir(input_dir: str, model: str) -> str:
    candidates: List[str] = []
    if input_dir.endswith(f"\\{model}"):
        candidates.append(input_dir)
    else:
        candidates.append(os.path.join(input_dir, model))
        candidates.append(input_dir)

    seen = set()
    for cand in candidates:
        cand_abs = os.path.abspath(cand)
        if cand_abs in seen:
            continue
        seen.add(cand_abs)
        if os.path.isdir(get_long_path(cand)) and list_json_files(cand):
            return cand
    raise FileNotFoundError(f"input dir not found: {input_dir}")


def get_summary_fields(data: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    summary_s3 = data.get("summary_S3", {}) or {}
    title = normalize_text(summary_s3.get("summary_S3_title", ""))
    caption = normalize_text(summary_s3.get("summary_S3_caption", ""))
    return title, caption, summary_s3


def parse_plain_text_output(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```text", "").replace("```", "").strip()
    return cleaned

def build_prompt(title: str, caption_list: str, target_chars: int):
    """
    鏍规嵁缁撴瀯鍖栨暟鎹敓鎴愯棰戞憳瑕丳rompt
    瑕佹眰锛氬叿浣撲笉妯＄硦 + 涓嶆紡浜嬩欢 + 鏋佸害绮剧畝銆佹棤澶氫綑淇グ + 闀垮害涓ユ牸鎺у埗
    杈撳嚭keywords浠呭寘鍚細implicit_info, key_objects
    """
    prompt_instructions = f"""
浣犳槸涓撲笟瑙嗛鍐呭鍒嗘瀽AI銆傝涓ユ牸鎸夎緭鍏ュ畬鎴愪袱椤逛换鍔★細鐢熸垚杩炶疮鎽樿锛坉escription锛夈€佹暣鍚堢粨鏋勫寲鍏抽敭璇嶏紙keywords锛夈€?
# 馃攽 杈撳叆鏍煎紡
- 杈撳叆 `caption_list` 涓哄瓧鍏革細{{"鐗囨ID": {{瀛楁}}}}锛宼itle涓烘憳瑕佷富绾夸俊鎭細{title}
- `caption_list`姣忎釜鐗囨鍥哄畾瀛楁锛?  鈥?`event`锛氫簨浠舵弿杩?  鈥?`implicit_info`锛氶殣鍚俊鎭?  鈥?`key_objects`锛氬叧閿墿浣?  鈥?`event_correlations`锛氫簨浠跺叧鑱?浼忕瑪

1. 鐢熸垚鎽樿
- 缁撳悎event鍜宨mplicit_info鐢熸垚鎽樿銆?- 娉ㄦ剰锛歟vent鍜宨mplicit_info姣忓彞璇濈粨灏惧彲鑳介檮甯﹀ [0] 杩欑被鏍囪瘑锛岃鍕垮垹闄ゃ€傚鏋滄憳瑕佷腑鐨勬煇涓€鍙ヨ瘽鍙傝€冧簡涓嶅悓鏉ユ簮鐨勪俊鎭紝鍒欑粨灏鹃渶瑕佹爣娉ㄦ墍鏈夊嚭澶勶紝鏍煎紡涓篬0,1]銆備緥濡傝鎽樿鍙傝€冧簡event涓殑鈥淎鎵撲簡B[0]銆傗€濆拰implicit_info涓殑鈥淎瀵笲蹇冩€€涓嶆弧[2]銆傗€濓紝鐢熸垚鐨勬憳瑕佷负锛欰瀵笲蹇冩€€涓嶆弧[0]锛屾墍浠鎵撲簡B[2]銆傝绫绘爣璇嗕唬琛ㄦ椂闂翠俊鎭紝鏁板瓧瓒婂皬锛屽搴斿唴瀹瑰湪鍓ф儏涓嚭鐜扮殑鏃堕棿瓒婃棭銆傚彲渚濇嵁姝ゆ爣璇嗚鑼冩⒊鐞嗘€荤粨鏂囨湰鐨勬椂闂撮『搴忋€?- **浠itle淇℃伅鐨勪负涓婚鎾板啓鎽樿锛屽拰涓婚鐩稿叧鐨勪簨浠跺彲浠ュ啓寰楁洿璇︾粏锛屽叾浠栧垯鍙互鏇寸畝鐣ョ敋鑷冲垹闄わ紝涓昏浠诲姟鏄氦浠ｆ竻妤氬拰涓婚鏈夊叧鐨勫墽鎯呫€?*濡傛灉浜嬩欢id1鍜宼itle鍏崇郴杈冨皬锛屼笖鍜屽叾浠栦竴浜涗簨浠讹紙濡俰d2锛夊叧绯昏緝涓虹揣瀵嗭紝鍒欐€荤粨鍚庡彞鏈彲鐢╗id1,id2]琛ㄧず銆?

# 馃摑 鎽樿鐢熸垚瑙勫垯
1. 瀛楁暟**涓ユ牸鎺у埗鍦?{wordcnt} 瀛楀乏鍙?*锛屽厑璁哥◢寰鍔犲瓧鏁帮紝浣嗗敖鍙兘淇濊瘉绠€娲併€?2. 淇濈暀鏍稿績浜嬪疄锛氬垹闄や笉蹇呰鐨勫舰瀹硅瘝銆佸満鏅覆鏌擄紝涓嶅啓姘涘洿绛夋棤鍏崇粏鑺傘€?3. 娉ㄦ剰锛?鐗囨ID*涓嶄竴瀹氳〃绀烘椂闂村厛鍚庨『搴忥紝缁撳悎event鍜宨mplicit_info涓彞瀛愭湯灏剧殑鏁板瓧鏍囪瘑鍒ゆ柇鏃堕棿锛屾暟瀛楄秺灏忎唬琛ㄦ椂闂磋秺鏃┿€?4. 鎻忚堪蹇呴』鍏蜂綋锛岀姝㈡ā绯婃鎷細
   绂佹鎶娿€孉鎵撲簡B銆嶅啓鎴愩€孉涓嶣鍐茬獊銆嶏紱绂佹鎶娿€岃祼閲戝垱鑽啅銆嶅啓鎴愩€岀粰浜堣祻璧愩€嶏紱蹇呴』鍐欐竻浜虹墿+鍔ㄤ綔锛屼緥濡俒A鎵撲簡B]锛屼笉鑳藉啓鎴怺B琚墦浜哴銆?5. 璇彞绱у噾绠€娲侊紝涓嶄娇鐢ㄩ暱淇グ鍙ワ紝涓嶆坊鍔犻澶栬仈鎯炽€?6. 涓嶉仐婕忓叧閿儏鑺傘€佸叧閿汉鐗┿€佸叧閿姩浣溿€佸叧閿粨鏋溿€?7. 鍙兘涓€涓簨浠剁偣鍦ㄥ涓墖娈典腑鍧囨湁鎻愬強锛岃浜嬩欢鐐瑰彧闇€瑕佸湪鎬荤粨涓彁鍙婁竴娆★紝娉ㄦ剰涓嶅悓浜嬩欢鐐圭殑鏃堕棿椤哄簭銆?8. 浠旂粏妫€鏌ユ槸鍚﹀瓨鍦ㄩ噸瑕佹儏鑺傞仐婕忥紝濡傛湁闇€瑕佽ˉ鍏呫€?9. 涓嶈閬楁紡浜嬩欢鐨勫墠鍥犲悗鏋滐紙濡傛湁浜や唬锛夛紝淇濊瘉閫昏緫鐨勬祦鐣呮€с€?

# 2. 鐢熸垚鏍囬锛坱itle锛?鐢熸垚鎽樿鍜岄殣鍚俊鎭殑鏍囬锛屾渶濂借兘绠€鐭氦浠ｆ牳蹇冧簨浠跺拰闅愬惈淇℃伅锛?0瀛楀乏鍙炽€?
杈撳嚭鐨勪俊鎭簲褰撲繚鎸佺湡瀹炴€э紝绗﹀悎杈撳叆鏂囨湰鐨勮涔夛紝涓嶅緱闅忔剰缂栭€犲拰姝洸銆?
# 鈿狅笍 杈撳嚭鏍煎紡
1. 鍙緭鍑?*鍚堟硶JSON**锛屼粎鍚?`"title"`銆?`"description"` 
3. 绾腑鏂囷紝鏃犱换浣曞浣欐枃瀛椼€佹敞閲?4. JSON鏍煎紡瑙勮寖锛屾棤鍙屽紩鍙烽敊璇€佹棤灏鹃€楀彿

# 馃挕 杈撳叆杈撳嚭绀轰緥
銆愯緭鍏ャ€?title: "搴风啓鐨囧笣椹惧穿锛屾柊甯濋泹姝?,
caption_list:{{
  "0": {{
    "event": "鐢婚潰浠ラ泹瀹圭洓鏀剧殑绾㈢墶涓逛笌椋炴獝缈樿鐨勫彜鍏稿娈垮壀褰辩紦缂撳睍寮€锛屾湵绾㈠澧欎笌閹忛噾娈垮畤浜ょ粐鍑烘祿閮佺殑娓呭姘涘洿锛屼即闅忕潃搴勯噸鏃佺櫧瀹ｅ憡搴风啓鐨囧笣椹惧穿锛屾柊甯濋泹姝ｆ寮忕户鎵跨殗浣嶏紝寮€鍚竻鏈濇柊涓€杞殗鏉冩洿杩璠0]銆?,
    "implicit_info": "鏂板笣鐧诲熀锛屾潈鍔涙洿杩箣闄匸0]",
    "key_objects": ["绾㈢墶涓?, "鍙ゅ吀寤虹瓚"],
    "event_correlations": ["鑳屾櫙閾哄灚锛氬紩鍑洪泹姝ｇ櫥鍩虹殑鍘嗗彶鑺傜偣"]
  }},
  "1": {{
    "event": "闅嗙澶氫笌骞寸竟灏ц韩鐫€鍒跺紡瀹樻湇骞惰偐娌挎眽鐧界帀鐭抽樁鐧讳笂澶拰娈匡紝姝ュ叆閲戠ⅶ杈夌厡鐨勬鍐匸2]锛涢泹姝ｅ笣韬潃鏄庨粍榫欒绔潗浜庨緳妞呬箣涓婏紝娈夸笅鏂囨鐧惧畼鏁撮綈鍒楅槦锛屼緷娆¤涓夊彥涔濇嫓涔嬬ぜ锛屽悜鏂板笣淇鏈濊春[3]銆?,
    "implicit_info": "浜屼汉鍦颁綅鏄捐但锛屾繁鍙楁柊甯濆€氶噸[2]",
    "key_objects": ["榫欐", "瀹樻湇"],
    "event_correlations": ["鎵挎帴澶у吀锛屽睍绀烘牳蹇冮噸鑷?]
  }}
}}

銆愯緭鍑恒€?{{
  "title": "闆嶆鐧诲熀锛岄殕绉戝涓庡勾缇瑰哀鍙楀€氶噸",
  "description": "绾㈢墶涓逛笌瀹鐐规槑娓呮湞鑳屾櫙锛屽悍鐔欓┚宕╅泹姝ｇ櫥鍩篬0]锛岄殕绉戝涓庡勾缇瑰哀鍏ユ锛屼簩浜烘繁鍙楁柊甯濆€氶噸[2]锛岄泹姝ｆ帴鍙楃櫨瀹樿绀糩3]銆?,
}}

# 馃寪 寰呭鐞嗘暟鎹?title: {title}
浜嬩欢鎻忚堪锛歿caption_list}

"""
    return prompt_instructions


def build_prompt(title: str, caption: str, target_chars: int) -> str:
    compression_prompt = f"""
浣犳槸涓€鍚嶅墽鎯呮憳瑕佸帇缂╁姪鎵嬨€傝鎶婅緭鍏ヤ腑鐨?summary_S3_title 涓?summary_S3_caption 铻嶅悎鍘嬬缉鎴愪竴娈典腑鏂囨憳瑕?S4銆?
瑕佹眰锛?1. S4 鍙緭鍑轰竴娈佃瘽锛屼笉瑕佸垎鐐癸紝涓嶈鏍囬锛屼笉瑕?JSON锛屼笉瑕佽В閲娿€?2. S4 瑕佽嚜鐒惰瀺鍚?title 鍜?caption 涓殑淇℃伅锛屼笉瑕佹満姊伴噸澶?title銆?3. 淇濈暀鍏抽敭浜虹墿銆佸叧閿簨浠躲€佸叧閿洜鏋溿€侀噸瑕佽浆鎶橈紝鍒犻櫎閲嶅琛ㄨ揪鍜屾瑕佷慨楗般€?4. 涓嶈缂栭€犺緭鍏ヤ腑娌℃湁鐨勪俊鎭€?5. 杈撳嚭灏介噺鎺у埗鍦?{target_chars} 瀛楀乏鍙筹紝鍙暐鏈夋诞鍔紝浣嗗簲鏄庢樉鐭簬鍘熸枃銆?6. 淇濈暀鍘熸枃涓殑鍏抽敭 id/鏃堕棿鏍囪淇℃伅銆?
summary_S3_title:
{title}

summary_S3_caption:
{caption}
""".strip()

    return compression_prompt


def build_passthrough_summary(title: str, caption: str) -> str:
    title = title.strip()
    caption = caption.strip()
    if title and caption:
        if caption.startswith(title):
            return caption
        if title.endswith(("銆?, "锛?, "锛?, ".", "!", "?", ";", "锛?, ":", "锛?, "]")):
            return f"{title}{caption}"
        return f"{title}銆倇caption}"
    return title or caption


def summarize_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        input_path,
        output_dir,
        model,
        api_key,
        base_url,
        should_compress,
        target_chars,
        source_chars,
        total_source_chars,
        final_target_chars,
        file_count,
    ) = task

    file_name = os.path.basename(input_path)
    save_path = os.path.join(output_dir, file_name)
    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    data = load_json(input_path)
    title, caption, summary_s3 = get_summary_fields(data)
    raw_output = ""
    prompt = ""

    if should_compress and source_chars > 0:
        prompt = build_prompt(title, caption, target_chars)
        client = OpenAI(api_key=api_key, base_url=base_url)
        raw_output = call_llm(client, model, prompt)
        summary_s4 = parse_plain_text_output(raw_output)
    else:
        summary_s4 = build_passthrough_summary(title, caption)

    out = {
        "summary_S4": summary_s4,
        "S3": summary_s3,
        "input_info_summary_S4": {
            "input_file_path": input_path,
            "input_file_name": file_name,
            "model": model,
            "source_title_chars": count_chars(title),
            "source_caption_chars": count_chars(caption),
            "source_chars": source_chars,
            "total_source_chars_W0": total_source_chars,
            "final_target_chars_W": final_target_chars,
            "target_chars": target_chars,
            "json_file_count": file_count,
            "should_compress": should_compress,
            "prompt_template": PROMPT_TEMPLATE,
            "prompt_full": prompt,
            "raw_model_output": raw_output,
        },
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert step5 summary_S3 files into step6 summary_S4 files."
    )
    parser.add_argument("--input-dir", type=str, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--target-total-chars", type=int, default=60000)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="LLM API key. Prefer OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL", "https://api.vectorengine.ai/v1"),
        help="LLM API base URL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("missing API key")

    resolved_input_dir = resolve_input_dir(args.input_dir, args.model)
    json_files = list_json_files(resolved_input_dir)
    if not json_files:
        raise FileNotFoundError(f"no json files found under: {resolved_input_dir}")

    selected_files = json_files[: args.batch_limit] if args.batch_limit else json_files
    file_infos: List[Dict[str, Any]] = []
    total_source_chars = 0

    for path in selected_files:
        data = load_json(path)
        title, caption, _ = get_summary_fields(data)
        source_chars = count_chars(title) + count_chars(caption)
        total_source_chars += source_chars
        file_infos.append(
            {
                "input_path": path,
                "file_name": os.path.basename(path),
                "source_chars": source_chars,
            }
        )

    file_count = len(file_infos)
    if file_count == 0:
        raise ValueError("no input files selected")

    should_compress = total_source_chars > args.target_total_chars
    if should_compress:
        compression_ratio = total_source_chars / args.target_total_chars
        for info in file_infos:
            info["target_chars"] = max(1, int(round(info["source_chars"] / compression_ratio)))
    else:
        compression_ratio = 1.0
        for info in file_infos:
            info["target_chars"] = info["source_chars"]

    output_dir = os.path.join(args.output_dir, f"target_total_chars_{args.target_total_chars}", args.model)
    os.makedirs(get_long_path(output_dir), exist_ok=True)

    tasks = [
        (
            info["input_path"],
            output_dir,
            args.model,
            args.api_key,
            args.base_url,
            should_compress,
            info["target_chars"],
            info["source_chars"],
            total_source_chars,
            args.target_total_chars,
            file_count,
        )
        for info in file_infos
    ]

    with Pool(args.pool_size) as pool:
        pool.map(summarize_one, tasks)

    stats = {
        "resolved_input_dir": resolved_input_dir,
        "output_dir": output_dir,
        "model": args.model,
        "json_file_count": file_count,
        "total_source_chars_W0": total_source_chars,
        "final_target_chars_W": args.target_total_chars,
        "should_compress": should_compress,
        "compression_ratio_R": compression_ratio,
        "avg_target_chars": sum(info["target_chars"] for info in file_infos) / file_count,
        "files": file_infos,
    }
    dump_json(os.path.join(output_dir, "_stats.json"), stats)

    print(f"resolved_input_dir: {resolved_input_dir}")
    print(f"json_file_count: {file_count}")
    print(f"total_source_chars_W0: {total_source_chars}")
    print(f"final_target_chars_W: {args.target_total_chars}")
    print(f"should_compress: {should_compress}")
    print(f"compression_ratio_R: {compression_ratio}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()
