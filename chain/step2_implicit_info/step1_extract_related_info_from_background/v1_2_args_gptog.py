import argparse
import json
import os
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


def get_prompt(caption_text, background_list, background_id_list):
    """
    缁勭粐鐢ㄤ簬鎶藉彇鑳屾櫙淇℃伅鐨勬彁绀鸿瘝銆?    鍘熷鎻愮ず璇嶅唴瀹逛繚鎸佷笉鍙橈紝閬垮厤褰卞搷绾夸笂鏁堟灉銆?    """
    prompt = f'''
# Role & Objective
浣犵殑浠诲姟鏄牴鎹?閫氶『缁撴灉鍖栫殑鑳屾櫙淇℃伅鐗囨(Background List)*锛屽垽鏂笌褰撳墠绠€瑕佸瓧骞曠墖娈?Caption)鐩稿叧鐨勮儗鏅俊鎭紝骞惰繘琛屾彁鐐煎拰绮剧偧銆?
# Analysis Steps (鍒嗘瀽姝ラ)

1. **鐩稿叧鎬у垽鏂?Relevance Check)**
   璇烽€愪竴妫€鏌?background_list 涓殑姣忔潯淇℃伅鏄惁涓巆aption 鐩稿叧銆?   - **鏃堕棿鑳屾櫙鐩稿叧**锛氫俊鎭墖娈典腑鐨勬椂闂淬€佹椂鏈熸垨鏃朵唬鑳屾櫙锛屾槸鍚﹀褰撳墠瀛楀箷鐨勪簨浠舵湁甯姪 -> 濡傛灉鏈夊府鍔╋紝浣滀负鐩稿叧淇℃伅淇濈暀銆?   - **绌洪棿鍦烘櫙鐩稿叧**锛氫俊鎭墖娈典腑鐨勫湴鐐广€佸満鏅垨绌洪棿甯冨眬锛屾槸鍚﹀褰撳墠瀛楀箷鐨勪簨浠舵湁甯姪 -> 濡傛灉鏈夊府鍔╋紝浣滀负鐩稿叧淇℃伅淇濈暀銆?   - **浜嬩欢鍙戝睍绾跨储**锛氫俊鎭墖娈典腑鎻愬埌鐨勫墠鍥犲悗鏋溿€佷簨浠剁嚎绱㈡垨浜虹墿鐘舵€佺瓑鑳屾櫙锛屾槸鍚﹁兘甯姪鐞嗚В褰撳墠瀛楀箷 -> 濡傛灉鏈夊府鍔╋紝浣滀负鐩稿叧淇℃伅淇濈暀銆?   涓嶈鍥犱负鑳屾櫙淇℃伅涓庡綋鍓嶅瓧骞曟病鏈夌洿鎺ユ枃瀛楅噸鍚堝氨鍒ゆ柇涓烘棤鍏炽€?   **杈撳嚭鐨勭浉鍏宠儗鏅俊鎭殑id鍙兘浠庝笅闈㈢粰浣犵殑background Id List涓€夋嫨id锛屽鏋滄棤鐩稿叧鑳屾櫙鍒欑┖杩斿洖[]銆?*

2. **鎻愮偧涓庣簿鐐?(Extraction & Refinement)**
   瀵逛簬绗竴姝ュ垽瀹氫负鐩稿叧鐨勮儗鏅俊鎭細
   - 璇锋彁鍙栧叾涓 caption 鏈€鏈夊府鍔╃殑鏍稿績鑳屾櫙淇℃伅銆?   - **閬垮厤鍟板棪**锛氫笉瑕佺畝鍗曞杩板師濮嬫枃鏈紝鑰屾槸鎻愮偧鎴愮畝鐭€佹竻鏅般€佷俊鎭瘑搴﹂珮鐨勮鍙ャ€?   - **闀垮害鎺у埗**锛歚related_info` 鍐呭鎺у埗鍦?*50瀛椾互鍐?*銆?
# Current Inputs (褰撳墠杈撳叆)
**Caption (褰撳墠绠€瑕佸瓧骞?**: "{caption_text}"
**Background List (鑳屾櫙鍒楄〃)**: {background_list}
*(鏍煎紡绀烘剰: {{background_id: "鑳屾櫙鎻忚堪鏂囨湰"}})*
**Background Id List  (鑳屾櫙鍙€塱d鍒楄〃):{background_id_list}**

# Output Format Requirements
1.  浠呰繑鍥炰弗鏍煎悎娉曠殑 JSON List銆?2.  List 涓瘡涓厓绱犳牸寮忓涓嬶細
    [
        {{
            "background_id": "鑳屾櫙ID(蹇呴』鏉ヨ嚜缁欏畾ID鍒楄〃)",
            "related_info": "鎻愮偧鍚庣殑鐩稿叧鑳屾櫙淇℃伅(50瀛椾互鍐?"
        }}
    ]
3.  **濡傛灉娌℃湁浠讳綍鐩稿叧鑳屾櫙淇℃伅锛岀洿鎺ヨ繑鍥炵┖鏁扮粍 `[]`銆?*
4.  涓嶈杈撳嚭 Markdown 鏍囪锛屼笉瑕佸寘瑁?```json锛屽彧杈撳嚭绾?JSON銆?
璇峰紑濮嬪垎鏋愬苟杩斿洖缁撴灉銆?'''
    return prompt


# def chat_gpt_gemini(client, model_name, question):
#     """璋冪敤妯″瀷鎺ュ彛骞跺杩斿洖鏂囨湰鍋氬熀纭€娓呮礂銆?""
#     content = [{"type": "text", "text": question}]
#     response = client.chat.completions.create(
#         model=model_name,
#         messages=[{"role": "user", "content": content}],
#     )
#     result = response.choices[0].message.content or ""
#     result = result.strip().replace("```json", "").replace("```", "")
#     return result.strip()


def safe_parse_model_output(output):
    """
    瀹夊叏瑙ｆ瀽妯″瀷杈撳嚭锛屽彧鎺ュ彈 JSON list銆?    瑙ｆ瀽澶辫触鏃朵繚鐣欏師濮嬪瓧绗︿覆锛岄伩鍏嶄娇鐢?eval銆?    """
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return output

    if isinstance(parsed, list):
        return parsed
    return output


def enrich_related_background_info(parsed_output, useful_bg):
    """涓鸿В鏋愭垚鍔熺殑缁撴灉琛ュ厖 background_caption 瀛楁銆?""
    if not isinstance(parsed_output, list):
        return parsed_output

    enriched_items = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        background_id = item.get("background_id")
        related_info = item.get("related_info")

        if background_id not in useful_bg:
            continue

        enriched_item = {
            "background_id": background_id,
            "related_info": related_info,
            "background_caption": useful_bg[background_id],
        }
        enriched_items.append(enriched_item)

    return enriched_items


def parse_l4_number_from_key(key):
    """浠?L2/L3 key 涓彁鍙?L4 缂栧彿銆?""
    delimiter = detect_key_delimiter(key)
    prefix = key.split(delimiter)[0]
    if "-" not in prefix:
        raise ValueError(f"Unsupported key format: {key}")
    return int(prefix.split("-")[-1])


def detect_key_delimiter(key):
    """鍏煎鏃ф暟鎹腑鐨勪笉鍚屽垎闅旂銆?""
    if "_" in key:
        return "_"
    if "^^" in key:
        return "^^"
    raise ValueError(f"Unsupported key delimiter: {key}")


def build_l3_index_by_l4(data_l3):
    """
    棰勬瀯寤?L4 -> L3 鑳屾櫙绱㈠紩锛岄伩鍏嶆瘡涓?L2 鍏ㄩ噺鎵弿 data_l3銆?    """
    index = {}
    for key, caption in data_l3.items():
        l4_number = parse_l4_number_from_key(key)
        bucket = index.setdefault(l4_number, {})
        bucket[key] = caption
    return index


def collect_background_context(key, data_l4, l3_index_by_l4):
    """
    涓哄崟涓?L2 鏀堕泦鍏堕檮杩戠殑 L4 涓?L3 鑳屾櫙淇℃伅銆?    褰撳墠閫昏緫淇濇寔涓庡師鑴氭湰涓€鑷达細鍙?[l4_id - 1, l4_id, l4_id + 1]銆?    """
    l4_id = parse_l4_number_from_key(key)
    l4_background_list = {}
    l4_background_id_list = []
    l3_background_list = {}
    l3_background_id_list = []

    # for offset in range(-1, 2):
    for offset in range(-2, 3):
        current_l4_number = l4_id + offset
        if current_l4_number < 0:
            continue

        current_l4_id = f"L4-{current_l4_number}"
        if current_l4_id not in data_l4:
            continue

        l4_background_list[current_l4_id] = data_l4[current_l4_id]
        l4_background_id_list.append(current_l4_id)

        l3_bucket = l3_index_by_l4.get(current_l4_number, {})
        for l3_key, l3_caption in l3_bucket.items():
            l3_background_list[l3_key] = l3_caption
            l3_background_id_list.append(l3_key)

    return (
        l3_background_list,
        l4_background_list,
        l3_background_id_list,
        l4_background_id_list,
    )


def summary_sub_event(inp):
    """澶勭悊鍗曟潯 L2 瀛楀箷锛屾彁鍙栫浉鍏宠儗鏅俊鎭€?""
    (
        key,
        caption_l2,
        l3_background_list,
        l4_background_list,
        save_path,
        model,
        l4_detail_path,
        l3_detail_path,
        l2_brief_path,
        client,
        l4_background_id_list,
        l3_background_id_list,
        tag,
    ) = inp

    if os.path.exists(save_path):
        return

    if tag == "l3":
        useful_bg = l3_background_list
        useful_id = l3_background_id_list
    elif tag == "l4":
        useful_bg = l4_background_list
        useful_id = l4_background_id_list
    else:
        raise ValueError(f"Unsupported background tag: {tag}")

    question = get_prompt(caption_l2, useful_bg, useful_id)
    print(
        f"processing: {os.path.basename(save_path)}, prompt_length: {len(question)}"
    )

    output = call_llm(client, model, question)
    parsed_output = safe_parse_model_output(output)
    ans = enrich_related_background_info(parsed_output, useful_bg)

    data = {
        "l2_brief_caption": caption_l2,
        "l2_brief_related_background_info": ans,
        "l2_brief_related_background_info_input_info": {
            "promt": get_prompt(" ", " ", ""),
            "l4_detial_path": l4_detail_path,
            "l3_detail_path": l3_detail_path,
            "l2_brief_path": l2_brief_path,
            "l4_detail_background": l4_background_list,
            "l3_detail_background": l3_background_list,
            "l4_background_id_list": l4_background_id_list,
            "l3_background_id_list": l3_background_id_list,
            "background_tag": tag,
        },
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


# def get_long_path(path):
#     """鍦?Windows 涓嬭ˉ榻愰暱璺緞鍓嶇紑銆?""
#     abs_path = os.path.abspath(path)
#     if os.name == "nt":
#         return f"\\\\?\\{abs_path}"
#     return abs_path


def main():
    parser = argparse.ArgumentParser(description="浜嬩欢鍒嗘瀽瑙ｆ瀽鍣?)
    parser.add_argument(
        "--api-key",
        default="",
        help="OpenAI API key",
    )
    parser.add_argument(
        "--l2_brief_path",
        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_brief.json",
        help="L2 绠€瑕佸瓧骞曡矾寰?,
    )
    parser.add_argument(
        "--l3_detail_path",
        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail.json",
        help="L3 璇︾粏瀛楀箷璺緞",
    )
    parser.add_argument(
        "--l4_detail_path",
        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l4_detail.json",
        help="L4 璇︾粏瀛楀箷璺緞",
    )
    parser.add_argument(
        "--output-dir",
        default=r"causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2",
        help="杈撳嚭鐩綍",
    )
    parser.add_argument(
        "--tag",
        default="l3",
        help="浣跨敤鍝竴绾ц儗鏅紝鏀寔 l3 / l4",
    )
    parser.add_argument(
        "--base-url",
        default="https://api.pumpkinaigc.online/v1/",
        help="API base url",
    )
    parser.add_argument(
        "--model",
        default="gemini-3-pro-preview",
        help="妯″瀷鍚嶇О",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="骞跺彂绾跨▼鏁?,
    )
    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    args.output_dir = os.path.join(args.output_dir, args.tag, args.model)
    args.output_dir = get_long_path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(get_long_path(args.l3_detail_path), "r", encoding="utf-8") as fr:
        data_l3 = json.load(fr)
    with open(get_long_path(args.l4_detail_path), "r", encoding="utf-8") as fr:
        data_l4 = json.load(fr)
    with open(get_long_path(args.l2_brief_path), "r", encoding="utf-8") as fr:
        data_l2 = json.load(fr)

    l3_index_by_l4 = build_l3_index_by_l4(data_l3)

    batch = []
    batch_all = []
    for key, caption_l2 in data_l2.items():
        (
            l3_background_list,
            l4_background_list,
            l3_background_id_list,
            l4_background_id_list,
        ) = collect_background_context(key, data_l4, l3_index_by_l4)

        save_path = os.path.join(args.output_dir, key + ".json")
        task = (
            key,
            caption_l2,
            l3_background_list,
            l4_background_list,
            save_path,
            args.model,
            args.l4_detail_path,
            args.l3_detail_path,
            args.l2_brief_path,
            client,
            l4_background_id_list,
            l3_background_id_list,
            args.tag,
        )
        batch_all.append(task)

        if not os.path.exists(save_path):
            batch.append(task)

    print(f"total_tasks: {len(batch_all)}, pending_tasks: {len(batch)}")

    # batch=batch[:40]+batch[200:220]+batch[500:520]
    
    with Pool(args.max_workers) as pool:
        pool.map(summary_sub_event, batch)


if __name__ == "__main__":
    main()
