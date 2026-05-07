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
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict` 鍜岀姝㈢敓鎴愮殑鍘嗗彶涓婚 `prevent_title`銆?
# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{idx: id_info}`銆?- `idx` 鏄€欓€?S1 鐨?id锛屽繀椤诲師鏍蜂娇鐢紝绂佹鏀瑰啓銆?- `id_info` 鍙兘鍖呭惈锛?  - `caption`: 璇?S1 鐨勬憳瑕佸唴瀹广€?  - `implicit_info`: 璇?S1 鐨勯殣鍚俊鎭€?- `prevent_title` 鏄竴涓瓧绗︿覆鍒楄〃锛岃〃绀鸿繖浜涗富棰樺凡缁忓湪鍘嗗彶缁撴灉涓嚭鐜拌繃锛屾湰娆′笉瑕佸啀鐢熸垚杩欎簺涓婚銆?
# 鏍稿績浠诲姟
璇峰湪杩欎簺鍊欓€?S1 涓紝鎵惧嚭褰兼楂樺害鐩稿叧銆佸彲缁勬垚鍚屼竴鏉℃洿楂樺眰浜嬩欢閾剧殑 S1 缁勩€?
瑕佹眰锛?1. 鍙牴鎹彁渚涚殑鍐呭鍒ゆ柇锛屼笉寮曞叆澶栭儴淇℃伅銆?2. 鍒嗙粍灏介噺瀹屾暣锛屼絾缁勫唴鎵€鏈?S1 蹇呴』閮界湡姝ｈ创鍚堝悓涓€涓婚銆?3. 鍚屼竴涓?S1 鍙互鍦ㄥ涓富棰樹腑澶嶇敤锛屽鏋滅‘瀹炲悓鏃舵湇鍔′簬澶氫釜浜嬩欢閾俱€?4. 濡傛灉鏌愪釜鍊欓€?S1 娌℃湁鍚堥€傜殑鍏宠仈瀵硅薄锛屼笉蹇呭己琛屽悎骞躲€?5. 姣忎釜杈撳嚭鍒嗙粍鑷冲皯鍖呭惈 2 涓?S1銆?6. 涓ョ鐢熸垚涓?`prevent_title` 璇箟閲嶅銆佷粎鎹㈣〃杩扮殑涓婚銆?7. 杈撳嚭蹇呴』鏄弗鏍?JSON list锛屼笉瑕佽緭鍑鸿В閲婃枃瀛椼€?
# 杈撳嚭鏍煎紡
[
  {
    "caption_id": ["12", "18"],
    "summary_brief": "涓€鍙ョ畝娲佷腑鏂囷紝鎬荤粨杩欑粍 S1 鍏卞悓瀵瑰簲鐨勬洿楂樺眰浜嬩欢閾撅紝骞跺敖閲忕偣鏄庡叧閿俊鎭潵婧?
  }
]

鐜板湪璇峰鐞嗕互涓嬪唴瀹癸細
`prevent_title`:
{prevent_title}

`info_dict`:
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


def normalize_s1_id(value: Any) -> str:
    return str(value or "").strip()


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


def get_prompt(info_dict: Dict[str, Dict[str, Any]], previous_titles: List[str]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict, prevent_title=previous_titles)


def load_s1_info_map(s1_info_path: str) -> Dict[str, Dict[str, Any]]:
    raw = load_json(s1_info_path)
    if not isinstance(raw, list):
        raise TypeError(f"S1_info.json must be a list: {s1_info_path}")

    s1_info_map: Dict[str, Dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        s1_id = normalize_s1_id(item.get("S1_id"))
        if not s1_id:
            continue
        s1_info_map[s1_id] = item
    return s1_info_map


def load_s1_previous_title_map(s1_title_path: str) -> Dict[str, List[str]]:
    raw = load_json(s1_title_path)
    if not isinstance(raw, dict):
        raise TypeError(f"s1 title json must be a dict: {s1_title_path}")

    items = raw.get("s1_id_to_title", [])
    if not isinstance(items, list):
        raise TypeError("s1_id_to_title must be a list")

    s1_title_map: Dict[str, List[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue

        s1_id = normalize_s1_id(item.get("S1_id"))
        if not s1_id:
            continue

        title_list = item.get("title_list", [])
        if not isinstance(title_list, list):
            title_list = [title_list]

        normalized_title_list: List[str] = []
        for title in title_list:
            title_str = str(title or "").strip()
            if title_str:
                normalized_title_list.append(title_str)
        s1_title_map[s1_id] = normalized_title_list
    return s1_title_map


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


def map_summary_s1_for_prompt(
    batch_info: Dict[str, Dict[str, Any]],
    s1_previous_title_map: Dict[str, List[str]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    previous_titles: List[str] = []

    for s1_id, item in sorted(batch_info.items(), key=lambda x: numeric_sort_key(x[0])):
        keywords = item.get("summary_S1_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        info_dict[s1_id] = {
            "caption": item.get("summary_S1_caption", ""),
            "implicit_info": keywords.get("implicit_info", ""),
        }
        previous_titles.extend(s1_previous_title_map.get(s1_id, []))

    previous_titles = sorted(set(previous_titles))
    return info_dict, previous_titles


def build_batch_info_from_possible_s1_ids(
    possible_s1_ids: List[Any],
    s1_info_map: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    batch_info: Dict[str, Dict[str, Any]] = {}
    missing_ids: List[str] = []

    for raw_id in possible_s1_ids:
        s1_id = normalize_s1_id(raw_id)
        if not s1_id:
            continue
        if s1_id not in s1_info_map:
            missing_ids.append(s1_id)
            continue
        batch_info[s1_id] = s1_info_map[s1_id]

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
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_title_list: Dict[str, Any] = {}
        from_l2_brief_caption: Dict[str, Any] = {}
        from_l2_brief_caption_id: Dict[str, Any] = {}
        from_l2_id_map: Dict[str, Any] = {}

        for rid in raw_ids:
            s1_id = normalize_s1_id(rid)
            if not s1_id or s1_id not in batch_raw_info:
                continue

            normalized_ids.append(s1_id)
            raw_item = batch_raw_info[s1_id]
            from_caption[s1_id] = raw_item.get("summary_S1_caption", "")
            from_keywords[s1_id] = raw_item.get("summary_S1_keywords", {})
            from_title_list[s1_id] = raw_item.get("summary_S1_title_list", [])
            from_l2_brief_caption[s1_id] = raw_item.get("from_l2_brief_caption", {})
            from_l2_brief_caption_id[s1_id] = raw_item.get("from_l2_brief_caption_id", [])
            from_l2_id_map[s1_id] = raw_item.get("from_l2_id_map", {})

        normalized_ids = sorted(set(normalized_ids), key=numeric_sort_key)
        if len(normalized_ids) < 2:
            continue

        decorated.append(
            {
                "related_summary_S1_id_list": normalized_ids,
                "len_related_summary_S1_id_list": len(normalized_ids),
                "summary_S2_caption(tmp)": item.get("summary_brief", ""),
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_title_list": from_title_list,
                "from_l2_brief_caption": from_l2_brief_caption,
                "from_l2_brief_caption_id": from_l2_brief_caption_id,
                "from_l2_id_map": from_l2_id_map,
            }
        )

    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_index, input_group, batch_info, missing_ids, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt_input, previous_titles = map_summary_s1_for_prompt(batch_info, args_dict["s1_previous_title_map"])
    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(prompt_input, previous_titles)
        print(f"prompt len={len(prompt)}")
        try:
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, batch_info)
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_summary_S1_id_list": parsed_output,
        "previous_S1_titles": previous_titles,
        "S1_relation": relation_output,
        "group_index": group_index,
        "group_size": len(batch_info),
        "group_total_caption_len": sum(len(str(x.get("summary_S1_caption", ""))) for x in batch_info.values()),
        "possible_related_S1_id_list": sorted(batch_info.keys(), key=numeric_sort_key),
        "missing_possible_related_S1_id_list": missing_ids,
        "source_related_S4_group_info": copy.deepcopy(input_group),
        "step10_step2_input_info_summary_S1_relation": {
            "input_path": args_dict["input_path"],
            "s1_info_path": args_dict["s1_info_path"],
            "s1_previous_title_path": args_dict["s1_previous_title_path"],
            "group_index": group_index,
            "prompt_input": prompt_input,
            "prompt": prompt,
            "model": args_dict["model"],
            "batch_summary_S1_ids": sorted(batch_info.keys(), key=numeric_sort_key),
            "batch_summary_S1_info": copy.deepcopy(batch_info),
        },
        "raw_model_output": raw_output,
        "error": llm_error,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="step10/step2: find related S1 groups inside each possible_related_S1_id_list with previous-title avoidance"
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge\possible_related_S1_based_on_related_S4_id.json"
        ),
        help="Input json containing per_related_S4_group_result.",
    )
    parser.add_argument(
        "--s1-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json"
        ),
        help="Path to S1_info.json.",
    )
    parser.add_argument(
        "--s1-previous-title-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_2_extract_S1_title\v1\s1_id_to_title_up.json"
        ),
        help="Path to S1_id -> previous title mapping json.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step2_find_related_S1\v2_prevent_previous_title"
        ),
        help="Output directory.",
    )
    parser.add_argument("--model", type=str, default="gemini-3.1-pro-preview", help="LLM model name")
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

    s1_info_map = load_s1_info_map(args.s1_info_path)
    if not s1_info_map:
        raise ValueError("no valid S1 info found in S1_info.json")

    s1_previous_title_map = load_s1_previous_title_map(args.s1_previous_title_path)

    if args.batch_limit is not None:
        input_groups = input_groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    args_dict = {
        "input_path": args.input_path,
        "s1_info_path": args.s1_info_path,
        "s1_previous_title_path": args.s1_previous_title_path,
        "s1_previous_title_map": s1_previous_title_map,
        "model": args.model,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for idx, input_group in enumerate(input_groups):
        possible_s1_ids = input_group.get("possible_related_S1_id_list", [])
        if not isinstance(possible_s1_ids, list):
            possible_s1_ids = []

        batch_info, missing_ids = build_batch_info_from_possible_s1_ids(possible_s1_ids, s1_info_map)
        save_path = os.path.join(out_dir, f"group_{idx}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue

        tasks.append((idx, input_group, batch_info, missing_ids, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))

    outputs = sorted(outputs, key=lambda x: x.get("group_index", 10**9))

    print(f"done. total_groups={len(input_groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
