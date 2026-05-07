import argparse
import copy
import json
import os
import re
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

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
浣犲皢鏀跺埌涓€缁勫彲鑳藉瓨鍦ㄨ涔夐噸鍙犵殑鏍囬 `previous_titles`锛屾瘡涓爣棰橀兘鏈夊敮涓€鐨?`title_id`銆?璇峰皢璇箟鐩稿悓鎴栭珮搴︾浉浼肩殑鏍囬鍚堝苟锛岃緭鍑烘洿绮剧偧鐨勬柊鏍囬锛屽苟缁欏嚭姣忎釜鏂版爣棰樺搴旂殑鏉ユ簮 title_id 鍒楄〃銆?
瑕佹眰锛?1. 浠呭仛鈥滃悎骞跺悓涔?杩戜箟鈥濓紝涓嶈寮曞叆鏂板墽鎯呫€?2. 淇濈暀鍘熸湁淇℃伅瑕嗙洊闈紝閬垮厤杩囧害鍒犲噺銆?3. 鏍囬浣跨敤涓枃锛岄伩鍏嶉噸澶嶃€?4. 杈撳嚭蹇呴』鏄悎娉?JSON锛屼笖鍙緭鍑?JSON銆?
杈撳嚭鏍煎紡锛堝繀椤讳弗鏍奸伒瀹堬級锛?[
  {{
    "merged_title": "鍚堝苟鍚庢柊鏍囬",
    "from_title_id": [1, 2, 3]
  }}
]

previous_titles:
{previous_titles}
""".strip()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def ensure_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        out = [normalize_id(x) for x in values]
        return [x for x in out if x]
    if values is None:
        return []
    value = normalize_id(values)
    return [value] if value else []


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()

    # start = cleaned.find("{")
    # end = cleaned.rfind("}")
    # if start != -1 and end != -1 and end >= start:
    #     return cleaned[start : end + 1]

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    return cleaned


def parse_llm_output(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return payload


def parse_merged_title_list(parsed: Any) -> List[Dict[str, Any]]:
    if not isinstance(parsed, list):
        return []

    out: List[Dict[str, Any]] = []
    seen = set()
    for item in parsed:
        if not isinstance(item, dict):
            continue
        merged_title = str(item.get("merged_title", "")).strip()
        raw_from = item.get("from_title_id", [])
        if not isinstance(raw_from, list):
            raw_from = [raw_from]

        from_ids: List[int] = []
        for x in raw_from:
            try:
                from_ids.append(int(x))
            except Exception:
                continue
        from_ids = sorted(set(from_ids))

        if not merged_title:
            continue

        key = (merged_title, tuple(from_ids))
        if key in seen:
            continue
        seen.add(key)
        out.append({"merged_title": merged_title, "from_title_id": from_ids})
    return out


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def load_related_s4_groups(path: str) -> List[Dict[str, Any]]:
    raw = load_json(path)
    if not isinstance(raw, list):
        raise TypeError(f"merged_related_S4_info must be list: {path}")

    groups: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        related_s4_ids = sorted(set(ensure_str_list(item.get("related_S4_id_list", []))), key=numeric_sort_key)
        groups.append(
            {
                "group_index": idx,
                "related_S4_id_list": related_s4_ids,
                "source_related_S4_group_info": copy.deepcopy(item),
            }
        )
    return groups


def load_s4_to_l2_map(path: str) -> Dict[str, List[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"s4->l2 json must be dict: {path}")
    mapping = raw.get("all_related_S4_to_l2", {})
    if not isinstance(mapping, dict):
        raise TypeError("all_related_S4_to_l2 must be dict")

    out: Dict[str, List[str]] = {}
    for s4_id, l2_ids in mapping.items():
        key = normalize_id(s4_id)
        if not key:
            continue
        out[key] = sorted(set(ensure_str_list(l2_ids)), key=numeric_sort_key)
    return out


def load_l2_title_map(path: str) -> Dict[str, List[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"l2 title json must be dict: {path}")

    items = raw.get("l2_id_to_title", [])
    if not isinstance(items, list):
        raise TypeError("l2_id_to_title must be list")

    out: Dict[str, List[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        l2_id = normalize_id(item.get("l2_id"))
        if not l2_id:
            continue
        titles = [str(x or "").strip() for x in item.get("title_list", []) if str(x or "").strip()]
        out[l2_id] = deduplicate_preserve_order(titles)
    return out


def load_l2_caption_map(path: str) -> Dict[str, str]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"l2 brief info json must be dict: {path}")

    info = raw.get("l2_brief_info", {})
    if not isinstance(info, dict):
        raise TypeError("l2_brief_info must be dict")

    out: Dict[str, str] = {}
    for l2_idx, item in info.items():
        key = normalize_id(l2_idx)
        if not key:
            continue
        caption = ""
        if isinstance(item, dict):
            caption = str(item.get("l2_brief_caption", "") or "")
        out[key] = caption
    return out


def build_group_titles(
    related_s4_ids: List[str],
    s4_to_l2_map: Dict[str, List[str]],
    l2_title_map: Dict[str, List[str]],
) -> Dict[str, Any]:
    merged_l2_ids: List[str] = []
    missing_s4_ids: List[str] = []
    for s4_id in related_s4_ids:
        l2_ids = s4_to_l2_map.get(s4_id, [])
        if not l2_ids:
            missing_s4_ids.append(s4_id)
            continue
        merged_l2_ids.extend(l2_ids)
    merged_l2_ids = sorted(set(merged_l2_ids), key=numeric_sort_key)

    title_to_l2_ids: Dict[str, List[str]] = {}
    for l2_id in merged_l2_ids:
        titles = l2_title_map.get(l2_id, [])
        for title in titles:
            if title not in title_to_l2_ids:
                title_to_l2_ids[title] = []
            title_to_l2_ids[title].append(l2_id)
    previous_titles = deduplicate_preserve_order(list(title_to_l2_ids.keys()))

    previous_title_items: List[Dict[str, Any]] = []
    for idx, title in enumerate(previous_titles, start=1):
        l2_ids = deduplicate_preserve_order(title_to_l2_ids.get(title, []))
        previous_title_items.append(
            {
                "title_id": idx,
                "title": title,
                "from_l2_id_list": l2_ids,
            }
        )

    return {
        "possible_related_l2_id_list": merged_l2_ids,
        "missing_related_S4_id_list": sorted(set(missing_s4_ids), key=numeric_sort_key),
        "previous_title_list": previous_titles,
        "previous_title_items": previous_title_items,
    }


def build_indexed_titles(previous_titles: List[str]) -> List[Dict[str, Any]]:
    indexed: List[Dict[str, Any]] = []
    for idx, title in enumerate(previous_titles, start=1):
        indexed.append({"title_id": idx, "title": title})
    return indexed


def get_prompt(previous_titles: List[str]) -> str:
    indexed_titles = build_indexed_titles(previous_titles)
    return PROMPT_TEMPLATE.format(previous_titles=indexed_titles)


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_info, group_titles_info, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    previous_title_list = group_titles_info["previous_title_list"]
    previous_title_items = group_titles_info.get("previous_title_items", [])
    title_id_to_item = {
        int(item["title_id"]): item
        for item in previous_title_items
        if isinstance(item, dict) and str(item.get("title_id", "")).isdigit()
    }
    prompt = ""
    prompt_len = 0
    raw_output: Optional[str] = None
    parsed_output: Any = {}
    merged_title_list: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None
    skip_reason: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(previous_title_list)
        prompt_len = len(prompt)
        print(
            f"group={group_info['group_index']}, title_count={len(previous_title_list)}, prompt_len={prompt_len}"
        )

        if prompt_len > args_dict["max_prompt_len"]:
            skip_reason = (
                f"prompt_len_exceeds_limit: prompt_len={prompt_len}, max_prompt_len={args_dict['max_prompt_len']}"
            )
            merged_title_list = []
            parsed_output = {}
        else:
            try:
                raw_output = call_llm(client, args_dict["model"], prompt)
                parsed_output = parse_llm_output(raw_output)
                merged_title_list = parse_merged_title_list(parsed_output)

                # enrich each merged title by mapping from_title_id -> l2 caption
                for row in merged_title_list:
                    from_ids = row.get("from_title_id", [])
                    if not isinstance(from_ids, list):
                        from_ids = []

                    from_title_items: List[Dict[str, Any]] = []
                    merged_l2_ids: List[str] = []
                    for tid in from_ids:
                        try:
                            tid_int = int(tid)
                        except Exception:
                            continue
                        item = title_id_to_item.get(tid_int)
                        if not item:
                            continue
                        from_title_items.append(copy.deepcopy(item))
                        merged_l2_ids.extend(item.get("from_l2_id_list", []))

                    merged_l2_ids = deduplicate_preserve_order(merged_l2_ids)
                    from_l2_caption = {
                        l2_id: args_dict["l2_caption_map"].get(l2_id, "")
                        for l2_id in merged_l2_ids
                    }

                    row["from_title_item"] = from_title_items
                    row["from_l2_id_list"] = merged_l2_ids
                    row["from_l2_caption"] = from_l2_caption
            except Exception as exc:
                llm_error = str(exc)

    out = {
        "group_index": group_info["group_index"],
        "related_S4_id_list": group_info["related_S4_id_list"],
        "possible_related_l2_id_list": group_titles_info["possible_related_l2_id_list"],
        "missing_related_S4_id_list": group_titles_info["missing_related_S4_id_list"],
        "previous_title_list": previous_title_list,
        "previous_title_item": previous_title_items,
        "merged_previous_title_list": merged_title_list,
        "step13_step1_3_input_info_brief_title": {
            "related_s4_path": args_dict["related_s4_path"],
            "s4_to_l2_path": args_dict["s4_to_l2_path"],
            "l2_title_path": args_dict["l2_title_path"],
            "l2_brief_info_path": args_dict["l2_brief_info_path"],
            "group_index": group_info["group_index"],
            "prompt": prompt,
            "prompt_len": prompt_len,
            "max_prompt_len": args_dict["max_prompt_len"],
            "model": args_dict["model"],
        },
        "is_skipped": bool(skip_reason),
        "skip_reason": skip_reason,
        "raw_model_output": raw_output,
        "parsed_model_output": parsed_output,
        "error": llm_error,
        "source_related_S4_group_info": copy.deepcopy(group_info["source_related_S4_group_info"]),
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="step13/step1_3: for each group, merge semantically similar previous titles by LLM."
    )
    parser.add_argument(
        "--related-s4-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step2_merge_group\chunk_size_40000_overlap_10000\v3\step2_sorted_by_first\step2_0.7_1.7_0.8\merged_related_S4_info.json"
        ),
    )
    parser.add_argument(
        "--s4-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge\possible_related_l2_based_on_related_S4_id.json"
        ),
    )
    parser.add_argument(
        "--l2-title-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_1_l2_title\v1\l2_id_to_title_up.json"
        ),
    )
    parser.add_argument(
        "--l2-brief-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step3_summary_l2brief_to_S1\step1_group\l2_brief\l2_brief_info.json"
        ),
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_3_brief_title\v1"
        ),
    )
    # parser.add_argument("--model", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument("--max-prompt-len", type=int, default=70000)
    parser.add_argument("--disable-llm-grouping", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    groups = load_related_s4_groups(args.related_s4_path)
    s4_to_l2_map = load_s4_to_l2_map(args.s4_to_l2_path)
    l2_title_map = load_l2_title_map(args.l2_title_path)
    l2_caption_map = load_l2_caption_map(args.l2_brief_info_path)

    if args.batch_limit is not None:
        groups = groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    args_dict = {
        "related_s4_path": args.related_s4_path,
        "s4_to_l2_path": args.s4_to_l2_path,
        "l2_title_path": args.l2_title_path,
        "l2_brief_info_path": args.l2_brief_info_path,
        "l2_caption_map": l2_caption_map,
        "model": args.model,
        "max_prompt_len": args.max_prompt_len,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for group in groups:
        group_titles_info = build_group_titles(group["related_S4_id_list"], s4_to_l2_map, l2_title_map)
        save_path = os.path.join(out_dir, f"group_{group['group_index']}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue
        
        print("len( group_titles_info['previous_title_list']):",len( group_titles_info['previous_title_list']))
        tasks.append((group, group_titles_info, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        worker = partial(process_group, client=client)
        # tasks=tasks[:5]
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))
        # for t in tasks: 
        #     process_group(t,client=client)

    outputs = sorted(outputs, key=lambda x: numeric_sort_key(x.get("group_index", "")))
    print(f"done. total_groups={len(groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
