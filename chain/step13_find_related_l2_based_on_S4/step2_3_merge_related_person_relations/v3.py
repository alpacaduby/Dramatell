import argparse
import copy
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
浣犱細鏀跺埌涓€缁勪汉鐗╁叧绯汇€佷汉鐗╁懡杩愩€佷汉鐗╂€ф牸鍙樺寲鐩稿叧鐨勬爣棰樸€備綘鐨勪换鍔℃槸鎶娾€滆涔夊熀鏈竴鑷达紝鎻忚堪鍚屼竴缁勪汉鐗╁叧绯荤嚎/鍛借繍绾?鎬ф牸婕斿彉绾库€濈殑缁勬爣棰樺垎鍒板悓涓€缁勩€?鍒ゅ畾蹇呴』涓ユ牸锛?1. 蹇呴』鏄悓涓€缁勬牳蹇冧汉鐗╋紝鎴栭珮搴﹂噸鍚堢殑浜虹墿鍏崇郴銆?2. 蹇呴』鎻忚堪鍚屼竴鏉″叧绯荤嚎/鍛借繍绾?鎬ф牸婕斿彉绾匡紝鑰屼笉鍙槸閮藉睘浜庡悓涓€澶у墽鎯呫€?3. 涓嶈兘鍥犱负閮芥彁鍒板悓涓€浜虹墿銆佸悓涓€鏃舵湡銆佸悓涓€瀹枟鑳屾櫙灏卞悎骞躲€?4. 濡傛灉涓嶇‘瀹氾紝瀹佸彲涓嶈鍚堝苟銆?5. 姣忎釜 title_id 蹇呴』涓斿彧鑳藉嚭鐜颁竴娆°€?6. 杈撳嚭鏃跺彧鑳戒娇鐢ㄨ緭鍏ラ噷鐪熷疄瀛樺湪鐨?title_id銆?
杈撳叆鏍囬鍒楄〃锛?{title_items}

璇峰彧杈撳嚭鍚堟硶 JSON锛屾牸寮忓涓嬶細
[
  {{
    "group_title": "杩欑粍鏍囬鐨勬鎷€у悕绉帮紝鍙畝鐭?,
    "title_id_list": [1, 2, 3]
  }}
]
""".strip()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def id_sort_key(value: str) -> Tuple[int, Any]:
    text = normalize_text(value)
    if text.isdigit():
        return 0, int(text)
    nums = re.findall(r"\d+", text)
    if nums:
        return 1, int(nums[-1]), text
    return 2, text


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        raw_list = values
    elif values in (None, ""):
        raw_list = []
    else:
        raw_list = [values]

    out: List[str] = []
    seen: Set[str] = set()
    for value in raw_list:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return sorted(out, key=id_sort_key)


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def collect_group_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    files: List[str] = []
    for cur_root, _, names in os.walk(root):
        for name in names:
            if name.startswith("group_") and name.endswith(".json"):
                files.append(os.path.join(cur_root, name))
    return sorted(files)


def extract_related_l3_items(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)
    related_l3_id_list = data.get("related_l3_id_list", [])
    if not isinstance(related_l3_id_list, list):
        return []

    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(related_l3_id_list):
        if not isinstance(item, dict):
            continue

        title = normalize_text(item.get("title", ""))
        caption_id = normalize_id_list(item.get("caption_id", []))
        summary_brief = normalize_text(item.get("summary_brief", ""))
        if not title:
            continue

        out.append(
            {
                "title": title,
                "caption_id": caption_id,
                "summary_brief": summary_brief,
                "source_file": path,
                "source_index": idx,
                "raw_item": copy.deepcopy(item),
            }
        )
    return out


def merge_exact_title_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for item in items:
        title = item["title"]
        bucket = grouped.setdefault(
            title,
            {
                "title": title,
                "caption_id_set": set(),
                "summary_brief_list": [],
                "source_items": [],
            },
        )
        bucket["caption_id_set"].update(item.get("caption_id", []))
        summary_brief = normalize_text(item.get("summary_brief", ""))
        if summary_brief:
            bucket["summary_brief_list"].append(summary_brief)
        bucket["source_items"].append(item)

    merged: List[Dict[str, Any]] = []
    for title, bucket in grouped.items():
        merged.append(
            {
                "title": title,
                "caption_id": sorted(bucket["caption_id_set"], key=id_sort_key),
                "summary_brief_list": deduplicate_preserve_order(bucket["summary_brief_list"]),
                "source_items": bucket["source_items"],
                "source_item_count": len(bucket["source_items"]),
            }
        )
    merged.sort(key=lambda x: x["title"])
    return merged


def extract_json_payload(text: str) -> str:
    cleaned = normalize_text(text)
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


def parse_json_like(text: str) -> Tuple[Any, bool, Optional[str], str]:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload), True, None, payload
    except Exception as exc:
        return None, False, str(exc), payload


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def build_batch_prompt(batch_items: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for idx, item in enumerate(batch_items, start=1):
        lines.append(f'{idx}. title="{item["title"]}"')
    return PROMPT_TEMPLATE.format(title_items="\n".join(lines))


def validate_batch_groups(parsed_output: Any, batch_items: List[Dict[str, Any]]) -> Tuple[List[List[int]], Dict[str, Any]]:
    debug_info: Dict[str, Any] = {
        "input_item_count": len(batch_items),
        "is_list": isinstance(parsed_output, list),
        "duplicate_title_ids": [],
        "invalid_title_ids": [],
        "missing_title_ids_filled_as_singleton": [],
    }
    if not isinstance(parsed_output, list):
        raise TypeError("LLM output must be a list")

    valid_ids = set(range(1, len(batch_items) + 1))
    seen: Set[int] = set()
    duplicate_ids: Set[int] = set()
    invalid_ids: Set[Any] = set()
    out: List[List[int]] = []

    for item in parsed_output:
        if not isinstance(item, dict):
            continue
        raw_ids = item.get("title_id_list", [])
        if not isinstance(raw_ids, list):
            continue

        group_ids: List[int] = []
        for value in raw_ids:
            try:
                title_id = int(value)
            except Exception:
                invalid_ids.add(str(value))
                continue
            if title_id not in valid_ids:
                invalid_ids.add(title_id)
                continue
            if title_id in group_ids:
                continue
            group_ids.append(title_id)

        if not group_ids:
            continue

        overlap = seen.intersection(group_ids)
        if overlap:
            duplicate_ids.update(overlap)
        seen.update(group_ids)
        out.append(group_ids)

    missing = sorted(valid_ids - seen)
    for title_id in missing:
        out.append([title_id])

    debug_info["duplicate_title_ids"] = sorted(duplicate_ids)
    debug_info["invalid_title_ids"] = sorted(invalid_ids, key=lambda x: str(x))
    debug_info["missing_title_ids_filled_as_singleton"] = missing
    debug_info["validated_group_count"] = len(out)
    return out, debug_info


def run_single_batch(
    exact_merged_items: List[Dict[str, Any]],
    client: Optional[OpenAI],
    model: str,
    disable_llm: bool,
) -> Dict[str, Any]:
    batch_items = exact_merged_items
    prompt = build_batch_prompt(batch_items)

    if disable_llm:
        title_groups = [[item["title"]] for item in batch_items]
        similar_title_l3_ids: List[Dict[str, Any]] = []
        for item in batch_items:
            similar_title_l3_ids.append(
                {
                    "titles": [item["title"]],
                    "related_l3_ids": item["caption_id"],
                }
            )
        return {
            "batch_index": 0,
            "batch_mode": "all_in_one",
            "batch_size": -1,
            "actual_batch_item_count": len(batch_items),
            "prompt_len": len(prompt),
            "parse_status": {
                "disable_llm": True,
                "json_parse_success": True,
                "validation_success": True,
            },
            "raw_model_output": None,
            "json_payload_candidate": None,
            "parsed_model_output": [],
            "parse_error": None,
            "validation_error": None,
            "validation_debug": {
                "input_item_count": len(batch_items),
                "validated_group_count": len(title_groups),
            },
            "title_groups": title_groups,
            "similar_title_l3_ids": similar_title_l3_ids,
        }

    if client is None:
        raise ValueError("client is required when LLM clustering is enabled")

    raw_output = call_llm(client, model, prompt)
    parsed_output, parse_success, parse_error, json_payload_candidate = parse_json_like(raw_output)

    validation_success = False
    validation_error: Optional[str] = None
    validation_debug: Dict[str, Any] = {}
    title_groups: List[List[str]] = []
    similar_title_l3_ids: List[Dict[str, Any]] = []

    if parse_success:
        try:
            group_ids, validation_debug = validate_batch_groups(parsed_output, batch_items)
            validation_success = True
            for group in group_ids:
                related_titles: List[str] = []
                related_caption_ids: List[str] = []
                for idx in group:
                    cur_item = batch_items[idx - 1]
                    related_titles.append(cur_item["title"])
                    related_caption_ids.extend(cur_item["caption_id"])
                title_groups.append(related_titles)
                similar_title_l3_ids.append(
                    {
                        "titles": related_titles,
                        "related_l3_ids": deduplicate_preserve_order(related_caption_ids),
                    }
                )
        except Exception as exc:
            validation_error = str(exc)

    return {
        "batch_index": 0,
        "batch_mode": "all_in_one",
        "batch_size": -1,
        "actual_batch_item_count": len(batch_items),
        "prompt_len": len(prompt),
        "parse_status": {
            "disable_llm": False,
            "json_parse_success": parse_success,
            "validation_success": validation_success,
        },
        "raw_model_output": raw_output,
        "json_payload_candidate": json_payload_candidate,
        "parsed_model_output": parsed_output if parse_success else None,
        "parse_error": parse_error,
        "validation_error": validation_error,
        "validation_debug": validation_debug,
        "title_groups": title_groups,
        "similar_title_l3_ids": similar_title_l3_ids,
        "prompt": prompt,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge semantically similar person-related l3 titles in one single LLM batch."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_2_find_related_l3\v1_short_with_brief_title_personfirst_refine\gemini-3.1-pro-preview"
        ),
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v3\similar_title_l3_ids_person"
        ),
    )
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--disable-llm", action="store_true")
    return parser.parse_args()


def is_valid_existing_result(data: Any) -> bool:
    if not isinstance(data, dict):
        return False

    meta = data.get("meta", {})
    llm_result_debug = data.get("llm_result_debug", {})
    batch_outputs = data.get("batch_outputs", [])
    final_similar_title_l3_ids = data.get("final_similar_title_l3_ids", [])
    final_title_groups = data.get("final_title_groups", [])

    if not isinstance(meta, dict):
        return False
    if not isinstance(llm_result_debug, dict):
        return False
    if not isinstance(batch_outputs, list) or len(batch_outputs) != 1:
        return False
    if not isinstance(final_similar_title_l3_ids, list):
        return False
    if not isinstance(final_title_groups, list):
        return False

    parse_status = llm_result_debug.get("parse_status", {})
    if not isinstance(parse_status, dict):
        return False

    disable_llm = bool(meta.get("disable_llm", False))
    if not disable_llm:
        if not parse_status.get("json_parse_success", False):
            return False
        if not parse_status.get("validation_success", False):
            return False
        if llm_result_debug.get("parse_error") not in (None, ""):
            return False
        if llm_result_debug.get("validation_error") not in (None, ""):
            return False

    for item in final_similar_title_l3_ids:
        if not isinstance(item, dict):
            return False
        titles = item.get("titles", [])
        related_l3_ids = item.get("related_l3_ids", [])
        if not isinstance(titles, list) or not titles:
            return False
        if not isinstance(related_l3_ids, list):
            return False
        if any(not normalize_text(x) for x in titles):
            return False
        if any(not normalize_text(x) for x in related_l3_ids):
            return False

    for group in final_title_groups:
        if not isinstance(group, list) or not group:
            return False
        if any(not normalize_text(x) for x in group):
            return False

    return True


def main() -> None:
    args = parse_args()
    client: Optional[OpenAI] = None
    if not args.disable_llm:
        client = init_openai_client(args.api_key, args.base_url)

    args.save_path = os.path.join(args.save_path, args.model + ".json")

    group_files = collect_group_files(args.input_dir)
    if not group_files:
        raise ValueError(f"no group_*.json found under: {args.input_dir}")

    all_items: List[Dict[str, Any]] = []
    for path in group_files:
        all_items.extend(extract_related_l3_items(path))
    if not all_items:
        raise ValueError("no valid related_l3_id_list items found")

    exact_merged_items = merge_exact_title_items(all_items)
    if os.path.exists(get_long_path(args.save_path)):
        existing_result = load_json(args.save_path)
        if is_valid_existing_result(existing_result):
            print(f"reuse existing valid result: {args.save_path}")
            print(f"group_file_count={len(group_files)}")
            print(f"raw_item_count={len(all_items)}")
            print(f"exact_title_count={len(exact_merged_items)}")
            print("batch_size_fixed=-1")
            return

    batch_output = run_single_batch(
        exact_merged_items=exact_merged_items,
        client=client,
        model=args.model,
        disable_llm=args.disable_llm,
    )

    result = {
        "meta": {
            "input_dir": args.input_dir,
            "save_path": args.save_path,
            "model": args.model,
            "disable_llm": args.disable_llm,
            "group_file_count": len(group_files),
            "raw_item_count": len(all_items),
            "exact_title_count": len(exact_merged_items),
            "batch_size": -1,
            "batch_mode": "all_in_one",
        },
        "input_snapshot": {
            "exact_merged_items": exact_merged_items,
        },
        "llm_result_debug": {
            "raw_model_output": batch_output.get("raw_model_output"),
            "json_payload_candidate": batch_output.get("json_payload_candidate"),
            "parsed_model_output": batch_output.get("parsed_model_output"),
            "parse_status": batch_output.get("parse_status"),
            "parse_error": batch_output.get("parse_error"),
            "validation_error": batch_output.get("validation_error"),
            "validation_debug": batch_output.get("validation_debug"),
        },
        "batch_outputs": [batch_output],
        "final_similar_title_l3_ids": batch_output.get("similar_title_l3_ids", []),
        "final_title_groups": batch_output.get("title_groups", []),
    }

    dump_json(args.save_path, result)
    print(f"group_file_count={len(group_files)}")
    print(f"raw_item_count={len(all_items)}")
    print(f"exact_title_count={len(exact_merged_items)}")
    print("batch_size_fixed=-1")
    print(f"json_parse_success={batch_output['parse_status']['json_parse_success']}")
    print(f"validation_success={batch_output['parse_status']['validation_success']}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
