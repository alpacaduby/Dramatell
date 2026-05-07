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
浣犱細鏀跺埌涓€涓璞″瓧鍏?`object_info_dict`銆傛牸寮忎负{{obj: [id1,id2]}}
浠ｈ〃 obj 鍜?id1,id2 鐗囨鏈夊叧锛屽叾涓?[id1,id2] 鏄?obj 鐨勬潵婧愮墖娈点€?
浠诲姟锛?1. 鍒ゆ柇杩欎簺 key_objects 涓紝鏄惁鏈変竴浜涘璞″疄闄呬笂鎸囩殑鏄悓涓€涓笢瑗挎垨鍚屼竴绫诲叿浣撶墿浠躲€?2. 鍏佽鍚堝苟杩戜箟銆佸埆绉般€佺畝绉般€佷織绉般€佷笂涓嬩綅涓槑鏄炬寚鍚戝悓涓€瀹炰綋鐨勮〃杈俱€?3. 濡傛灉涓や釜璇嶄笉鏄悓涓€涓叿浣撲笢瑗匡紝绂佹鍚堝苟銆?4. 姣忎釜 object 蹇呴』涓斿彧鑳藉嚭鐜板湪涓€涓垎缁勯噷銆?5. 鑻ユ煇涓?object 娌℃湁鍚屼箟瀵硅薄锛屼篃蹇呴』鍗曠嫭淇濈暀涓轰竴缁勩€?
杈撳嚭鏍煎紡鍙兘鏄悎娉?JSON list锛?[
  {{
    "merged_object": "鍚堝苟鍚庣殑浠ｈ〃瀵硅薄鍚?,
    "same_meaning_objects": ["瀵硅薄A", "瀵硅薄B"]
  }}
]

杈撳叆锛?{object_info_dict}
""".strip()


FORMAT_FIX_PROMPT_TEMPLATE = """
You will receive a raw model output `raw_output` and the only valid object names `valid_object_names`.

Convert `raw_output` into a strict JSON list with this exact schema:
[
  {{
    "merged_object": "one representative object name",
    "same_meaning_objects": ["object_a", "object_b"]
  }}
]

Rules:
1. Output JSON list only.
2. Every value in `same_meaning_objects` must come from `valid_object_names`.
3. Do not invent, rewrite, abbreviate, or normalize object names.
4. Every valid object must appear exactly once across the whole list.
5. If an object has no synonym, keep it as a singleton group.
6. `merged_object` should preferably be one real object name from that group.

valid_object_names:
{valid_object_names}

raw_output:
{raw_output}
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


def ensure_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        raw = values
    elif values is None:
        raw = []
    else:
        raw = [values]

    out: List[str] = []
    seen: Set[str] = set()
    for value in raw:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_text(value)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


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
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def sort_object_info_map(object_info_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return dict(sorted(object_info_map.items(), key=lambda x: x[0]))


def build_object_info_map(input_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    object_info_map: Dict[str, Dict[str, Any]] = {}

    matched_items = input_data.get("key_object_to_title_matches", [])
    if not isinstance(matched_items, list):
        raise TypeError("key_object_to_title_matches must be a list")

    for item in matched_items:
        if not isinstance(item, dict):
            continue
        key_object = normalize_text(item.get("key_object"))
        if not key_object:
            continue
        source_l2_id_list = ensure_str_list(item.get("source_l2_id_list", []))
        matched_titles = item.get("matched_titles", [])
        if not isinstance(matched_titles, list):
            matched_titles = []
        object_info_map[key_object] = {
            "key_object": key_object,
            "source_l2_id_list": sorted(set(source_l2_id_list), key=numeric_sort_key),
            "source_l2_id_count": len(set(source_l2_id_list)),
            "matched_titles": copy.deepcopy(matched_titles),
            "matched_title_count": int(item.get("matched_title_count", len(matched_titles)) or 0),
            "from_matched_titles": True,
        }

    unmatched_items = input_data.get("unmatched_key_objects", [])
    if not isinstance(unmatched_items, list):
        raise TypeError("unmatched_key_objects must be a list")

    for item in unmatched_items:
        if not isinstance(item, dict):
            continue
        key_object = normalize_text(item.get("key_object"))
        l2_id = normalize_text(item.get("l2_id"))
        if not key_object:
            continue

        row = object_info_map.setdefault(
            key_object,
            {
                "key_object": key_object,
                "source_l2_id_list": [],
                "source_l2_id_count": 0,
                "matched_titles": [],
                "matched_title_count": 0,
                "from_matched_titles": False,
            },
        )
        if l2_id:
            row["source_l2_id_list"] = deduplicate_preserve_order(row["source_l2_id_list"] + [l2_id])
            row["source_l2_id_list"] = sorted(row["source_l2_id_list"], key=numeric_sort_key)
            row["source_l2_id_count"] = len(row["source_l2_id_list"])

    return sort_object_info_map(object_info_map)


def build_prompt_input(object_info_map: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    prompt_input: Dict[str, List[str]] = {}
    for key_object, item in object_info_map.items():
        prompt_input[key_object] = item.get("source_l2_id_list", [])
    return prompt_input


def get_prompt(object_info_dict: Dict[str, List[str]]) -> str:
    return PROMPT_TEMPLATE.format(object_info_dict=object_info_dict)


def get_format_fix_prompt(raw_output: str, valid_object_names: List[str]) -> str:
    return FORMAT_FIX_PROMPT_TEMPLATE.format(
        raw_output=raw_output,
        valid_object_names=valid_object_names,
    )


def merge_object_info_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_object_names: List[str] = []
    all_source_l2_ids: List[str] = []
    for row in rows:
        all_object_names.append(normalize_text(row.get("key_object", "")))
        all_source_l2_ids.extend(ensure_str_list(row.get("source_l2_id_list", [])))

    source_l2_id_list = sorted(set(all_source_l2_ids), key=numeric_sort_key)
    merged_object = next((x for x in all_object_names if x), "")
    return {
        "merged_object": merged_object,
        "same_meaning_objects": deduplicate_preserve_order([x for x in all_object_names if x]),
        "source_l2_id_list": source_l2_id_list,
        "source_l2_id_count": len(source_l2_id_list),
        "reason": "singleton",
    }


def build_singleton_groups(object_info_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [merge_object_info_rows([item]) for _, item in object_info_map.items()]


def build_groups_from_object_name_sets(
    object_name_groups: List[List[str]],
    object_info_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    grouped_objects: List[Dict[str, Any]] = []
    for object_names in object_name_groups:
        rows = [object_info_map[name] for name in object_names if name in object_info_map]
        if rows:
            grouped_objects.append(merge_object_info_rows(rows))
    return sorted(grouped_objects, key=lambda x: (-len(x.get("same_meaning_objects", [])), x.get("merged_object", "")))


def validate_and_normalize_groups(
    parsed_output: Any,
    object_info_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        raise TypeError("LLM output must be a list")

    all_input_objects = set(object_info_map.keys())
    seen_objects: Set[str] = set()
    normalized_groups: List[Dict[str, Any]] = []

    for item in parsed_output:
        if not isinstance(item, dict):
            continue
        same_meaning_objects = ensure_str_list(item.get("same_meaning_objects", []))
        same_meaning_objects = [x for x in same_meaning_objects if x in object_info_map]
        same_meaning_objects = deduplicate_preserve_order(same_meaning_objects)
        if not same_meaning_objects:
            continue

        overlap = seen_objects.intersection(same_meaning_objects)
        # if overlap:
        #     raise ValueError(f"duplicated objects in groups: {sorted(overlap)}")
        seen_objects.update(same_meaning_objects)

        merged_rows = [object_info_map[name] for name in same_meaning_objects]
        merged_row = merge_object_info_rows(merged_rows)
        merged_object = normalize_text(item.get("merged_object", "")) or merged_row["merged_object"]
        normalized_groups.append(
            {
                "merged_object": merged_object,
                "same_meaning_objects": merged_row["same_meaning_objects"],
                "source_l2_id_list": merged_row["source_l2_id_list"],
                "source_l2_id_count": merged_row["source_l2_id_count"],
            }
        )

    missing_objects = all_input_objects - seen_objects
    # if missing_objects:
    #     raise ValueError(f"missing objects in groups: {sorted(missing_objects)}")
    return sorted(normalized_groups, key=lambda x: (-len(x.get("same_meaning_objects", [])), x.get("merged_object", "")))


def repair_llm_output_to_list(
    client: OpenAI,
    raw_output: str,
    object_info_map: Dict[str, Dict[str, Any]],
    fix_model: str,
) -> Tuple[Any, str]:
    fix_prompt = get_format_fix_prompt(raw_output, list(object_info_map.keys()))
    fixed_text = call_llm(client, fix_model, fix_prompt)
    parsed_fixed_output = parse_llm_output(fixed_text)
    return parsed_fixed_output, fixed_text


def chunk_object_info_map(
    object_info_map: Dict[str, Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> List[Dict[str, Dict[str, Any]]]:
    items = list(object_info_map.items())
    if chunk_size <= 0:
        return [dict(items)]
    if overlap < 0:
        overlap = 0
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: List[Dict[str, Dict[str, Any]]] = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(items), step):
        chunk_items = items[i : i + chunk_size]
        if not chunk_items:
            continue
        chunks.append(dict(chunk_items))
        if i + chunk_size >= len(items):
            break
    return chunks


def merge_chunk_group_results(
    chunk_group_lists: List[List[Dict[str, Any]]],
    object_info_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    all_object_names = list(object_info_map.keys())
    parent: Dict[str, str] = {name: name for name in all_object_names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for grouped_objects in chunk_group_lists:
        for group in grouped_objects:
            object_names = [name for name in ensure_str_list(group.get("same_meaning_objects", [])) if name in object_info_map]
            if len(object_names) <= 1:
                continue
            head = object_names[0]
            for name in object_names[1:]:
                union(head, name)

    merged_name_groups: Dict[str, List[str]] = {}
    for name in all_object_names:
        merged_name_groups.setdefault(find(name), []).append(name)

    normalized_groups = [sorted(set(object_names)) for object_names in merged_name_groups.values()]
    normalized_groups = sorted(normalized_groups, key=lambda x: (-len(x), x[0] if x else ""))
    return build_groups_from_object_name_sets(normalized_groups, object_info_map)


def run_llm_grouping_once(
    client: OpenAI,
    model: str,
    object_info_map: Dict[str, Dict[str, Any]],
    fix_model: str,
) -> Tuple[str, List[Dict[str, Any]], str, Dict[str, Any]]:
    prompt_input = build_prompt_input(object_info_map)
    prompt = get_prompt(prompt_input)
    raw_output = call_llm(client, model, prompt)
    parsed_output = parse_llm_output(raw_output)
    attempt_info: Dict[str, Any] = {
        "main_model": model,
        "format_fix_model": fix_model,
        "main_call_success": True,
        "main_parse_success": False,
        "main_validate_success": False,
        "format_fix_triggered": False,
        "format_fix_call_success": False,
        "format_fix_parse_success": False,
        "format_fix_validate_success": False,
        "final_success": False,
        "fallback_to_singleton": False,
        "error_messages": [],
    }
    try:
        grouped_output = validate_and_normalize_groups(parsed_output, object_info_map)
        attempt_info["main_parse_success"] = isinstance(parsed_output, list)
        attempt_info["main_validate_success"] = True
        attempt_info["final_success"] = True
    except (TypeError, ValueError):
        attempt_info["main_parse_success"] = isinstance(parsed_output, list)
        attempt_info["error_messages"].append("main_output_invalid")
        attempt_info["format_fix_triggered"] = True
        repaired_output, fixed_text = repair_llm_output_to_list(
            client=client,
            raw_output=raw_output,
            object_info_map=object_info_map,
            fix_model=fix_model,
        )
        attempt_info["format_fix_call_success"] = True
        attempt_info["format_fix_parse_success"] = isinstance(repaired_output, list)
        grouped_output = validate_and_normalize_groups(repaired_output, object_info_map)
        attempt_info["format_fix_validate_success"] = True
        attempt_info["final_success"] = True
        raw_output = json.dumps(
            {
                "first_raw_output": raw_output,
                "format_fixed_by": fix_model,
                "format_fixed_output": fixed_text,
            },
            ensure_ascii=False,
            indent=2,
        )
    return prompt, grouped_output, raw_output, attempt_info


def process_chunk(task: Tuple[int, Dict[str, Dict[str, Any]], str, str], client: OpenAI) -> Dict[str, Any]:
    chunk_index, chunk_map, model, fix_model = task
    chunk_prompt_input = build_prompt_input(chunk_map)
    chunk_prompt = get_prompt(chunk_prompt_input)
    chunk_prompt_len = len(chunk_prompt)
    print(f'chunk_prompt_len:{chunk_prompt_len}')
    try:
        chunk_prompt, chunk_grouped_objects, chunk_raw_output, attempt_info = run_llm_grouping_once(
            client,
            model,
            chunk_map,
            fix_model,
        )
        return {
            "chunk_index": chunk_index,
            "object_count": len(chunk_map),
            "prompt_len": len(chunk_prompt),
            "raw_model_output": chunk_raw_output,
            "attempt_info": attempt_info,
            "grouped_objects": chunk_grouped_objects,
        }
    except Exception as exc:
        return {
            "chunk_index": chunk_index,
            "object_count": len(chunk_map),
            "prompt_len": chunk_prompt_len,
            "raw_model_output": None,
            "error": str(exc),
            "attempt_info": {
                "main_model": model,
                "format_fix_model": fix_model,
                "main_call_success": False,
                "main_parse_success": False,
                "main_validate_success": False,
                "format_fix_triggered": False,
                "format_fix_call_success": False,
                "format_fix_parse_success": False,
                "format_fix_validate_success": False,
                "final_success": False,
                "fallback_to_singleton": True,
                "error_messages": [str(exc)],
            },
            "grouped_objects": build_singleton_groups(chunk_map),
        }


def process_all_objects(
    object_info_map: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
    client: Optional[OpenAI],
) -> Dict[str, Any]:
    object_info_map = sort_object_info_map(object_info_map)
    prompt_input = build_prompt_input(object_info_map)
    prompt = get_prompt(prompt_input)
    prompt_len = len(prompt)

    llm_error: Optional[str] = None
    raw_model_output: Any = None
    grouped_objects: List[Dict[str, Any]] = []
    process_mode = "disabled"
    batch_outputs: List[Dict[str, Any]] = []

    if args.disable_llm_grouping:
        grouped_objects = build_singleton_groups(object_info_map)
    elif client is None:
        raise ValueError("client is required when LLM grouping is enabled")
    else:
        process_mode = "batched_overlap_parallel_call"
        chunk_maps = chunk_object_info_map(
            object_info_map,
            chunk_size=args.batch_size,
            overlap=args.batch_overlap,
        )
        tasks = [
            (chunk_index, chunk_map, args.model, args.format_fix_model)
            for chunk_index, chunk_map in enumerate(chunk_maps)
        ]
        print(f"len(tasks)={len(tasks)}")

        worker = partial(process_chunk, client=client)
        with Pool(args.pool_size) as pool:
            batch_outputs = pool.map(worker, tasks)
        # for t in tasks:
        #     batch_outputs.append(process_chunk(t, client))

        batch_outputs = sorted(batch_outputs, key=lambda x: x["chunk_index"])
        chunk_group_lists: List[List[Dict[str, Any]]] = []
        for item in batch_outputs:
            chunk_group_lists.append(item["grouped_objects"])
            if llm_error is None and item.get("error"):
                llm_error = str(item["error"])

        grouped_objects = merge_chunk_group_results(chunk_group_lists, object_info_map)

    grouped_objects = sorted(grouped_objects, key=lambda x: (-len(x.get("same_meaning_objects", [])), x.get("merged_object", "")))
    return {
        "grouped_objects": grouped_objects,
        "prompt_input": prompt_input,
        "prompt": prompt,
        "prompt_len": prompt_len,
        "raw_model_output": raw_model_output,
        "error": llm_error,
        "process_mode": process_mode,
        "batch_outputs": batch_outputs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use LLM to merge semantically identical key_objects from key_object_to_title_matches and unmatched_key_objects in parallel by chunk."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step1_obj_in_l2_title\v1\key_object_in_l2_title.json"
        ),
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step2_same_obj\v1_multiprocess"
        ),
    )
    # parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6")
    # parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--format-fix-model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--max-prompt-len", type=int, default=300000)
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--batch-overlap", type=int, default=50)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--disable-llm-grouping", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_data = load_json(args.input_path)
    if not isinstance(input_data, dict):
        raise TypeError(f"input json must be dict: {args.input_path}")

    object_info_map = build_object_info_map(input_data)
    if not object_info_map:
        raise ValueError("no valid key objects found")

    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    process_result = process_all_objects(object_info_map, args, client)
    grouped_objects = process_result["grouped_objects"]
    multi_object_groups = [x for x in grouped_objects if len(x.get("same_meaning_objects", [])) > 1]
    singleton_groups = [x for x in grouped_objects if len(x.get("same_meaning_objects", [])) == 1]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "same_key_object_groups.json")

    result = {
        "meta": {
            "input_path": args.input_path,
            "save_path": save_path,
            "model": args.model,
            "format_fix_model": args.format_fix_model,
            "object_count": len(object_info_map),
            "multi_object_group_count": len(multi_object_groups),
            "singleton_group_count": len(singleton_groups),
            "group_count": len(grouped_objects),
            "process_mode": process_result["process_mode"],
            "prompt_len": process_result["prompt_len"],
            "max_prompt_len": args.max_prompt_len,
            "batch_size": args.batch_size,
            "batch_overlap": args.batch_overlap,
            "pool_size": args.pool_size,
            "chunk_count": len(process_result["batch_outputs"]),
            "chunk_main_success_count": sum(
                1 for x in process_result["batch_outputs"]
                if x.get("attempt_info", {}).get("main_validate_success")
            ),
            "chunk_format_fix_success_count": sum(
                1 for x in process_result["batch_outputs"]
                if x.get("attempt_info", {}).get("format_fix_validate_success")
            ),
            "chunk_fallback_singleton_count": sum(
                1 for x in process_result["batch_outputs"]
                if x.get("attempt_info", {}).get("fallback_to_singleton")
            ),
        },
        "object_info_map": object_info_map,
        "same_object_groups": grouped_objects,
        "multi_object_groups": multi_object_groups,
        "singleton_groups": singleton_groups,
        "step14_step2_same_obj_input_info": {
            "prompt_input": process_result["prompt_input"],
            "prompt": process_result["prompt"],
            "prompt_len": process_result["prompt_len"],
            "raw_model_output": process_result["raw_model_output"],
            "batch_outputs": process_result["batch_outputs"],
        },
        "error": process_result["error"],
    }
    dump_json(save_path, result)

    print(f"done. object_count={len(object_info_map)}")
    print(f"group_count={len(grouped_objects)}")
    print(f"multi_object_group_count={len(multi_object_groups)}")
    print(f"save_path={save_path}")


if __name__ == "__main__":
    main()
