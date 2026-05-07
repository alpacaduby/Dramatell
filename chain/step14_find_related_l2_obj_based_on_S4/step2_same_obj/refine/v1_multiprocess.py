import argparse
import ast
import copy
import json
import os
import re
import sys
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0)))))

from utils import call_llm, get_long_path


REFINE_INFO_KEY = "step14_step2_same_obj_refine_info"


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


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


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


def extract_json_fragment(text: str) -> str:
    text = normalize_text(text)
    if not text:
        return text
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]

    return text


def safe_load_json_like(text: str) -> Any:
    candidate = extract_json_fragment(text)
    if candidate == "":
        return None
    try:
        return json.loads(candidate)
    except Exception:
        pass
    try:
        return ast.literal_eval(candidate)
    except Exception:
        return None


def get_prompt(object_info_dict: Dict[str, List[str]]) -> str:
    return PROMPT_TEMPLATE.format(object_info_dict=object_info_dict)


def get_format_fix_prompt(raw_output: str, valid_object_names: List[str]) -> str:
    return FORMAT_FIX_PROMPT_TEMPLATE.format(
        raw_output=raw_output,
        valid_object_names=valid_object_names,
    )


def get_prompt_judge_parseable(raw_text: str) -> str:
    return f"""
鍒ゆ柇涓嬮潰鏂囨湰鏄惁鍙В鏋愪负濡備笅 JSON List锛?[
  {{
    "merged_object": "...",
    "same_meaning_objects": ["..."]
  }}
]

鍙В鏋愯緭鍑猴細{{"can_parse": true}}
涓嶅彲瑙ｆ瀽杈撳嚭锛歿{"can_parse": false}}
涓嶈杈撳嚭浠讳綍鍏朵粬鍐呭銆?寰呭垽鏂枃鏈細
{raw_text}
""".strip()


def can_parse_same_obj_list(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def sort_object_info_map(object_info_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return dict(sorted(object_info_map.items(), key=lambda x: x[0]))


def build_prompt_input(object_info_map: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    prompt_input: Dict[str, List[str]] = {}
    for key_object, item in object_info_map.items():
        prompt_input[key_object] = item.get("source_l2_id_list", [])
    return prompt_input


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
        if overlap:
            raise ValueError(f"duplicated objects in groups: {sorted(overlap)}")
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

    missing_objects = sorted(all_input_objects - seen_objects)
    if missing_objects:
        raise ValueError(f"missing objects in groups: {missing_objects}")

    return sorted(normalized_groups, key=lambda x: (-len(x.get("same_meaning_objects", [])), x.get("merged_object", "")))


def validate_existing_chunk_groups(
    grouped_objects: Any,
    chunk_map: Dict[str, Dict[str, Any]],
) -> bool:
    try:
        validate_and_normalize_groups(grouped_objects, chunk_map)
        return True
    except Exception:
        return False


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

    merged_groups: List[Dict[str, Any]] = []
    for object_names in merged_name_groups.values():
        rows = [object_info_map[name] for name in sorted(set(object_names))]
        merged_groups.append(merge_object_info_rows(rows))

    return sorted(merged_groups, key=lambda x: (-len(x.get("same_meaning_objects", [])), x.get("merged_object", "")))


def continue_process(save_path: str) -> bool:
    if not os.path.exists(get_long_path(save_path)):
        return False
    try:
        data = load_json(save_path)
        refine_info = data.get(REFINE_INFO_KEY, {})
        return bool(refine_info.get("success", False))
    except Exception:
        return False


def collect_result_files(input_dir: str, selected_models: List[str]) -> List[str]:
    files: List[str] = []
    selected_models = selected_models or []
    for root, _, names in os.walk(get_long_path(input_dir)):
        for name in names:
            if name != "same_key_object_groups.json":
                continue
            full_path = os.path.join(root, name)
            if selected_models and not any(model_name in full_path for model_name in selected_models):
                continue
            files.append(full_path)
    return sorted(files)


def chunk_needs_refine(chunk_output: Dict[str, Any], chunk_map: Dict[str, Dict[str, Any]]) -> bool:
    attempt_info = chunk_output.get("attempt_info", {})
    if chunk_output.get("error"):
        return True
    if not attempt_info.get("final_success", False):
        return True
    if attempt_info.get("fallback_to_singleton", False):
        return True
    if not validate_existing_chunk_groups(chunk_output.get("grouped_objects", []), chunk_map):
        return True
    return False


def extract_candidate_raw_texts(chunk_output: Dict[str, Any]) -> List[str]:
    candidates: List[str] = []
    raw_output = chunk_output.get("raw_model_output")
    if isinstance(raw_output, str) and raw_output.strip():
        candidates.append(raw_output)
        parsed_wrapper = safe_load_json_like(raw_output)
        if isinstance(parsed_wrapper, dict):
            fixed_text = parsed_wrapper.get("format_fixed_output")
            first_raw = parsed_wrapper.get("first_raw_output")
            if isinstance(fixed_text, str) and fixed_text.strip():
                candidates.insert(0, fixed_text)
            if isinstance(first_raw, str) and first_raw.strip():
                candidates.append(first_raw)
    return deduplicate_preserve_order([x for x in candidates if normalize_text(x)])


def build_refined_chunk_output(
    chunk_index: int,
    chunk_map: Dict[str, Dict[str, Any]],
    grouped_objects: List[Dict[str, Any]],
    prompt: str,
    raw_model_output: Optional[str],
    method: str,
    judge_model: str,
    fix_model: str,
    rerun_model: str,
    source_chunk: Dict[str, Any],
    success: bool,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "chunk_index": chunk_index,
        "object_count": len(chunk_map),
        "prompt_len": len(prompt),
        "raw_model_output": raw_model_output,
        "error": error,
        "attempt_info": {
            "main_model": rerun_model,
            "format_fix_model": fix_model,
            "judge_model": judge_model,
            "final_success": success,
            "fallback_to_singleton": not success,
            "refined": True,
            "refine_method": method,
            "source_chunk_had_error": bool(source_chunk.get("error")),
            "source_chunk_final_success": bool(source_chunk.get("attempt_info", {}).get("final_success")),
        },
        "grouped_objects": grouped_objects,
    }


def refine_one_chunk(
    chunk_index: int,
    chunk_map: Dict[str, Dict[str, Any]],
    chunk_output: Dict[str, Any],
    client: OpenAI,
    judge_model: str,
    fix_model: str,
    rerun_model: str,
) -> Dict[str, Any]:
    prompt_input = build_prompt_input(chunk_map)
    prompt = get_prompt(prompt_input)
    candidate_texts = extract_candidate_raw_texts(chunk_output)

    for raw_text in candidate_texts:
        parsed_direct = safe_load_json_like(raw_text)
        try:
            grouped_objects = validate_and_normalize_groups(parsed_direct, chunk_map)
            return build_refined_chunk_output(
                chunk_index=chunk_index,
                chunk_map=chunk_map,
                grouped_objects=grouped_objects,
                prompt=prompt,
                raw_model_output=raw_text,
                method="direct_or_loose_parse",
                judge_model=judge_model,
                fix_model=fix_model,
                rerun_model=rerun_model,
                source_chunk=chunk_output,
                success=True,
                error=None,
            )
        except Exception:
            pass

        if len(raw_text) > 10 and can_parse_same_obj_list(client, judge_model, raw_text):
            fixed_text = call_llm(client, fix_model, get_format_fix_prompt(raw_text, list(chunk_map.keys())))
            parsed_fixed = safe_load_json_like(fixed_text)
            try:
                grouped_objects = validate_and_normalize_groups(parsed_fixed, chunk_map)
                wrapped_raw = json.dumps(
                    {
                        "source_raw_output": raw_text,
                        "format_fixed_by": fix_model,
                        "format_fixed_output": fixed_text,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                return build_refined_chunk_output(
                    chunk_index=chunk_index,
                    chunk_map=chunk_map,
                    grouped_objects=grouped_objects,
                    prompt=prompt,
                    raw_model_output=wrapped_raw,
                    method="format_fix",
                    judge_model=judge_model,
                    fix_model=fix_model,
                    rerun_model=rerun_model,
                    source_chunk=chunk_output,
                    success=True,
                    error=None,
                )
            except Exception:
                pass

    rerun_text = call_llm(client, rerun_model, prompt)
    parsed_rerun = safe_load_json_like(rerun_text)
    try:
        grouped_objects = validate_and_normalize_groups(parsed_rerun, chunk_map)
        return build_refined_chunk_output(
            chunk_index=chunk_index,
            chunk_map=chunk_map,
            grouped_objects=grouped_objects,
            prompt=prompt,
            raw_model_output=rerun_text,
            method="rerun_prompt",
            judge_model=judge_model,
            fix_model=fix_model,
            rerun_model=rerun_model,
            source_chunk=chunk_output,
            success=True,
            error=None,
        )
    except Exception as exc:
        return build_refined_chunk_output(
            chunk_index=chunk_index,
            chunk_map=chunk_map,
            grouped_objects=build_singleton_groups(chunk_map),
            prompt=prompt,
            raw_model_output=rerun_text,
            method="failed_after_rerun",
            judge_model=judge_model,
            fix_model=fix_model,
            rerun_model=rerun_model,
            source_chunk=chunk_output,
            success=False,
            error=str(exc),
        )


def refine_one_file(task: Tuple[Any, ...]) -> Dict[str, Any]:
    src_path, dst_path, client, judge_model, fix_model, rerun_model, overwrite = task

    if (not overwrite) and continue_process(dst_path):
        return {"file": src_path, "status": "skip_exists"}

    if overwrite and os.path.exists(get_long_path(dst_path)):
        data = load_json(dst_path)
    else:
        data = load_json(src_path)

    meta = data.get("meta", {})
    object_info_map = data.get("object_info_map", {})
    batch_outputs = data.get("step14_step2_same_obj_input_info", {}).get("batch_outputs", [])
    if not isinstance(object_info_map, dict) or not isinstance(batch_outputs, list):
        data[REFINE_INFO_KEY] = {
            "success": False,
            "source_file": src_path,
            "error": "invalid input structure",
        }
        dump_json(dst_path, data)
        return {"file": src_path, "status": "failed", "method": "invalid_input"}

    object_info_map = sort_object_info_map(object_info_map)
    batch_size = int(meta.get("batch_size", 300) or 300)
    batch_overlap = int(meta.get("batch_overlap", 50) or 50)
    chunk_maps = chunk_object_info_map(object_info_map, chunk_size=batch_size, overlap=batch_overlap)

    fixed_batch_outputs: List[Dict[str, Any]] = []
    refined_chunk_indices: List[int] = []
    failed_chunk_indices: List[int] = []

    for chunk_index, chunk_map in enumerate(chunk_maps):
        existing_chunk = batch_outputs[chunk_index] if chunk_index < len(batch_outputs) and isinstance(batch_outputs[chunk_index], dict) else {
            "chunk_index": chunk_index,
            "error": "missing chunk output",
            "attempt_info": {"final_success": False, "fallback_to_singleton": True},
            "grouped_objects": build_singleton_groups(chunk_map),
            "raw_model_output": None,
        }

        if chunk_needs_refine(existing_chunk, chunk_map):
            refined_chunk = refine_one_chunk(
                chunk_index=chunk_index,
                chunk_map=chunk_map,
                chunk_output=existing_chunk,
                client=client,
                judge_model=judge_model,
                fix_model=fix_model,
                rerun_model=rerun_model,
            )
            fixed_batch_outputs.append(refined_chunk)
            refined_chunk_indices.append(chunk_index)
            if not fixed_batch_outputs[-1].get("attempt_info", {}).get("final_success", False):
                failed_chunk_indices.append(chunk_index)
        else:
            existing_chunk["attempt_info"] = dict(existing_chunk.get("attempt_info", {}))
            existing_chunk["attempt_info"]["refined"] = False
            fixed_batch_outputs.append(existing_chunk)

    chunk_group_lists = [item.get("grouped_objects", []) for item in fixed_batch_outputs]
    grouped_objects = merge_chunk_group_results(chunk_group_lists, object_info_map)
    multi_object_groups = [x for x in grouped_objects if len(x.get("same_meaning_objects", [])) > 1]
    singleton_groups = [x for x in grouped_objects if len(x.get("same_meaning_objects", [])) == 1]

    data["same_object_groups"] = grouped_objects
    data["multi_object_groups"] = multi_object_groups
    data["singleton_groups"] = singleton_groups
    data["step14_step2_same_obj_input_info"]["batch_outputs"] = fixed_batch_outputs
    data["error"] = None if not failed_chunk_indices else f"failed_chunk_indices={failed_chunk_indices}"

    data["meta"] = dict(meta)
    data["meta"]["multi_object_group_count"] = len(multi_object_groups)
    data["meta"]["singleton_group_count"] = len(singleton_groups)
    data["meta"]["group_count"] = len(grouped_objects)
    data["meta"]["chunk_count"] = len(fixed_batch_outputs)
    data["meta"]["chunk_main_success_count"] = sum(
        1 for x in fixed_batch_outputs if x.get("attempt_info", {}).get("main_validate_success")
    )
    data["meta"]["chunk_format_fix_success_count"] = sum(
        1 for x in fixed_batch_outputs if x.get("attempt_info", {}).get("format_fix_validate_success")
    )
    data["meta"]["chunk_fallback_singleton_count"] = sum(
        1 for x in fixed_batch_outputs if x.get("attempt_info", {}).get("fallback_to_singleton")
    )

    data[REFINE_INFO_KEY] = {
        "success": len(failed_chunk_indices) == 0,
        "source_file": src_path,
        "judge_model": judge_model,
        "fix_model": fix_model,
        "rerun_model": rerun_model,
        "refined_chunk_indices": refined_chunk_indices,
        "failed_chunk_indices": failed_chunk_indices,
        "chunk_count": len(chunk_maps),
    }

    dump_json(dst_path, data)
    return {
        "file": src_path,
        "status": "ok" if len(failed_chunk_indices) == 0 else "failed",
        "method": f"refined_{len(refined_chunk_indices)}_chunks",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine outputs of step14 step2_same_obj v1_multiprocess.py chunk by chunk."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step2_same_obj\v1_multiprocess"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step14_find_related_l2_obj_based_on_S4\step2_same_obj\v1_multiprocess_refine"
        ),
    )
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--base_url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--judge_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--fix_model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--rerun_model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument(
        "--selected_models",
        type=str,
        nargs="+",
        # default=["gpt-5.3-chat-latest"],
        default=["claude-sonnet-4-6"],
    )
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_result_files(input_dir, args.selected_models)
    if not src_files:
        print(f"no same_key_object_groups.json found: {input_dir}")
        return

    tasks: List[Tuple[Any, ...]] = []
    for src_path in src_files:
        rel_path = os.path.relpath(src_path, input_dir)
        dst_path = os.path.join(output_dir, rel_path)
        tasks.append(
            (
                src_path,
                dst_path,
                client,
                args.judge_model,
                args.fix_model,
                args.rerun_model,
                args.overwrite,
            )
        )

    with Pool(args.processes) as pool:
        results = pool.map(refine_one_file, tasks)

    ok_cnt = sum(1 for x in results if x["status"] == "ok")
    failed_cnt = sum(1 for x in results if x["status"] == "failed")
    skip_cnt = sum(1 for x in results if x["status"] == "skip_exists")

    print(
        f"done: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, "
        f"skip_exists={skip_cnt}, output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
