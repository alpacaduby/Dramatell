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


REFINE_INFO_KEY = "step13_step2_3_merge_related_person_relations_output_refine_info"


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key, please provide --api_key")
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


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def chat_gpt_gemini(client: OpenAI, model_name: str, question: str) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
    )
    content = response.choices[0].message.content or ""
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        content = "".join(parts)
    text = str(content).strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_fragment(text: str) -> str:
    text = normalize_text(text)
    if not text:
        return text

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
        return "Error Code "


def get_prompt_judge_parseable(raw_text: str) -> str:
    return f"""
鍒ゆ柇涓嬮潰鏂囨湰鏄惁鍙互琚В鏋愪负濡備笅 JSON List锛歔
  {{
    "group_title": "...",
    "title_id_list": [1, 2, 3]
  }}
]

濡傛灉鍙互瑙ｆ瀽锛岃緭鍑猴細{{"can_parse": true}}
濡傛灉涓嶅彲浠ヨВ鏋愶紝杈撳嚭锛歿{"can_parse": false}}
涓嶈杈撳嚭浠讳綍鍏朵粬鍐呭銆?寰呭垽鏂枃鏈細
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
璇锋妸杈撳叆鍐呭淇涓轰弗鏍煎彲瑙ｆ瀽鐨?JSON List锛屽苟涓斾粎杈撳嚭 JSON锛屼笉瑕?markdown 鍖呰９锛屼笉瑕佽В閲娿€傜洰鏍囩粨鏋勶細[
  {{
    "group_title": "...",
    "title_id_list": [1, 2, 3]
  }}
]

杈撳叆锛歿raw_text}
""".strip()


def can_parse_group_list(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def validate_and_normalize_groups(
    parsed_obj: Any,
    exact_merged_items: List[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(parsed_obj, list):
        return None

    valid_ids = set(range(1, len(exact_merged_items) + 1))
    seen: Set[int] = set()
    normalized: List[Dict[str, Any]] = []

    for item in parsed_obj:
        if not isinstance(item, dict):
            continue

        group_title = normalize_text(item.get("group_title", ""))
        raw_ids = item.get("title_id_list", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        group_ids: List[int] = []
        for value in raw_ids:
            try:
                title_id = int(value)
            except Exception:
                continue
            if title_id not in valid_ids or title_id in group_ids:
                continue
            group_ids.append(title_id)

        if not group_ids:
            continue

        overlap = seen.intersection(group_ids)
        if overlap:
            return None
        seen.update(group_ids)

        normalized.append(
            {
                "group_title": group_title,
                "title_id_list": group_ids,
            }
        )

    missing_ids = sorted(valid_ids - seen)
    for title_id in missing_ids:
        fallback_title = normalize_text(exact_merged_items[title_id - 1].get("title", ""))
        normalized.append(
            {
                "group_title": fallback_title,
                "title_id_list": [title_id],
            }
        )

    if not normalized:
        return None
    return normalized


def build_outputs_from_groups(
    normalized_groups: List[Dict[str, Any]],
    exact_merged_items: List[Dict[str, Any]],
) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
    final_title_groups: List[List[str]] = []
    final_similar_title_l3_ids: List[Dict[str, Any]] = []

    for group in normalized_groups:
        title_id_list = group.get("title_id_list", [])
        if not isinstance(title_id_list, list):
            continue

        titles: List[str] = []
        related_l3_ids: List[str] = []
        for title_id in title_id_list:
            if not isinstance(title_id, int):
                continue
            if title_id < 1 or title_id > len(exact_merged_items):
                continue
            item = exact_merged_items[title_id - 1]
            title = normalize_text(item.get("title", ""))
            if title:
                titles.append(title)
            related_l3_ids.extend(
                [normalize_text(x) for x in item.get("caption_id", []) if normalize_text(x)]
            )

        titles = deduplicate_preserve_order(titles)
        related_l3_ids = deduplicate_preserve_order(related_l3_ids)
        if not titles:
            continue

        final_title_groups.append(titles)
        final_similar_title_l3_ids.append(
            {
                "titles": titles,
                "related_l3_ids": related_l3_ids,
            }
        )

    return final_title_groups, final_similar_title_l3_ids


def continue_process(save_path: str) -> bool:
    if not os.path.exists(save_path):
        return False
    try:
        data = load_json(save_path)
        refine_info = data.get(REFINE_INFO_KEY, {})
        return bool(refine_info.get("success", False))
    except Exception:
        return False


def extract_candidate_raw_text(data: Dict[str, Any]) -> str:
    llm_result_debug = data.get("llm_result_debug", {})
    raw_output = llm_result_debug.get("raw_model_output", "")
    if isinstance(raw_output, str) and raw_output.strip():
        return raw_output

    batch_outputs = data.get("batch_outputs", [])
    if isinstance(batch_outputs, list) and batch_outputs:
        batch_output = batch_outputs[0]
        if isinstance(batch_output, dict):
            raw_output = batch_output.get("raw_model_output", "")
            if isinstance(raw_output, str) and raw_output.strip():
                return raw_output

    final_groups = data.get("final_similar_title_l3_ids", [])
    exact_merged_items = data.get("input_snapshot", {}).get("exact_merged_items", [])
    if isinstance(final_groups, list) and final_groups and isinstance(exact_merged_items, list):
        title_to_id: Dict[str, int] = {}
        for idx, item in enumerate(exact_merged_items, start=1):
            title = normalize_text(item.get("title", ""))
            if title and title not in title_to_id:
                title_to_id[title] = idx

        candidate: List[Dict[str, Any]] = []
        for item in final_groups:
            if not isinstance(item, dict):
                continue
            titles = item.get("titles", [])
            if not isinstance(titles, list):
                continue
            title_id_list: List[int] = []
            for title in titles:
                title_id = title_to_id.get(normalize_text(title))
                if title_id is not None:
                    title_id_list.append(title_id)
            title_id_list = sorted(set(title_id_list))
            if not title_id_list:
                continue
            candidate.append(
                {
                    "group_title": normalize_text(titles[0] if titles else ""),
                    "title_id_list": title_id_list,
                }
            )
        if candidate:
            return json.dumps(candidate, ensure_ascii=False)
    return ""


def process_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        src_path,
        dst_path,
        client,
        judge_model,
        fix_model,
        rerun_model,
        overwrite,
    ) = task

    if (not overwrite) and continue_process(dst_path):
        return {"file": src_path, "status": "skip_exists"}

    if overwrite and os.path.exists(dst_path):
        data = load_json(dst_path)
    else:
        data = load_json(src_path)

    exact_merged_items = data.get("input_snapshot", {}).get("exact_merged_items", [])
    if not isinstance(exact_merged_items, list):
        exact_merged_items = []

    batch_outputs = data.get("batch_outputs", [])
    batch_output = batch_outputs[0] if isinstance(batch_outputs, list) and batch_outputs else {}
    if not isinstance(batch_output, dict):
        batch_output = {}

    raw_text = extract_candidate_raw_text(data)
    method = "unknown"
    normalized_groups: Optional[List[Dict[str, Any]]] = None

    parsed_direct = safe_load_json_like(raw_text)
    normalized_groups = validate_and_normalize_groups(parsed_direct, exact_merged_items)
    if normalized_groups is not None:
        method = "direct_or_loose_parse"
    else:
        if len(raw_text) > 10 and can_parse_group_list(client, judge_model, raw_text):
            fixed_text = chat_gpt_gemini(client, fix_model, get_prompt_fix_format(raw_text))
            parsed_fixed = safe_load_json_like(fixed_text)
            normalized_groups = validate_and_normalize_groups(parsed_fixed, exact_merged_items)
            method = "format_fix"
            if normalized_groups is not None:
                raw_text = fixed_text
        else:
            prompt = normalize_text(batch_output.get("prompt", ""))
            if prompt:
                rerun_text = chat_gpt_gemini(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                normalized_groups = validate_and_normalize_groups(parsed_rerun, exact_merged_items)
                if normalized_groups is not None:
                    raw_text = rerun_text
                    method = "rerun_prompt"
                elif "Error Code" in rerun_text:
                    method = "failed_no_prompt"
                else:
                    method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized_groups is not None
    if success:
        final_title_groups, final_similar_title_l3_ids = build_outputs_from_groups(
            normalized_groups,
            exact_merged_items,
        )

        parsed_output = copy.deepcopy(normalized_groups)

        llm_result_debug = data.get("llm_result_debug", {})
        if not isinstance(llm_result_debug, dict):
            llm_result_debug = {}
        llm_result_debug["raw_model_output"] = raw_text
        llm_result_debug["json_payload_candidate"] = extract_json_fragment(raw_text)
        llm_result_debug["parsed_model_output"] = parsed_output
        llm_result_debug["parse_status"] = {
            "disable_llm": False,
            "json_parse_success": True,
            "validation_success": True,
        }
        llm_result_debug["parse_error"] = None
        llm_result_debug["validation_error"] = None
        llm_result_debug["validation_debug"] = {
            "input_item_count": len(exact_merged_items),
            "validated_group_count": len(final_title_groups),
        }
        data["llm_result_debug"] = llm_result_debug

        batch_output["raw_model_output"] = raw_text
        batch_output["json_payload_candidate"] = extract_json_fragment(raw_text)
        batch_output["parsed_model_output"] = parsed_output
        batch_output["parse_status"] = {
            "disable_llm": False,
            "json_parse_success": True,
            "validation_success": True,
        }
        batch_output["parse_error"] = None
        batch_output["validation_error"] = None
        batch_output["validation_debug"] = {
            "input_item_count": len(exact_merged_items),
            "validated_group_count": len(final_title_groups),
        }
        batch_output["title_groups"] = final_title_groups
        batch_output["similar_title_l3_ids"] = final_similar_title_l3_ids
        data["batch_outputs"] = [batch_output]

        data["final_title_groups"] = final_title_groups
        data["final_similar_title_l3_ids"] = final_similar_title_l3_ids

    data[REFINE_INFO_KEY] = {
        "success": success,
        "method": method,
        "judge_model": judge_model,
        "fix_model": fix_model,
        "rerun_model": rerun_model,
        "source_file": src_path,
    }

    dump_json(dst_path, data)
    return {"file": src_path, "status": "ok" if success else "failed", "method": method}


def collect_json_files(input_dir: str, selected_models: List[str]) -> List[str]:
    files: List[str] = []
    selected_models = selected_models or []

    for root, _, names in os.walk(input_dir):
        for name in names:
            if not name.endswith(".json"):
                continue

            full_path = os.path.join(root, name)
            if selected_models:
                matched = any(model_name in full_path for model_name in selected_models)
                if not matched:
                    continue
            files.append(full_path)

    return sorted(files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine outputs of step13 step2_3_merge_related_person_relations v3.py"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v3"
        ),
        help="step13 step2_3 output dir to refine",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v3_refine"
        ),
        help="refined output dir",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1-mini",
        help="model used to judge whether output is parseable",
    )
    parser.add_argument(
        "--fix_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="model used to fix JSON format",
    )
    parser.add_argument(
        "--rerun_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="model used to rerun saved prompt",
    )
    parser.add_argument(
        "--selected_models",
        type=str,
        nargs="+",
        default=["gpt-5.3-chat-latest"],
        help="only process json files whose path contains one of these model names",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=20,
        help="number of worker threads",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="overwrite existing files in output_dir",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_json_files(input_dir, selected_models=args.selected_models)
    if not src_files:
        print(f"no json files found: {input_dir}")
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
        results = pool.map(process_one, tasks)

    ok_cnt = sum(1 for x in results if x["status"] == "ok")
    failed_cnt = sum(1 for x in results if x["status"] == "failed")
    skip_cnt = sum(1 for x in results if x["status"] == "skip_exists")

    print(
        f"done: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, "
        f"skip_exists={skip_cnt}, output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
