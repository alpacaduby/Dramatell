import argparse
import ast
import copy
import json
import os
import re
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path





def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("Missing API key, please provide --api_key.")
    return OpenAI(api_key=api_key, base_url=base_url)


# def chat(client: OpenAI, model_name: str, question: str) -> str:
#     response = client.chat.completions.create(
#         model=model_name,
#         messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
#     )
#     content = response.choices[0].message.content or ""
#     if isinstance(content, list):
#         parts: List[str] = []
#         for item in content:
#             if isinstance(item, dict) and item.get("type") == "text":
#                 parts.append(item.get("text", ""))
#             else:
#                 parts.append(str(item))
#         content = "".join(parts)
#     text = str(content).strip()
#     text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
#     text = re.sub(r"\s*```$", "", text)
#     return text.strip()


def extract_json_fragment(text: str) -> str:
    text = str(text).strip()
    if not text:
        return ""

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]
    return text


def safe_load_json_like(text: str) -> Any:
    candidate = extract_json_fragment(text)
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except Exception:
        pass
    try:
        return ast.literal_eval(candidate)
    except Exception:
        return None


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def normalize_keywords(raw_keywords: Any) -> Dict[str, Any]:
    if not isinstance(raw_keywords, dict):
        raw_keywords = {}

    implicit_info = raw_keywords.get("implicit_info", "")
    if not implicit_info:
        implicit_info = raw_keywords.get("reason", "")
    if implicit_info is None:
        implicit_info = ""

    key_objects = raw_keywords.get("key_objects")
    if key_objects is None:
        key_objects = raw_keywords.get("objects", [])
    key_objects = ensure_list(key_objects)

    return {
        "implicit_info": str(implicit_info),
        "key_objects": key_objects,
    }


def build_summary_s1(
    candidate: Any,
    source_item: Dict[str, Any],
    old_summary: Any,
) -> Optional[Dict[str, Any]]:
    if not isinstance(candidate, dict):
        return None

    caption = (
        candidate.get("summary_S1_caption")
        or candidate.get("summary_caption")
        or candidate.get("description")
        or candidate.get("summary")
        or ""
    )
    if caption is None:
        caption = ""

    raw_keywords = (
        candidate.get("summary_S1_keywords")
        or candidate.get("summary_keywords")
        or candidate.get("keywords")
        or {}
    )
    keywords = normalize_keywords(raw_keywords)
    summary_title_list = (
        candidate.get("summary_S1_title_list")
        or candidate.get("title_list")
        or []
    )
    summary_title_list = ensure_list(summary_title_list)

    from_caption = source_item.get("from_l2_brief_caption", {})
    from_key_info = source_item.get("from_l2_brief_key_info", {})
    from_all_info = source_item.get("from_l2_brief_all_info", {})
    from_caption_id = source_item.get("from_l2_brief_caption_id", [])

    if not source_item and isinstance(old_summary, dict):
        summary_title_list = ensure_list(
            old_summary.get("summary_S1_title_list", old_summary.get("title_list", summary_title_list))
        )
        from_caption = old_summary.get("from_l2_brief_caption", {})
        from_key_info = old_summary.get("from_l2_brief_key_info", {})
        from_all_info = old_summary.get("from_l2_brief_all_info", {})
        from_caption_id = old_summary.get("from_l2_brief_caption_id", [])

    if source_item:
        summary_title_list = ensure_list(
            source_item.get("title_list", summary_title_list)
        )

    return {
        "summary_S1_caption": str(caption),
        "summary_S1_keywords": keywords,
        "summary_S1_title_list": summary_title_list,
        "from_l2_brief_caption": from_caption,
        "from_l2_brief_key_info": from_key_info,
        "from_l2_brief_all_info": from_all_info,
        "from_l2_brief_caption_id": from_caption_id,
    }


def get_prompt_judge_parseable(raw_text: str) -> str:
    return f"""
鍒ゆ柇涓嬮潰鏂囨湰鏄惁鍙В鏋愭垚涓€涓?JSON 瀵硅薄锛屼笖鑷冲皯鍖呭惈濡備笅缁撴瀯涔嬩竴锛?1) {{"description": "...", "keywords": {{...}}}}
2) {{"summary_S1_caption": "...", "summary_S1_keywords": {{...}}}}

濡傛灉鍙互锛岃緭鍑猴細{{"can_parse": true}}
濡傛灉涓嶅彲浠ワ紝杈撳嚭锛歿{"can_parse": false}}
鍙緭鍑?JSON锛屼笉瑕佽緭鍑哄叾浠栨枃瀛椼€?
寰呭垽鏂枃鏈細
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
璇峰皢杈撳叆鍐呭淇涓轰竴涓弗鏍兼湁鏁?JSON 瀵硅薄锛屼粎淇濈暀浠ヤ笅缁撴瀯涔嬩竴锛堜笉瑕佹坊鍔犱换浣曡В閲婏級锛?1) {{"description": "...", "keywords": {{"implicit_info": "...", "key_objects": [...]}}}}
2) {{"summary_S1_caption": "...", "summary_S1_keywords": {{"implicit_info": "...", "key_objects": [...]}}}}

杈撳叆鍐呭锛?{raw_text}
""".strip()


def can_parse_summary(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def collect_json_files(input_dir: str) -> List[str]:
    results: List[str] = []
    for root, _, names in os.walk(input_dir):
        for name in names:
            if not name.endswith(".json"):
                continue
            if name == "summary_S1_all.json":
                continue
            results.append(os.path.join(root, name))
    return sorted(results)


def continue_process(save_path: str) -> bool:
    if not os.path.exists(save_path):
        return False
    try:
        data = load_json(save_path)
        info = data.get("step3_summary_l2brief_to_S1_step3_summary_output_refine_info", {})
        return bool(info.get("success", False))
    except Exception:
        return False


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

    data = load_json(dst_path) if overwrite and os.path.exists(dst_path) else load_json(src_path)
    input_info = data.get("input_info_summary_S1", {})
    source_item = input_info.get("raw_input_item", {}) if isinstance(input_info, dict) else {}

    method = "unknown"
    success = False
    candidate: Any = None

    raw_summary = data.get("summary_S1", None)

    if isinstance(raw_summary, dict):
        candidate = raw_summary
        method = "direct_dict"
    elif isinstance(raw_summary, str):
        candidate = safe_load_json_like(raw_summary)
        method = "direct_parse_string"

    if candidate is None:
        raw_model_output = data.get("raw_model_output")
        if isinstance(raw_model_output, str):
            parsed_raw = safe_load_json_like(raw_model_output)
            if isinstance(parsed_raw, dict):
                candidate = parsed_raw
                method = "raw_model_output_parse"

    if candidate is None:
        raw_text = str(raw_summary)
        if len(raw_text) > 10 and can_parse_summary(client, judge_model, raw_text):
            fixed_text = call_llm(client, fix_model, get_prompt_fix_format(raw_text))
            parsed_fixed = safe_load_json_like(fixed_text)
            if isinstance(parsed_fixed, dict):
                candidate = parsed_fixed
                method = "format_fix"
        else:
            prompt = ""
            if isinstance(input_info, dict):
                prompt = str(input_info.get("prompt_full", "")).strip()
                # if not prompt:
                #     prompt = str(input_info.get("prompt", "")).strip()
            if prompt:
                rerun_text = call_llm(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                if isinstance(parsed_rerun, dict):
                    candidate = parsed_rerun
                    method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    standardized = build_summary_s1(candidate, source_item, raw_summary)
    if standardized is not None:
        data["summary_S1"] = standardized
        success = True

    data["step3_summary_l2brief_to_S1_step3_summary_output_refine_info"] = {
        "success": success,
        "method": method,
        "judge_model": judge_model,
        "fix_model": fix_model,
        "rerun_model": rerun_model,
        "source_file": src_path,
    }

    dump_json(dst_path, data)
    return {"file": src_path, "status": "ok" if success else "failed", "method": method}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine step3_summary v3 outputs.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7_\v3\gpt-5.3-chat-latest",
        help="Directory of raw step3_summary outputs.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7_\v3\gpt-5.3-chat-latest",
        help="Directory to write refined outputs.",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="LLM API key.",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL.",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1-mini",
        help="Model for parseability judge.",
    )
    parser.add_argument(
        "--fix_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="Model for format fix.",
    )
    parser.add_argument(
        "--rerun_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="Model for prompt rerun.",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=20,
        help="Parallel worker threads.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Overwrite existing refined files and continue refining.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_json_files(input_dir)
    if not src_files:
        print(f"No json files found under: {args.input_dir}")
        return

    tasks: List[Tuple[Any, ...]] = []
    for src_path in src_files:
        rel = os.path.relpath(src_path, input_dir)
        dst_path = os.path.join(output_dir, rel)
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
        f"Done: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, "
        f"skip_exists={skip_cnt}, output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
