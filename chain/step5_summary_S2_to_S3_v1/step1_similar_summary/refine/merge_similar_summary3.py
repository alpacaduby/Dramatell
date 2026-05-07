import argparse
import ast
import json
import os
import re
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
import sys

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(papth0)))))
print(sys.path)
from utils import call_llm, get_long_path


REFINE_INFO_KEY = "step5_step1_merge_output_refine_info"


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("缂哄皯 API Key锛岃閫氳繃 --api_key 浼犲叆")
    return OpenAI(api_key=api_key, base_url=base_url)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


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
    text = str(text).strip()
    if not text:
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start: end + 1]
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return text[start: end + 1]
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
        return "Error Code"


def get_prompt_judge_parseable(raw_text: str) -> str:
    return f"""
鍒ゆ柇涓嬮潰鏂囨湰鏄惁鍙В鏋愪负濡備笅 JSON锛?
{{
  "merged_caption": "...",
  "merged_implicit_info": "..."
}}

鍙В鏋愯緭鍑猴細{{"can_parse": true}}
涓嶅彲瑙ｆ瀽杈撳嚭锛歿{"can_parse": false}}
涓嶈杈撳嚭浠讳綍鍏朵粬鍐呭銆?

寰呭垽鏂枃鏈細
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
璇锋妸杈撳叆鍐呭淇涓轰弗鏍煎彲瑙ｆ瀽鐨?JSON锛屼笖浠呰緭鍑?JSON锛屼笉瑕?markdown 鍖呰９锛屼笉瑕佽В閲娿€?
鐩爣缁撴瀯锛?
{{
  "merged_caption": "...",
  "merged_implicit_info": "..."
}}

杈撳叆锛?
{raw_text}
""".strip()


def can_parse_merge_output(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def normalize_key_objects(raw_value: Any) -> List[str]:
    values = ensure_list(raw_value)
    out: List[str] = []
    seen = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def normalize_merge_obj(parsed_obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(parsed_obj, dict):
        return None
    merged_caption = parsed_obj.get("merged_caption", "")
    if not merged_caption:
        return None
    merged_implicit_info = parsed_obj.get("merged_implicit_info", "")
    if merged_implicit_info is None:
        merged_implicit_info = ""
    return {
        "merged_caption": str(merged_caption),
        "merged_implicit_info": str(merged_implicit_info),
    }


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
    raw_output = data.get("raw_model_output", "")
    if isinstance(raw_output, str) and raw_output.strip():
        return raw_output

    merged = data.get("merged_summary_S2", {})
    if isinstance(merged, dict):
        candidate = {
            "merged_caption": merged.get("summary_S2_caption", ""),
            "merged_implicit_info": (merged.get("summary_S2_keywords") or {}).get("implicit_info", ""),
        }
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

    # Skip single-element groups (no LLM call was made, output is already correct)
    merge_info = data.get("step4_step4_merge_info", {})
    group_ids = merge_info.get("group_ids", [])
    if len(group_ids) <= 1:
        merged = data.get("merged_summary_S2", {})
        caption = merged.get("summary_S2_caption", "") if isinstance(merged, dict) else ""
        if caption:
            data[REFINE_INFO_KEY] = {
                "success": True,
                "method": "single_element_skip",
                "judge_model": judge_model,
                "fix_model": fix_model,
                "rerun_model": rerun_model,
                "source_file": src_path,
            }
            dump_json(dst_path, data)
            return {"file": src_path, "status": "ok", "method": "single_element_skip"}

    raw_text = extract_candidate_raw_text(data)
    method = "unknown"
    normalized: Optional[Dict[str, Any]] = None

    parsed_direct = safe_load_json_like(raw_text)
    normalized = normalize_merge_obj(parsed_direct)
    if normalized is not None:
        method = "direct_or_loose_parse"
    else:
        if len(raw_text) > 10 and can_parse_merge_output(client, judge_model, raw_text):
            fix1=get_prompt_fix_format(raw_text)
            print(f'fix1 len: {len(fix1)}')
            print('src_path:', src_path)
            fixed_text = chat_gpt_gemini(client, fix_model, fix1)
            parsed_fixed = safe_load_json_like(fixed_text)
            normalized = normalize_merge_obj(parsed_fixed)
            method = "format_fix"
        else:
            prompt = str(merge_info.get("prompt_full", "")).strip()
            if prompt:
                print(f'prompt len: {len(prompt)}')
                rerun_text = chat_gpt_gemini(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                normalized = normalize_merge_obj(parsed_rerun)
                if normalized is not None:
                    data["raw_model_output"] = rerun_text
                if "Error Code" in rerun_text:
                    method = "failed_no_prompt"
                else:
                    method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized is not None
    if success:
        merged = data.get("merged_summary_S2", {})
        if not isinstance(merged, dict):
            merged = {}
        existing_keywords = merged.get("summary_S2_keywords", {}) or {}
        merged["summary_S2_caption"] = normalized["merged_caption"]
        merged["summary_S2_keywords"] = {
            "implicit_info": normalized["merged_implicit_info"],
            "key_objects": normalize_key_objects(existing_keywords.get("key_objects", [])),
        }
        data["merged_summary_S2"] = merged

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


def collect_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for name in os.listdir(input_dir):
        if name.endswith(".json"):
            files.append(os.path.join(input_dir, name))
    return sorted(files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine outputs of merge_similar_summary3.py process_merge_group")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary3\step1_chunk_size_30000_overlap_0\merge\gemini-3.1-pro-preview",
        help="寰呬慨姝ｈ緭鍑虹洰褰曪紙merge瀛愮洰褰曪級",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary3_refine\step1_chunk_size_30000_overlap_0\merge",
        help="淇鍚庣殑杈撳嚭鐩綍",
    )
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--base_url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--judge_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--fix_model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--rerun_model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--processes", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_json_files(input_dir)
    if not src_files:
        print(f"鏈壘鍒?json 鏂囦欢: {input_dir}")
        return

    tasks: List[Tuple[Any, ...]] = []
    for src_path in src_files:
        rel_path = os.path.relpath(src_path, os.path.dirname(input_dir))
        dst_path = os.path.join(output_dir, rel_path)
        tasks.append((src_path, dst_path, client, args.judge_model, args.fix_model, args.rerun_model, args.overwrite))

    with Pool(args.processes) as pool:
        results = pool.map(process_one, tasks)
    # results = []
    # for task in tasks:
    #     results.append(process_one(task))

    ok_cnt = sum(1 for x in results if x["status"] == "ok")
    failed_cnt = sum(1 for x in results if x["status"] == "failed")
    skip_cnt = sum(1 for x in results if x["status"] == "skip_exists")
    print(f"瀹屾垚: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, skip_exists={skip_cnt}, output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
