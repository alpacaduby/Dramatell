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
print(sys.path)

from utils import call_llm, get_long_path


REFINE_INFO_KEY = "step5_step3_summary_output_refine_info"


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
        return text[start : end + 1]

    start = text.find("[")
    end = text.rfind("]")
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
璇峰垽鏂笅闈㈠唴瀹规槸鍚﹀彲浠ヨ瑙ｆ瀽涓轰竴涓悎娉?JSON锛屽璞℃牸寮忓繀椤讳负锛?
{{
  "title": "...",
  "summary_brief": "..."
}}

濡傛灉鍙互瑙ｆ瀽锛岃緭鍑猴細{{"can_parse": true}}
濡傛灉涓嶅彲浠ヨВ鏋愶紝杈撳嚭锛歿{"can_parse": false}}

寰呭垽鏂唴瀹癸細
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
璇峰皢涓嬮潰鍐呭淇涓哄悎娉?JSON锛屽彧杈撳嚭 JSON 鏈韩锛屼笉瑕佽緭鍑?markdown锛屼笉瑕佽緭鍑鸿В閲娿€?
鐩爣鏍煎紡涓猴細
{{
  "title": "...",
  "summary_brief": "..."
}}

寰呬慨澶嶅唴瀹癸細
{raw_text}
""".strip()


def can_parse_summary_s3(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def normalize_summary_s3_obj(parsed_obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(parsed_obj, dict):
        return None

    title = parsed_obj.get("title", "")
    summary_brief = parsed_obj.get("summary_brief", parsed_obj.get("description", ""))
    if title is None or str(title).strip() == "":
        return None
    if summary_brief is None or str(summary_brief).strip() == "":
        return None

    return {
        "title": str(title).strip(),
        "summary_brief": str(summary_brief).strip(),
    }


def build_summary_s3(
    normalized_summary: Dict[str, Any],
    raw_input_item: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "summary_S3_title": normalized_summary.get("title", ""),
        "summary_S3_caption": normalized_summary.get("summary_brief", ""),
        "from_summary_S2_id_list": raw_input_item.get("related_summary_S2_id_list", []),
        "from_summary_S2_title": raw_input_item.get("from_summary_S2_title", {}),
        "from_summary_S2_caption": raw_input_item.get("from_summary_S2_caption", {}),
        "from_summary_S2_keywords": raw_input_item.get("from_summary_S2_keywords", {}),
        "from_summary_S2_file": raw_input_item.get("from_summary_S2_file", {}),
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

    summary_s3 = data.get("summary_S3")
    if isinstance(summary_s3, str):
        return summary_s3
    if isinstance(summary_s3, dict):
        candidate = {
            "title": summary_s3.get("summary_S3_title", ""),
            "summary_brief": summary_s3.get("summary_S3_caption", ""),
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

    input_info = data.get("step5_step3_input_info_summary_S3", {})
    raw_input_item = input_info.get("raw_input_item", {})
    if not isinstance(raw_input_item, dict):
        raw_input_item = {}

    raw_text = extract_candidate_raw_text(data)
    method = "unknown"
    normalized_summary: Optional[Dict[str, Any]] = None

    parsed_direct = safe_load_json_like(raw_text)
    normalized_summary = normalize_summary_s3_obj(parsed_direct)
    if normalized_summary is not None:
        method = "direct_or_loose_parse"
    else:
        if len(raw_text) > 10 and can_parse_summary_s3(client, judge_model, raw_text):
            fixed_text = chat_gpt_gemini(client, fix_model, get_prompt_fix_format(raw_text))
            parsed_fixed = safe_load_json_like(fixed_text)
            normalized_summary = normalize_summary_s3_obj(parsed_fixed)
            method = "format_fix"
        else:
            prompt = str(input_info.get("prompt_full", "")).strip()
            if prompt:
                rerun_text = chat_gpt_gemini(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                normalized_summary = normalize_summary_s3_obj(parsed_rerun)
                if normalized_summary is not None:
                    data["raw_model_output"] = rerun_text
                if "Error Code" in rerun_text:
                    method = "failed_no_prompt"
                else:
                    method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized_summary is not None
    if success:
        data["summary_S3"] = build_summary_s3(normalized_summary, raw_input_item)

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
    parser = argparse.ArgumentParser(description="Refine outputs of step5 step3_summary v4_wo_merge_small_theme.py")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step3_summary\v4_wo_merge_small_theme\gpt-5.3-chat-latest",
        help="step3 summary S3 result directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step3_summary\v4_wo_merge_small_theme_refine\gpt-5.3-chat-latest",
        help="refined output directory",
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
        default="qwen3.5-plus",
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
