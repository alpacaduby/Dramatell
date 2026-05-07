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


REFINE_INFO_KEY = "step13_step1_3_brief_title_output_refine_info"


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


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def ensure_str_list(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, list):
        out = [normalize_id(x) for x in values]
        return [x for x in out if x]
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
    "merged_title": "...",
    "from_title_id": [1, 2, 3]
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
    "merged_title": "...",
    "from_title_id": [1, 2, 3]
  }}
]

杈撳叆锛歿raw_text}
""".strip()


def can_parse_merged_title_list(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def normalize_merged_title_list(parsed_obj: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(parsed_obj, list):
        return None

    out: List[Dict[str, Any]] = []
    seen = set()
    for item in parsed_obj:
        if not isinstance(item, dict):
            continue

        merged_title = str(item.get("merged_title", "") or "").strip()
        if not merged_title:
            continue

        raw_from = item.get("from_title_id", [])
        if not isinstance(raw_from, list):
            raw_from = [raw_from]

        from_title_id: List[int] = []
        for value in raw_from:
            try:
                from_title_id.append(int(value))
            except Exception:
                continue
        from_title_id = sorted(set(from_title_id))
        if not from_title_id:
            continue

        key = (merged_title, tuple(from_title_id))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "merged_title": merged_title,
                "from_title_id": from_title_id,
            }
        )

    return out


def build_l2_caption_map(
    previous_title_items: List[Dict[str, Any]],
    existing_merged: Any,
) -> Dict[str, str]:
    l2_caption_map: Dict[str, str] = {}

    for item in previous_title_items:
        if not isinstance(item, dict):
            continue
        for l2_id in ensure_str_list(item.get("from_l2_id_list", [])):
            if l2_id not in l2_caption_map:
                l2_caption_map[l2_id] = ""

    if not isinstance(existing_merged, list):
        return l2_caption_map

    for item in existing_merged:
        if not isinstance(item, dict):
            continue
        from_l2_caption = item.get("from_l2_caption", {})
        if not isinstance(from_l2_caption, dict):
            continue
        for l2_id, caption in from_l2_caption.items():
            key = normalize_id(l2_id)
            if not key:
                continue
            if key not in l2_caption_map or not l2_caption_map[key]:
                l2_caption_map[key] = str(caption or "")

    return l2_caption_map


def build_merged_previous_title_list(
    normalized_list: List[Dict[str, Any]],
    previous_title_items: List[Dict[str, Any]],
    l2_caption_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    title_id_to_item = {
        int(item["title_id"]): item
        for item in previous_title_items
        if isinstance(item, dict) and str(item.get("title_id", "")).isdigit()
    }

    out: List[Dict[str, Any]] = []
    for row in normalized_list:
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
            merged_l2_ids.extend(ensure_str_list(item.get("from_l2_id_list", [])))

        merged_l2_ids = deduplicate_preserve_order(merged_l2_ids)
        from_l2_caption = {l2_id: l2_caption_map.get(l2_id, "") for l2_id in merged_l2_ids}

        out.append(
            {
                "merged_title": row.get("merged_title", ""),
                "from_title_id": sorted(set(int(x) for x in from_ids if str(x).isdigit())),
                "from_title_item": from_title_items,
                "from_l2_id_list": merged_l2_ids,
                "from_l2_caption": from_l2_caption,
            }
        )
    return out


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

    merged_previous_title_list = data.get("merged_previous_title_list", [])
    if isinstance(merged_previous_title_list, list) and merged_previous_title_list:
        candidate: List[Dict[str, Any]] = []
        for item in merged_previous_title_list:
            if not isinstance(item, dict):
                continue
            candidate.append(
                {
                    "merged_title": item.get("merged_title", ""),
                    "from_title_id": item.get("from_title_id", []),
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

    input_info = data.get("step13_step1_3_input_info_brief_title", {})
    previous_title_items = data.get("previous_title_item", [])
    if not isinstance(previous_title_items, list):
        previous_title_items = []

    raw_text = extract_candidate_raw_text(data)
    method = "unknown"
    normalized_list: Optional[List[Dict[str, Any]]] = None

    parsed_direct = safe_load_json_like(raw_text)
    normalized_list = normalize_merged_title_list(parsed_direct)
    if normalized_list is not None:
        method = "direct_or_loose_parse"
    else:
        if len(raw_text) > 10 and can_parse_merged_title_list(client, judge_model, raw_text):
            fixed_text = chat_gpt_gemini(client, fix_model, get_prompt_fix_format(raw_text))
            parsed_fixed = safe_load_json_like(fixed_text)
            normalized_list = normalize_merged_title_list(parsed_fixed)
            method = "format_fix"
        else:
            prompt = str(input_info.get("prompt", "")).strip()
            if prompt:
                rerun_text = chat_gpt_gemini(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                normalized_list = normalize_merged_title_list(parsed_rerun)
                if normalized_list is not None:
                    data["raw_model_output"] = rerun_text
                if "Error Code" in rerun_text:
                    method = "failed_no_prompt"
                else:
                    method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized_list is not None
    if success:
        l2_caption_map = build_l2_caption_map(
            previous_title_items,
            data.get("merged_previous_title_list", []),
        )
        data["merged_previous_title_list"] = build_merged_previous_title_list(
            normalized_list,
            previous_title_items,
            l2_caption_map,
        )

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
    parser = argparse.ArgumentParser(description="Refine outputs of step13 step1_3_brief_title v1.py")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_3_brief_title\v1\gpt-5.3-chat-latest"
        ),
        help="step13 step1_3 output dir to refine",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_3_brief_title\v1_refine\gpt-5.3-chat-latest"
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
