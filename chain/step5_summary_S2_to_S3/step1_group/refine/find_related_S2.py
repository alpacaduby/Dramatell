import argparse
import ast
import json
import os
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

REFINE_INFO_KEY = "step5_step1_group_output_refine_info"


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
        return None


def get_prompt_judge_parseable(raw_text: str) -> str:
    return f"""
鍒ゆ柇涓嬮潰鏂囨湰鏄惁鍙В鏋愪负濡備笅 JSON List锛?[
  {{
    "caption_id": [...],
    "title": "...",
    "summary_brief": "..."
  }}
]

鍙В鏋愯緭鍑猴細{{"can_parse": true}}
涓嶅彲瑙ｆ瀽杈撳嚭锛歿{"can_parse": false}}
涓嶈杈撳嚭浠讳綍鍏朵粬鍐呭銆?
寰呭垽鏂枃鏈細
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
璇锋妸杈撳叆鍐呭淇涓轰弗鏍煎彲瑙ｆ瀽鐨?JSON锛屼笖浠呰緭鍑?JSON锛屼笉瑕?markdown 鍖呰９锛屼笉瑕佽В閲娿€?鐩爣缁撴瀯锛?[
  {{
    "caption_id": [...],
    "title": "...",
    "summary_brief": "..."
  }}
]

杈撳叆锛?{raw_text}
""".strip()


def can_parse_related_list(client: OpenAI, model: str, raw_text: str) -> bool:
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def standardize_batch_summary_info(raw_info: Any) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    if not isinstance(raw_info, dict):
        return out
    for k, v in raw_info.items():
        try:
            idx = int(k)
        except Exception:
            continue
        if isinstance(v, dict):
            out[idx] = v
    return out


def standardize_batch_summary_ids(raw_ids: Any) -> List[int]:
    if not isinstance(raw_ids, list):
        return []
    out: List[int] = []
    for v in raw_ids:
        try:
            out.append(int(v))
        except Exception:
            continue
    return sorted(set(out))


def normalize_caption_id_list(raw_caption_id: Any, valid_ids: set) -> List[int]:
    if isinstance(raw_caption_id, list):
        values = raw_caption_id
    elif raw_caption_id in (None, ""):
        values = []
    else:
        values = [raw_caption_id]

    normalized: List[int] = []
    for value in values:
        if isinstance(value, int):
            if value in valid_ids:
                normalized.append(value)
            continue

        value_str = str(value).strip()
        if value_str.isdigit():
            value_int = int(value_str)
            if value_int in valid_ids:
                normalized.append(value_int)

    return sorted(set(normalized))


def normalize_related_items(parsed_obj: Any, valid_ids: set) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(parsed_obj, list):
        return None

    out: List[Dict[str, Any]] = []
    for item in parsed_obj:
        if not isinstance(item, dict):
            continue

        caption_id = normalize_caption_id_list(item.get("caption_id", []), valid_ids)
        title = item.get("title", "")
        if title is None:
            title = ""
        summary_brief = item.get("summary_brief", "")
        if summary_brief is None:
            summary_brief = ""

        out.append(
            {
                "caption_id": caption_id,
                "title": str(title),
                "summary_brief": str(summary_brief),
            }
        )
    return out


def decorate_relations(
    normalized_related_list: List[Dict[str, Any]],
    batch_raw_info: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    decorated: List[Dict[str, Any]] = []
    for item in normalized_related_list:
        ids = item.get("caption_id", [])
        if not isinstance(ids, list):
            ids = []

        from_title: Dict[int, Any] = {}
        from_caption: Dict[int, Any] = {}
        from_keywords: Dict[int, Any] = {}
        from_file: Dict[int, Any] = {}
        valid_item_ids: List[int] = []

        for idx in ids:
            if idx not in batch_raw_info:
                continue
            valid_item_ids.append(idx)
            from_title[idx] = batch_raw_info[idx].get("summary_S2_title", "")
            from_caption[idx] = batch_raw_info[idx].get("summary_S2_caption", "")
            from_keywords[idx] = batch_raw_info[idx].get("summary_S2_keywords", {})
            from_file[idx] = batch_raw_info[idx].get("from_file", "")

        valid_item_ids = sorted(set(valid_item_ids))
        decorated.append(
            {
                "related_summary_S2_id_list": valid_item_ids,
                "len_related_summary_S2_id_list": len(valid_item_ids),
                "summary_S3_title(tmp)": item.get("title", ""),
                "summary_S3_caption(tmp)": item.get("summary_brief", ""),
                "from_summary_S2_title": from_title,
                "from_summary_S2_caption": from_caption,
                "from_summary_S2_keywords": from_keywords,
                "from_summary_S2_file": from_file,
            }
        )

    return decorated


def continue_process(save_path: str) -> bool:
    if not os.path.exists(save_path):
        return False
    try:
        data = load_json(save_path)
        refine_info = data.get(REFINE_INFO_KEY, {})
        return bool(refine_info.get("success", False))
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

    if overwrite and os.path.exists(dst_path):
        data = load_json(dst_path)
    else:
        data = load_json(src_path)

    try:
        input_info = data.get("step5_input_info_summary_S2_relation", {})
    except Exception:
        input_info = data.get("step5_step1_input_info_summary_S2_relation", {})

    batch_raw_info = standardize_batch_summary_info(input_info.get("batch_summary_S2_info", {}))
    batch_ids = standardize_batch_summary_ids(input_info.get("batch_summary_S2_ids", []))
    valid_ids = set(batch_raw_info.keys()) | set(batch_ids)

    related_raw = data.get("related_summary_S2_id_list", "")
    method = "unknown"
    normalized_related: Optional[List[Dict[str, Any]]] = None

    parsed_direct = related_raw if isinstance(related_raw, list) else safe_load_json_like(str(related_raw))
    normalized_related = normalize_related_items(parsed_direct, valid_ids)
    if normalized_related is not None:
        method = "direct_or_loose_parse"
    else:
        raw_text = str(related_raw)
        if len(raw_text) > 10 and can_parse_related_list(client, judge_model, raw_text):
            fixed_text = call_llm(client, fix_model, get_prompt_fix_format(raw_text))
            parsed_fixed = safe_load_json_like(fixed_text)
            normalized_related = normalize_related_items(parsed_fixed, valid_ids)
            method = "format_fix"
        else:
            prompt = str(input_info.get("prompt", "")).strip()
            if prompt:
                rerun_text = call_llm(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                normalized_related = normalize_related_items(parsed_rerun, valid_ids)
                method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized_related is not None
    if success:
        data["related_summary_S2_id_list"] = normalized_related
        data["summary_S2_relation"] = decorate_relations(normalized_related, batch_raw_info)

    try:
        data["step5_step1_input_info_summary_S2_relation"] = data["step5_input_info_summary_S2_relation"]
        del data["step5_input_info_summary_S2_relation"]
    except Exception:
        pass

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


def collect_batch_json_files(input_dir: str, selected_models: List[str]) -> List[str]:
    files: List[str] = []
    selected_models = selected_models or []

    for root, _, names in os.walk(input_dir):
        for name in names:
            if not (name.startswith("batch_") and name.endswith(".json")):
                continue

            full_path = os.path.join(root, name)
            if selected_models:
                matched = any(model_name in full_path for model_name in selected_models)
                if not matched:
                    continue

            files.append(full_path)

    return sorted(files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine outputs of step5 find_related_S2.py")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_group\find_related_summary_S2\chunk_size_40000_overlap_2000",
        help="寰呬慨姝ｈ緭鍑虹洰褰?,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_group\find_related_summary_S2_refine\chunk_size_40000_overlap_2000",
        help="淇鍚庣殑杈撳嚭鐩綍",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="LLM API Key",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API Base URL",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1-mini",
        help="鍒ゅ畾鍙В鏋愭€х殑妯″瀷",
    )
    parser.add_argument(
        "--fix_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="鏍煎紡淇妯″瀷",
    )
    parser.add_argument(
        "--rerun_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="閲嶈窇 prompt 妯″瀷",
    )
    parser.add_argument(
        "--selected_models",
        type=str,
        nargs="+",
        default=["gpt-5.3-chat-latest", "gemini-3.1-pro-preview"],
        help="浠呭鐞嗚繖浜涙ā鍨嬭矾寰勪笅鐨?batch 鏂囦欢",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=20,
        help="骞惰绾跨▼鏁帮紙褰撳墠瀹炵幇椤哄簭澶勭悊锛?,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="瑕嗙洊 output_dir 宸叉湁鏂囦欢閲嶆柊澶勭悊",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_batch_json_files(input_dir, selected_models=args.selected_models)
    if not src_files:
        print(f"鏈壘鍒?batch_*.json: {input_dir}")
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

    results = []
    for task in tasks:
        results.append(process_one(task))

    ok_cnt = sum(1 for x in results if x["status"] == "ok")
    failed_cnt = sum(1 for x in results if x["status"] == "failed")
    skip_cnt = sum(1 for x in results if x["status"] == "skip_exists")

    print(
        f"瀹屾垚: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, skip_exists={skip_cnt}, output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()

