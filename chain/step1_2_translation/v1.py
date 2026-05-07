import argparse
from functools import partial
import json
import os
import re
import sys
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))

from utils import call_llm, get_long_path


DEFAULT_BASE_DIR = (
    r"causal_chain\test_v6\result\breaking_bad_hierarchical_caption_Hiera_0205_3API_briefadaptlength_20260212"
    r"\step1_data_process"
)

DEFAULT_INPUT_PATHS = [
    os.path.join(DEFAULT_BASE_DIR, "l4_detail.json"),
    os.path.join(DEFAULT_BASE_DIR, "l3_detail.json"),
    os.path.join(DEFAULT_BASE_DIR, "l3_brief.json"),
    os.path.join(DEFAULT_BASE_DIR, "l2_brief.json"),
]

DEFAULT_OPTIONAL_INPUT_PATHS = [
    os.path.join(DEFAULT_BASE_DIR, "l4_brief.json"),
]

DEFAULT_SAVE_DIR = (
    r"causal_chain\test_v6\result\breaking_bad_hierarchical_caption_Hiera_0205_3API_briefadaptlength_20260212"
    r"\step1_2_translation\v1"
)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(get_long_path(parent), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def ensure_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def looks_like_english(text: str) -> Tuple[bool, Dict[str, Any]]:
    sample = text[:20000]
    letters = len(re.findall(r"[A-Za-z]", sample))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", sample))
    words = re.findall(r"[A-Za-z]+", sample)
    ascii_chars = len(re.findall(r"[\x00-\x7F]", sample))
    total_chars = max(len(sample), 1)
    english_word_ratio = len(words) / max(len(sample.split()), 1)
    ascii_ratio = ascii_chars / total_chars

    is_english = letters >= 200 and cjk <= 20 and english_word_ratio >= 0.3 and ascii_ratio >= 0.85
    detail = {
        "letters": letters,
        "cjk_chars": cjk,
        "word_count": len(words),
        "english_word_ratio": english_word_ratio,
        "ascii_ratio": ascii_ratio,
        "sample_length": len(sample),
    }
    return is_english, detail


def build_detection_meta(l4_detail_path: str, max_items: int) -> Dict[str, Any]:
    data = load_json(l4_detail_path)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"l4 detail file must be non-empty dict: {l4_detail_path}")

    sample_items: List[Dict[str, str]] = []
    sample_text_parts: List[str] = []
    for idx, (key, value) in enumerate(data.items()):
        if idx >= max_items:
            break
        text = ensure_text(value)
        sample_items.append({"key": key, "text_preview": text[:500]})
        sample_text_parts.append(text)

    combined_text = "\n\n".join(sample_text_parts)
    is_english, heuristic_detail = looks_like_english(combined_text)
    return {
        "judge_source_path": l4_detail_path,
        "sample_item_count": len(sample_items),
        "sample_items": sample_items,
        "heuristic_detail": heuristic_detail,
        "is_english_show": is_english,
    }


def sanitize_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def get_prompt(file_name: str, item_key: str, item_value: Any) -> str:
    item_json = json.dumps(item_value, ensure_ascii=False, indent=2)
    return f"""
You are a translation assistant for TV-series structured data.

Task:
1. Judge whether the current item value is mainly English.
2. If it is mainly English, translate it into natural Chinese.
3. If it is already Chinese or not mainly English, keep the meaning and output it unchanged.

Hard constraints:
1. Only process the value. Never modify the key.
2. Do not add facts that are not present in the source.
3. Preserve the original facts, order, tone, and paragraph structure.
4. Proper nouns may be translated into common Chinese names when appropriate. If no stable Chinese translation exists, keep the original term.
5. Output must be valid JSON.
6. The JSON object must contain exactly these fields:
   - "is_mainly_english"
   - "translated_value"
7. The type of "translated_value" must stay the same as the input value.

Current file: {file_name}
Current item key: {item_key}
Current item value:
{item_json}
""".strip()


def parse_llm_json(raw_output: str) -> Any:
    text = (raw_output or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    left = text.find("{")
    right = text.rfind("}")
    if left != -1 and right != -1 and left < right:
        return json.loads(text[left : right + 1])
    raise ValueError(f"cannot parse llm output as json: {raw_output[:500]}")


def translate_one(
    client: OpenAI,
    model: str,
    input_path: str,
    input_name: str,
    item_key: str,
    item_value: Any,
) -> Dict[str, Any]:
    prompt = get_prompt(input_name, item_key, item_value)
    raw_output = call_llm(client, model, prompt)
    parsed = parse_llm_json(raw_output)
    if not isinstance(parsed, dict):
        raise TypeError(f"llm output must be dict, got: {type(parsed)}")
    if "translated_value" not in parsed:
        raise KeyError("llm output missing translated_value")

    return {
        "input_path": input_path,
        "input_name": input_name,
        "item_key": item_key,
        "source_value": item_value,
        "translated_value": parsed.get("translated_value"),
        "is_mainly_english_item": bool(parsed.get("is_mainly_english", True)),
        "model": model,
        "prompt": prompt,
        "raw_model_output": raw_output,
    }


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing api key")
    return OpenAI(api_key=api_key, base_url=base_url)


def translate_one_task(task: Tuple[str, Any], client: OpenAI, model: str, input_path: str, input_name: str) -> Dict[str, Any]:
    item_key, item_value = task
    return translate_one(client, model, input_path, input_name, item_key, item_value)


def build_input_path_list(input_paths: List[str], optional_input_paths: List[str]) -> Tuple[List[str], List[str]]:
    existing: List[str] = []
    missing_optional: List[str] = []

    for path in input_paths:
        if not os.path.exists(get_long_path(path)):
            raise FileNotFoundError(f"required input path not found: {path}")
        existing.append(path)

    for path in optional_input_paths:
        if os.path.exists(get_long_path(path)):
            existing.append(path)
        else:
            missing_optional.append(path)

    return existing, missing_optional


def process_one_file(
    client: OpenAI,
    model: str,
    input_path: str,
    save_root: str,
    force: bool,
    pool_size: int,
) -> Dict[str, Any]:
    data = load_json(input_path)
    if not isinstance(data, dict):
        raise TypeError(f"input file must be dict: {input_path}")

    input_name = sanitize_name(input_path)
    item_dir = os.path.join(save_root, "items", input_name)
    merged_path = os.path.join(save_root, "merged", f"{input_name}.json")
    meta_path = os.path.join(save_root, "meta", f"{input_name}.json")
    os.makedirs(get_long_path(item_dir), exist_ok=True)
    os.makedirs(get_long_path(os.path.dirname(merged_path)), exist_ok=True)
    os.makedirs(get_long_path(os.path.dirname(meta_path)), exist_ok=True)

    merged_data: Dict[str, Any] = {}
    item_count = 0
    english_item_count = 0
    pending_tasks: List[Tuple[str, Any]] = []

    for item_key, item_value in data.items():
        item_count += 1
        item_path = os.path.join(item_dir, f"{item_key}.json")

        if os.path.exists(get_long_path(item_path)) and not force:
            item_result = load_json(item_path)
            if item_result.get("is_mainly_english_item"):
                english_item_count += 1
            merged_data[item_key] = item_result.get("translated_value")
            continue

        pending_tasks.append((item_key, item_value))

    if pending_tasks:
        worker = partial(
            translate_one_task,
            client=client,
            model=model,
            input_path=input_path,
            input_name=input_name,
        )
        if pool_size <= 1:
            generated_results = [worker(task) for task in pending_tasks]
        else:
            with Pool(pool_size) as pool:
                generated_results = pool.map(worker, pending_tasks)

        for item_result in generated_results:
            item_key = item_result["item_key"]
            item_path = os.path.join(item_dir, f"{item_key}.json")
            dump_json(item_path, item_result)
            if item_result.get("is_mainly_english_item"):
                english_item_count += 1
            merged_data[item_key] = item_result.get("translated_value")

    ordered_merged_data: Dict[str, Any] = {}
    for item_key in data.keys():
        ordered_merged_data[item_key] = merged_data.get(item_key)
    merged_data = ordered_merged_data
    dump_json(merged_path, merged_data)

    file_meta = {
        "input_path": input_path,
        "input_name": input_name,
        "item_count": item_count,
        "english_item_count": english_item_count,
        "item_dir": item_dir,
        "merged_path": merged_path,
    }
    dump_json(meta_path, file_meta)
    return file_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="If the show is mainly English, translate l4/l3/l2 step1 data into Chinese with one LLM call per item."
    )
    parser.add_argument(
        "--input-paths",
        nargs="+",
        default=DEFAULT_INPUT_PATHS,
        help="Required json files to translate. Each file must be a dict.",
    )
    parser.add_argument(
        "--optional-input-paths",
        nargs="*",
        default=DEFAULT_OPTIONAL_INPUT_PATHS,
        help="Optional json files. Missing paths are skipped.",
    )
    parser.add_argument(
        "--judge-path",
        type=str,
        default=os.path.join(DEFAULT_BASE_DIR, "l4_detail.json"),
        help="Use this file to judge whether the whole show is mainly English.",
    )
    parser.add_argument("--judge-sample-items", type=int, default=8)
    parser.add_argument("--save-dir", type=str, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    parser.add_argument("--pool-size", type=int, default=8, help="Number of worker threads for item-level translation.")
    parser.add_argument("--force", action="store_true", help="Regenerate item files even if they already exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("missing api key")

    input_paths, missing_optional = build_input_path_list(args.input_paths, args.optional_input_paths)
    judge_meta = build_detection_meta(args.judge_path, args.judge_sample_items)

    save_root = os.path.join(args.save_dir, args.model)
    os.makedirs(get_long_path(save_root), exist_ok=True)

    summary: Dict[str, Any] = {
        "judge_meta": judge_meta,
        "missing_optional_input_paths": missing_optional,
        "processed_files": [],
        "skipped_files": [],
        "save_root": save_root,
        "model": args.model,
    }

    dump_json(os.path.join(save_root, "summary.json"), summary)

    if not judge_meta["is_english_show"]:
        summary["skipped_files"] = input_paths
        summary["message"] = "Show is not mainly English by heuristic judgment, skip translation."
        dump_json(os.path.join(save_root, "summary.json"), summary)
        print(summary["message"])
        print(f"save_root={save_root}")
        return

    client = init_openai_client(args.api_key, args.base_url)
    for input_path in input_paths:
        print(f"processing: {input_path}")
        file_meta = process_one_file(
            client,
            args.model,
            input_path,
            save_root,
            args.force,
            args.pool_size,
        )
        summary["processed_files"].append(file_meta)
        dump_json(os.path.join(save_root, "summary.json"), summary)

    summary["message"] = "Translation finished."
    dump_json(os.path.join(save_root, "summary.json"), summary)
    print(summary["message"])
    print(f"processed_file_count={len(summary['processed_files'])}")
    print(f"save_root={save_root}")


if __name__ == "__main__":
    main()
