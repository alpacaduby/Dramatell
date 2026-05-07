import argparse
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

from utils import call_llm, get_long_path


REFINE_INFO_KEY = "step5_step2_summary_output_refine_info"


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def parse_plain_text_output(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```text", "").replace("```", "").strip()
    return cleaned


def chat_llm(client: OpenAI, model: str, prompt: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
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
    text = re.sub(r"^```(?:text)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def is_valid_summary_s4(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned or len(cleaned) < 10:
        return False
    if "Error" in cleaned:
        return False
    return True


def continue_process(save_path: str) -> bool:
    if not os.path.exists(save_path):
        return False
    try:
        data = load_json(save_path)
        refine_info = data.get(REFINE_INFO_KEY, )
        return bool(refine_info.get("success", False))
    except Exception:
        return False


def process_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        src_path,
        dst_path,
        client,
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

    raw_output = data.get("input_info_summary_S4", {}).get("raw_model_output", "")
    summary_s4 = data.get("summary_S4", "")
    method = "unknown"
    success = False

    if is_valid_summary_s4(summary_s4):
        method = "already_valid"
        success = True
    else:
        # Try to parse raw_model_output
        candidate = parse_plain_text_output(raw_output)
        if is_valid_summary_s4(candidate):
            data["summary_S4"] = candidate
            method = "parse_raw_output"
            success = True
        else:
            # Rerun with stored prompt
            prompt = str(data.get("input_info_summary_S4", {}).get("prompt_full", "")).strip()
            if prompt:
                rerun_text = chat_llm(client, rerun_model, prompt)
                candidate = parse_plain_text_output(rerun_text)
                if is_valid_summary_s4(candidate):
                    data["summary_S4"] = candidate
                    data["input_info_summary_S4"]["raw_model_output"] = rerun_text
                    method = "rerun_prompt"
                    success = True
                else:
                    method = "failed_rerun"
            else:
                method = "failed_no_prompt"

    data[REFINE_INFO_KEY] = {
        "success": success,
        "method": method,
        "fix_model": fix_model,
        "rerun_model": rerun_model,
        "source_file": src_path,
    }

    dump_json(dst_path, data)
    return {"file": src_path, "status": "ok" if success else "failed", "method": method}


def collect_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for root, _, names in os.walk(input_dir):
        for name in names:
            if name.endswith(".json") and not name.startswith("_"):
                files.append(os.path.join(root, name))
    return sorted(files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine outputs of step5 step2_summary v1.py")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_summary\target_total_chars_60000\gemini-3.1-pro-preview",
        help="寰呬慨姝ｈ緭鍑虹洰褰?,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_summary_refine\target_total_chars_60000\gemini-3.1-pro-preview",
        help="淇鍚庣殑杈撳嚭鐩綍",
    )
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--base_url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--fix_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--rerun_model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--processes", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("缂哄皯 API Key")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_json_files(input_dir)
    if not src_files:
        print(f"鏈壘鍒?json 鏂囦欢: {input_dir}")
        return

    tasks: List[Tuple[Any, ...]] = []
    for src_path in src_files:
        rel_path = os.path.relpath(src_path, input_dir)
        dst_path = os.path.join(output_dir, rel_path)
        tasks.append((src_path, dst_path, client, args.fix_model, args.rerun_model, args.overwrite))

    # with Pool(args.processes) as pool:
    #     results = pool.map(process_one, tasks)
    results = []
    for task in tasks:
        results.append(process_one(task))

    ok_cnt = sum(1 for x in results if x["status"] == "ok")
    failed_cnt = sum(1 for x in results if x["status"] == "failed")
    skip_cnt = sum(1 for x in results if x["status"] == "skip_exists")
    print(f"瀹屾垚: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, skip_exists={skip_cnt}, output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
