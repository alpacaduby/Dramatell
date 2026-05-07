import argparse
import ast
import json
import os
import re
import sys
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import call_llm, get_long_path


REFINE_INFO_KEY = "step13_step2_2_group_output_refine_info"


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


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def extract_json_fragment(text: str) -> str:
    text = str(text or "").strip()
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
涓嶈杈撳嚭浠讳綍鍏朵粬鍐呭銆?寰呭垽鏂枃鏈細
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
璇锋妸杈撳叆鍐呭淇涓轰弗鏍煎彲瑙ｆ瀽鐨?JSON锛屽苟涓斾粎杈撳嚭 JSON锛屼笉瑕?markdown 鍖呰９锛屼笉瑕佽В閲娿€傜洰鏍囩粨鏋勶細
[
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


def standardize_prompt_input(raw_info: Any) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(raw_info, dict):
        return out
    for k, v in raw_info.items():
        sid = normalize_id(k)
        if not sid or not isinstance(v, dict):
            continue
        out[sid] = v
    return out


def normalize_caption_id_list(raw_caption_id: Any, valid_ids: set) -> List[str]:
    if isinstance(raw_caption_id, list):
        values = raw_caption_id
    elif raw_caption_id in (None, ""):
        values = []
    else:
        values = [raw_caption_id]

    normalized: List[str] = []
    for value in values:
        sid = normalize_id(value)
        if sid and sid in valid_ids:
            normalized.append(sid)
    return deduplicate_preserve_order(normalized)


def normalize_related_items(parsed_obj: Any, valid_ids: set) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(parsed_obj, list):
        return None

    out: List[Dict[str, Any]] = []
    for item in parsed_obj:
        if not isinstance(item, dict):
            continue

        out.append(
            {
                "caption_id": normalize_caption_id_list(item.get("caption_id", []), valid_ids),
                "title": str(item.get("title", "") or ""),
                "summary_brief": str(item.get("summary_brief", "") or ""),
            }
        )
    return out


def decorate_relations(
    normalized_related_list: List[Dict[str, Any]],
    batch_info: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    decorated: List[Dict[str, Any]] = []
    for item in normalized_related_list:
        ids = item.get("caption_id", [])
        if not isinstance(ids, list):
            ids = []

        valid_item_ids: List[str] = []
        from_l3_caption: Dict[str, str] = {}
        for sid in ids:
            if sid not in batch_info:
                continue
            valid_item_ids.append(sid)
            from_l3_caption[sid] = str(batch_info[sid].get("caption", "") or "")

        valid_item_ids = deduplicate_preserve_order(valid_item_ids)
        if not valid_item_ids:
            continue

        decorated.append(
            {
                "related_l3_id_list": valid_item_ids,
                "len_related_l3_id_list": len(valid_item_ids),
                "summary_S1_title(tmp)": item.get("title", ""),
                "summary_S1_caption(tmp)": item.get("summary_brief", ""),
                "from_l3_caption": from_l3_caption,
            }
        )
    return decorated


def continue_process(save_path: str) -> bool:
    if not os.path.exists(get_long_path(save_path)):
        return False
    try:
        data = load_json(save_path)
        refine_info = data.get(REFINE_INFO_KEY, {})
        return bool(refine_info.get("success", False))
    except Exception:
        return False


def extract_candidate_raw_text(data: Dict[str, Any]) -> str:
    related_raw = data.get("related_l3_id_list", "")
    if isinstance(related_raw, str) and related_raw.strip():
        return related_raw
    if isinstance(related_raw, list):
        return json.dumps(related_raw, ensure_ascii=False)

    raw_output = data.get("raw_model_output", "")
    if isinstance(raw_output, str):
        return raw_output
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

    if overwrite and os.path.exists(get_long_path(dst_path)):
        data = load_json(dst_path)
    else:
        data = load_json(src_path)

    input_info = data.get("step13_step2_2_input_info_l3_relation", {})
    batch_info = standardize_prompt_input(input_info.get("prompt_input", {}))
    valid_ids = set(batch_info.keys())

    raw_text = extract_candidate_raw_text(data)
    related_raw = data.get("related_l3_id_list", "")

    method = "unknown"
    normalized_related: Optional[List[Dict[str, Any]]] = None

    parsed_direct = related_raw if isinstance(related_raw, list) else safe_load_json_like(raw_text)
    normalized_related = normalize_related_items(parsed_direct, valid_ids)
    if normalized_related is not None:
        method = "direct_or_loose_parse"
    else:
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
                data["raw_model_output"] = rerun_text
                method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized_related is not None
    if success:
        data["related_l3_id_list"] = normalized_related
        data["l3_relation"] = decorate_relations(normalized_related, batch_info)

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


def collect_group_json_files(input_dir: str, selected_models: List[str]) -> List[str]:
    files: List[str] = []
    selected_models = selected_models or []

    for root, _, names in os.walk(get_long_path(input_dir)):
        for name in names:
            if not (name.startswith("group_") and name.endswith(".json")):
                continue

            full_path = os.path.join(root, name)
            if selected_models and not any(model_name in full_path for model_name in selected_models):
                continue
            files.append(full_path)

    return sorted(files, key=lambda x: numeric_sort_key(os.path.splitext(os.path.basename(x))[0]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine outputs of step13 step2_2 find_related_l3 v1_short_with_brief_title_personfirst.py"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_2_find_related_l3\v1_short_with_brief_title_personfirst"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_2_find_related_l3\v1_short_with_brief_title_personfirst_refine"
        ),
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1-mini",
    )
    parser.add_argument(
        "--fix_model",
        type=str,
        default="gpt-5.3-chat-latest",
    )
    parser.add_argument(
        "--rerun_model",
        type=str,
        default="gpt-5.3-chat-latest",
    )
    parser.add_argument(
        "--selected_models",
        type=str,
        nargs="+",
        default=["gemini-3.1-pro-preview"],
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_group_json_files(input_dir, selected_models=args.selected_models)
    if not src_files:
        print(f"no group_*.json found: {input_dir}")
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
