import argparse
import copy
import json
import os
import re
import sys
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
你将收到两个输入：
1. previous_title: 这些主题已在上游出现，禁止复用或改写复用。
2. info_dict: {l2_id: {caption, implicit_info}}。

任务：
1. 仅基于 info_dict，将 l2_id 分成若干“事件/关系主题组”。
2. 每组内部的 l2_id 需要具有明确叙事关联（时间推进、因果、人物关系、同一任务等）。
3. 标题必须具体，不能空泛，并且不能与 previous_title 语义重复。
4. 允许一个 l2_id 出现在多个组；必须尽量覆盖所有 l2_id。

输出要求（只能输出 JSON 列表）：
[
  {{
    "caption_id": ["l2_id_1", "l2_id_2"],
    "title": "中文主题标题",
    "summary_brief": "简要说明，并在叙述中标明关键信息来自哪些 l2_id"
  }}
]

不要输出任何额外文字。

previous_title:
{previous_title}

info_dict:
{info_dict}
""".strip()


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


def ensure_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        out = [normalize_id(x) for x in values]
        return [x for x in out if x]
    if values is None:
        return []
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


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    return cleaned


def parse_llm_output(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return payload


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def load_related_s4_groups(path: str) -> List[Dict[str, Any]]:
    raw = load_json(path)
    if not isinstance(raw, list):
        raise TypeError(f"merged_related_S4_info must be list: {path}")

    groups: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        related_s4_ids = sorted(set(ensure_str_list(item.get("related_S4_id_list", []))), key=numeric_sort_key)
        groups.append(
            {
                "group_index": idx,
                "related_S4_id_list": related_s4_ids,
                "source_related_S4_group_info": copy.deepcopy(item),
            }
        )
    return groups


def load_s4_to_l2_map(path: str) -> Dict[str, List[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"s4->l2 json must be dict: {path}")

    mapping = raw.get("all_related_S4_to_l2", {})
    if not isinstance(mapping, dict):
        raise TypeError("all_related_S4_to_l2 must be dict")

    out: Dict[str, List[str]] = {}
    for s4_id, l2_ids in mapping.items():
        key = normalize_id(s4_id)
        if not key:
            continue
        out[key] = sorted(set(ensure_str_list(l2_ids)), key=numeric_sort_key)
    return out


def load_l2_title_map(path: str) -> Dict[str, List[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"l2 title json must be dict: {path}")

    items = raw.get("l2_id_to_title", [])
    if not isinstance(items, list):
        raise TypeError("l2_id_to_title must be list")

    out: Dict[str, List[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        l2_id = normalize_id(item.get("l2_id"))
        if not l2_id:
            continue
        titles = [str(x or "").strip() for x in item.get("title_list", []) if str(x or "").strip()]
        out[l2_id] = deduplicate_preserve_order(titles)
    return out


def load_l2_caption_map(path: str) -> Dict[str, str]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"s1->l2 caption json must be dict: {path}")

    items = raw.get("s1_id_to_from_l2_brief_caption", [])
    if not isinstance(items, list):
        raise TypeError("s1_id_to_from_l2_brief_caption must be list")

    out: Dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        l2_dict = item.get("from_l2_brief_caption", {})
        if not isinstance(l2_dict, dict):
            continue
        for l2_id, caption in l2_dict.items():
            key = normalize_id(l2_id)
            if key and key not in out:
                out[key] = str(caption or "")
    return out


def build_l2_batch_info(
    related_s4_ids: List[str],
    s4_to_l2_map: Dict[str, List[str]],
    l2_caption_map: Dict[str, str],
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    merged_l2_ids: List[str] = []
    missing_s4_ids: List[str] = []
    missing_l2_caption_ids: List[str] = []

    for s4_id in related_s4_ids:
        l2_ids = s4_to_l2_map.get(s4_id, [])
        if not l2_ids:
            missing_s4_ids.append(s4_id)
            continue
        merged_l2_ids.extend(l2_ids)

    merged_l2_ids = sorted(set(merged_l2_ids), key=numeric_sort_key)
    batch_info: Dict[str, Dict[str, str]] = {}
    for l2_id in merged_l2_ids:
        caption = l2_caption_map.get(l2_id, "")
        if not caption:
            missing_l2_caption_ids.append(l2_id)
        batch_info[l2_id] = {"caption": caption, "implicit_info": ""}

    detail = {
        "missing_related_S4_id_list": sorted(set(missing_s4_ids), key=numeric_sort_key),
        "missing_l2_caption_id_list": sorted(set(missing_l2_caption_ids), key=numeric_sort_key),
        "possible_related_l2_id_list": merged_l2_ids,
    }
    return batch_info, detail


def build_previous_titles(l2_ids: List[str], l2_title_map: Dict[str, List[str]]) -> List[str]:
    previous_titles: List[str] = []
    for l2_id in l2_ids:
        previous_titles.extend(l2_title_map.get(l2_id, []))
    return deduplicate_preserve_order(previous_titles)


def get_prompt(info_dict: Dict[str, Dict[str, str]], previous_title: List[str]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict, previous_title=previous_title)


def decorate_relations(
    parsed_output: Any,
    batch_info: Dict[str, Dict[str, str]],
    l2_title_map: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        return []

    decorated: List[Dict[str, Any]] = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        raw_ids = item.get("caption_id", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        normalized_ids: List[str] = []
        from_l2_caption: Dict[str, str] = {}
        from_l2_title: Dict[str, List[str]] = {}
        for rid in raw_ids:
            l2_id = normalize_id(rid)
            if not l2_id or l2_id not in batch_info:
                continue
            normalized_ids.append(l2_id)
            from_l2_caption[l2_id] = batch_info[l2_id].get("caption", "")
            from_l2_title[l2_id] = l2_title_map.get(l2_id, [])

        normalized_ids = sorted(set(normalized_ids), key=numeric_sort_key)
        if not normalized_ids:
            continue

        decorated.append(
            {
                "related_l2_id_list": normalized_ids,
                "len_related_l2_id_list": len(normalized_ids),
                "summary_S1_title(tmp)": item.get("title", ""),
                "summary_S1_caption(tmp)": item.get("summary_brief", ""),
                "from_l2_brief_caption": from_l2_caption,
                "from_l2_previous_title": from_l2_title,
            }
        )
    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_info, batch_info, group_detail, previous_title, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(batch_info, previous_title)
        print(
            f"group={group_info['group_index']}, l2_size={len(batch_info)}, prompt_len={len(prompt)}"
        )
        try:
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, batch_info, args_dict["l2_title_map"])
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_l2_id_list": parsed_output,
        "previous_title": previous_title,
        "l2_relation": relation_output,
        "group_index": group_info["group_index"],
        "group_size": len(batch_info),
        "group_total_caption_len": sum(len(str(x.get("caption", ""))) for x in batch_info.values()),
        "related_S4_id_list": group_info["related_S4_id_list"],
        "possible_related_l2_id_list": group_detail["possible_related_l2_id_list"],
        "missing_related_S4_id_list": group_detail["missing_related_S4_id_list"],
        "missing_l2_caption_id_list": group_detail["missing_l2_caption_id_list"],
        "source_related_S4_group_info": copy.deepcopy(group_info["source_related_S4_group_info"]),
        "step13_step2_input_info_l2_relation": {
            "related_s4_path": args_dict["related_s4_path"],
            "s4_to_l2_path": args_dict["s4_to_l2_path"],
            "l2_title_path": args_dict["l2_title_path"],
            "l2_caption_path": args_dict["l2_caption_path"],
            "group_index": group_info["group_index"],
            "prompt_input": batch_info,
            "prompt": prompt,
            "model": args_dict["model"],
        },
        "raw_model_output": raw_output,
        "error": llm_error,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="step13/step2: map related S4 -> l2, build previous_title from l2 titles, then run LLM grouping."
    )
    parser.add_argument(
        "--related-s4-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step7_find_related_S4\step2_merge_group\chunk_size_40000_overlap_10000\v3\step2_sorted_by_first\step2_0.7_1.7_0.8\merged_related_S4_info.json"
        ),
        help="Path to merged_related_S4_info.json",
    )
    parser.add_argument(
        "--s4-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge\possible_related_l2_based_on_related_S4_id.json"
        ),
        help="Path to possible_related_l2_based_on_related_S4_id.json",
    )
    parser.add_argument(
        "--l2-title-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_1_l2_title\v1\l2_id_to_title_up.json"
        ),
        help="Path to l2_id_to_title_up.json",
    )
    parser.add_argument(
        "--l2-caption-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_3_extract_l2_id\v1\s1_id_to_from_l2_brief_caption.json"
        ),
        help="Path to s1_id_to_from_l2_brief_caption.json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_find_related_l2\v1_wo_previous_title"
        ),
        help="Output directory",
    )
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="LLM model name")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""), help="LLM API key")
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1", help="LLM API base URL")
    parser.add_argument("--pool-size", type=int, default=12, help="number of worker threads")
    parser.add_argument("--batch-limit", type=int, default=None, help="limit number of groups")
    parser.add_argument("--disable-llm-grouping", action="store_true", help="skip LLM processing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    groups = load_related_s4_groups(args.related_s4_path)
    if not groups:
        raise ValueError("no valid related S4 groups found")

    s4_to_l2_map = load_s4_to_l2_map(args.s4_to_l2_path)
    l2_title_map = load_l2_title_map(args.l2_title_path)
    l2_caption_map = load_l2_caption_map(args.l2_caption_path)

    if args.batch_limit is not None:
        groups = groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    args_dict = {
        "related_s4_path": args.related_s4_path,
        "s4_to_l2_path": args.s4_to_l2_path,
        "l2_title_path": args.l2_title_path,
        "l2_caption_path": args.l2_caption_path,
        "l2_title_map": l2_title_map,
        "model": args.model,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for group in groups:
        batch_info, group_detail = build_l2_batch_info(group["related_S4_id_list"], s4_to_l2_map, l2_caption_map)
        previous_title = build_previous_titles(group_detail["possible_related_l2_id_list"], l2_title_map)
        save_path = os.path.join(out_dir, f"group_{group['group_index']}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue

        tasks.append((group, batch_info, group_detail, previous_title, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))

    outputs = sorted(outputs, key=lambda x: numeric_sort_key(x.get("group_index", "")))
    print(f"done. total_groups={len(groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
