import argparse
import copy
import json
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
我将为你提供一个描述视频内容的字典 `info_dict`。
# 输入数据格式
- `info_dict` 的格式为 `{{idx: id_info}}`。
- `idx` 是**片段的唯一字符串标识**，所有片段按时间顺序排列，**idx为字符串类型，绝非数字，禁止转换为数字、禁止缩写、禁止编造**。
- `id_info` 中包含字段：`caption`（片段直观描述）、`implicit_info`（隐含信息）。

# 核心任务
你的任务是：
1.  深入分析整个 `info_dict`，梳理所有视频片段的时间线与内在逻辑关联。
2.  将所有片段（`idx`）分组成不同的**独立逻辑事件**，严格遵守以下硬性要求：
    - 为每个事件拟定**明确、具体的事件性主题**：**严禁使用宽泛主题**（如时代巨变、家庭生活、社会变迁等），必须是具象可落地的主题（例如：A和B因买菜发生争执、A参加比赛的完整过程、C向D表白并确定关系、主角寻找丢失的物品）；
    - 构成事件的所有片段**必须100%贴合该事件主题**，无关、不匹配的片段**绝对不列入**，保证分组精简、主题纯粹；
    - 一个片段可归属多个事件分组，一个事件可包含不连续的片段。
3.  准确列出构成每个事件的所有片段标识。
4.  为每个事件撰写总结 (`summary_brief`)：字数≈40×该事件的片段数，重点交代剧情，覆盖所有核心情节+细节+隐含信息，标注对应片段ID（如ID:xxx）。
5.  挖掘多维度逻辑链（因果、任务、人物、物品），生成**完整且多样**的片段分组，尽可能覆盖所有合理的事件集合。
7.  严格忽略文本句末的数字标识[0/1/2...]，**仅根据idx和内容逻辑分组**，严禁使用数字标识作为分类依据。

# 分组与描述强制规则
1.  **事件主题规则**：主题必须具体、有明确的行为/关系/过程，禁止宽泛笼统。
2.  **片段匹配规则**：仅保留贴合事件主题的片段，无关片段必须剔除，保证分组精简。
3.  **逻辑关联规则**：基于因果、目的、人物故事线、物体追踪建立完整逻辑链。
4.  **ID强制规则**：仅使用输入中真实存在的字符串idx，严禁修改、转换、编造、新增。

# 输出格式要求
1.  **唯一输出**：仅输出标准JSON列表，无任何额外文字、解释、标点。
2.  **列表元素**：每个元素为字典，包含两个固定键：
    - `"caption_id"`: 字符串列表，严格使用输入的原始idx，无修改；
    - `"summary_brief"`: 事件中文总结，符合字数要求。
3.  **格式示例**：
    输入: `{{'test_0': {{'caption': 'A和B在车上'}}, 'test_1': {{'caption': 'A和B开车前往公园'}}}}`
    输出: `[{"caption_id": ["test_0", "test_1"], "summary_brief": "test_0中A和B同处车内，test_1中二人开车前往公园，行程连贯，结伴出行的事件完整展开"}]`
4.  输出必须为合法JSON，所有内容为中文，ID完全匹配输入。

现在，请处理以下 info_dict：
{info_dict}
""".strip()

def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step7/step1: group S4 captions by size and regroup in chunk by LLM with multiprocessing")
    parser.add_argument(
        "--input-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step4_process_S4\S4_info.json",
        help="S4_info.json path",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group",
        help="group output dir",
    )
    parser.add_argument("--chunk-size", type=int, default=30000, help="max chars per group")
    parser.add_argument("--overlap", type=int, default=10000, help="overlap chars between adjacent groups")
    parser.add_argument("--batch-limit", type=int, default=10, help="limit number of output groups")
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest", help="LLM model name")
    parser.add_argument("--api-key", type=str, default="", help="LLM API key")
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1", help="LLM API base URL")
    parser.add_argument("--disable-llm-grouping", action="store_true", help="skip LLM regrouping inside each chunk")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 1))),
        help="number of worker processes",
    )
    return parser.parse_args()


def parse_s4_index(s4_id: str) -> Tuple[int, Any]:
    raw = str(s4_id or "")
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def normalize_s4_items(data: Any) -> List[Dict[str, Any]]:
    if not isinstance(data, list):
        raise TypeError("S4_info.json must be a list")

    items: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue

        s4_id = item.get("S4_id")
        if s4_id is None:
            continue

        s4_caption = item.get("S4_caption", "")
        if s4_caption is None:
            s4_caption = ""
        if not isinstance(s4_caption, str):
            s4_caption = str(s4_caption)

        row = dict(item)
        row["S4_caption"] = s4_caption
        items.append(row)

    items.sort(key=lambda x: parse_s4_index(str(x.get("S4_id", ""))))
    return items


def split_by_caption_length(
    items: List[Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> List[List[Dict[str, Any]]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    groups: List[List[Dict[str, Any]]] = []
    current_group: List[Dict[str, Any]] = []
    current_len = 0

    def item_len(x: Dict[str, Any]) -> int:
        return len(str(x.get("S4_caption", "")))

    def calc_overlap_slice(group: List[Dict[str, Any]], max_overlap: int) -> Tuple[List[Dict[str, Any]], int]:
        if max_overlap <= 0 or not group:
            return [], 0
        picked: List[Dict[str, Any]] = []
        total = 0
        for it in reversed(group):
            length = item_len(it)
            if total + length > max_overlap:
                break
            picked.append(it)
            total += length
        picked.reverse()
        return picked, total

    for item in items:
        length = item_len(item)

        if current_group and current_len + length > chunk_size:
            groups.append(current_group)
            overlap_group, overlap_len = calc_overlap_slice(current_group, overlap)
            current_group = overlap_group
            current_len = overlap_len

        current_group.append(item)
        current_len += length

    if current_group:
        groups.append(current_group)

    return groups


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip().replace("```json", "```").replace("```JSON", "```")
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


def normalize_key_objects(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def map_s4_for_prompt(group_items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    for item in group_items:
        s4_id = str(item.get("S4_id", "")).strip()
        if not s4_id:
            continue
        from_s3_keywords = item.get("from_S3_keywords", {})
        if not isinstance(from_s3_keywords, dict):
            from_s3_keywords = {}
        implicit_info = from_s3_keywords.get("implicit_info", "")
        key_objects = normalize_key_objects(from_s3_keywords.get("key_objects", []))

        info_dict[s4_id] = {
            "caption": str(item.get("S4_caption", "")),
            # "implicit_info": implicit_info,
            # "key_objects": key_objects,
        }
    return info_dict


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key, please pass --api-key")
    return OpenAI(api_key=api_key, base_url=base_url)


def decorate_relations(parsed_output: Any, group_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        return []

    raw_map: Dict[str, Dict[str, Any]] = {}
    for item in group_items:
        sid = str(item.get("S4_id", "")).strip()
        if sid:
            raw_map[sid] = item

    decorated: List[Dict[str, Any]] = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        raw_ids = item.get("caption_id", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        normalized_ids: List[str] = []
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}

        for rid in raw_ids:
            sid = str(rid).strip()
            if not sid or sid not in raw_map:
                continue
            normalized_ids.append(sid)
            from_caption[sid] = raw_map[sid].get("S4_caption", "")
            from_keywords[sid] = raw_map[sid].get("from_S3_keywords", {})

        normalized_ids = sorted(set(normalized_ids), key=parse_s4_index)
        if not normalized_ids:
            continue

        decorated.append(
            {
                "related_S4_id_list": normalized_ids,
                "len_related_S4_id_list": len(normalized_ids),
                "summary_S5_caption(tmp)": item.get("summary_brief", ""),
                "from_S4_caption": from_caption,
                "from_S4_keywords": from_keywords,
            }
        )
    return decorated


def build_group_output(
    group_index: int,
    group_items: List[Dict[str, Any]],
    args_dict: Dict[str, Any],
) -> Dict[str, Any]:
    prompt_input = map_s4_for_prompt(group_items)
    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(prompt_input)
        try:
            client = init_openai_client(args_dict["api_key"], args_dict["base_url"])
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, group_items)
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    return {
        "related_S4_id_list": parsed_output,
        "S4_relation": relation_output,
        "group_index": group_index,
        "group_size": len(group_items),
        "group_total_caption_len": sum(len(str(x.get("S4_caption", ""))) for x in group_items),
        "S4_id_list": [x.get("S4_id") for x in group_items],
        "S4_info_list": group_items,
        "step7_step1_group_info": {
            "input_path": args_dict["input_path"],
            "chunk_size": args_dict["chunk_size"],
            "overlap": args_dict["overlap"],
        },
        "step7_step1_llm_group_info": {
            "enable_llm_grouping": not args_dict["disable_llm_grouping"],
            "model": args_dict["model"],
            "prompt_input": prompt_input,
            "prompt": prompt,
            "group_index": group_index,
            "batch_S4_ids": [x.get("S4_id") for x in group_items],
            "batch_S4_info": copy.deepcopy(group_items),
        },
        "raw_model_output": raw_output,
        "error": llm_error,
    }


def process_group(task: Tuple[int, List[Dict[str, Any]], Dict[str, Any], str]) -> Tuple[int, str]:
    group_index, group_items, args_dict, out_dir = task
    output = build_group_output(group_index, group_items, args_dict)
    save_path = os.path.join(out_dir, f"group_{group_index}.json")
    dump_json(save_path, output)
    return group_index, save_path


def main() -> None:
    args = parse_args()

    raw_data = load_json(args.input_path)
    items = normalize_s4_items(raw_data)
    if not items:
        raise ValueError("no valid S4 items found in input")

    groups = split_by_caption_length(items, chunk_size=args.chunk_size, overlap=args.overlap)
    if args.batch_limit is not None:
        groups = groups[: args.batch_limit]

    out_dir = os.path.join(
        args.save_dir,
        f"chunk_size_{args.chunk_size}_overlap_{args.overlap}",
        args.model,
    )
    os.makedirs(get_long_path(out_dir), exist_ok=True)

    args_dict = {
        "input_path": args.input_path,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "model": args.model,
        "api_key": args.api_key,
        "base_url": args.base_url,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks = [(idx, group_items, args_dict, out_dir) for idx, group_items in enumerate(groups)]
    max_workers = max(1, min(args.max_workers, len(tasks))) if tasks else 1

    if max_workers == 1:
        for task in tasks:
            group_index, save_path = process_group(task)
            print(f"finished group_{group_index}: {save_path}")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {executor.submit(process_group, task): task[0] for task in tasks}
            for future in as_completed(future_to_index):
                group_index = future_to_index[future]
                save_path = ""
                try:
                    _, save_path = future.result()
                    print(f"finished group_{group_index}: {save_path}")
                except Exception as exc:
                    print(f"failed group_{group_index}: {exc}")
                    raise

    print(f"done. total_S4={len(items)} total_groups={len(groups)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
