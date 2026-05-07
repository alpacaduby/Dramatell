import argparse
import copy
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import call_llm, get_long_path


# PROMPT_TEMPLATE = """
# 你将收到一个字典 `info_dict`，格式为 {S4_id: item_info}。
# 其中每个 item_info 包含：
# - caption: 当前 S4 的文本内容
# - implicit_info: 隐含信息（可为空）
# - key_objects: 关键对象列表（可为空）

# 请在当前 chunk 内，把语义紧密相关、可以合并成更高层事件簇的 S4 分为若干组。

# 要求：
# 1. 只使用输入中的 S4_id，不允许编造新 id。
# 2. 每个 S4_id 只能出现在一个组内，不要重复。
# 3. 同组内部尽量满足人物、事件目标、因果链、时空连续性上的连贯。
# 4. 允许单元素组。
# 5. 返回严格 JSON 数组，不要输出任何额外说明或 markdown。

# 输出格式：
# [
#   {
#     "caption_id": ["group_1", "group_3"],
#     "summary_brief": "一句话概括该组共同事件"
#   }
# ]

# 以下是输入：
# {info_dict}
# """.strip()

PROMPT_TEMPLATE = """
我将为你提供一个描述视频内容的字典 `info_dict`。
# 输入数据格式
- `info_dict` 的格式为 `{{idx: id_info}}`。 
- `idx` 是**片段的唯一字符串标识**，所有片段按时间顺序排列，**idx为字符串类型，绝非数字，禁止转换为数字、禁止缩写、禁止编造**。
- `id_info` 中可能包含如下字段：
  - `caption`: 该片段的直观描述。
  
# 核心任务
你的任务是：
1.  深入分析整个 `info_dict`，理解所有视频片段之间的内在联系。
2.  将所有片段（`idx`）分组成不同的逻辑事件。
3.  准确列出构成每个事件的所有片段标识
4.  为每个事件撰写一个总结 (`summary_brief`),字数大约为'50*该事件的片段数'字。例如，该事件中包含5个片段，则总字数约为200字。总结的重点放在剧情交代上，要体现所有的核心情节，适当包含细节，并且应当包含一些关于隐含信息的描述。总结中最好能体现哪句话由哪段剧情生成（标注ID）。
5.  **尽可能多的列出多样的片段序号集合。任何符合条件的都可以纳入**
6.  每个集合应当**尽量完整**，例如：输入为：{{a0:A心情不好, a1:A在菜市场买菜, a2:A和菜市场摊主吵架, a3:B在公司上班}}，则[a0,a1,a2]应当分为一组，因为a0暗示了A和摊主吵架的间接原因。请仔细分析不同事件的关联，找出完整的逻辑链。
7. 注意，输入`info_dict` 的格式为 `{{idx: id_info}}`。 id_info包含caption和implicit_info。这些文本的句末中可能有数字标识[0,1]，请**务必不要**把这些标识当做分类的参考依据，请**务必不要**把这些标识当做分类的参考依据，只根据idx进行分类，只根据idx进行分类！例如输入为：
info_dict = {{
    17: {{
        "caption": "皇帝胤禛前往景仁宫看望皇后，华妃备膳落空强忍屈辱[0]",
    }},
    26: {{
        "caption": "选秀结束甄嬛与眉庄惜别，皇帝对甄嬛心生兴趣[2]",
    }},
    36: {{
        "caption": "华妃得知甄嬛住处安排，心生不满暗中打压[4]",
    }}
}}
如果你认为17和36有关系，则分组应表示为[17,36]，不可以写成[0,1,4]


# 分组与描述规则
在执行任务时，请严格遵循以下规则：
1.  **识别多维度的事件关联**：为了准确地分组，你必须识别并理解片段之间的多种逻辑关联。一个完整的事件可能是由以下一种或多种关系构成的：
    *   **因果关系 (Cause-and-Effect)**
    *   **目的/任务关系 (Goal-Oriented)**
    *   **时空连续性 (Spatio-temporal Continuity)**
    *   **人物故事线 (Character Arc)**
    *   **物体追踪 (Object-based Coherence)**
    *   **并列/对比关系 (Parallel/Contrast)**
3.  **事件构成的灵活性**：
    *   **一个事件可以由多个序号不连续的片段构成。**
    *   **一个片段也可以被复用于描述多个不同的事件。**
4.  **ID强制校验规则**：
    *   仅使用`info_dict`中**真实存在的字符串idx**，严禁生成任何输入中没有的标识。
    *   禁止将字符串idx转换为数字、简写、替换字符，必须完全原样复制。

# 输出格式要求（`idx`），**必须严格原样使用输入中的字符串idx，不得修改、转数字、简写、新增**。
1.  **唯一输出**：最终的输出必须是一个JSON格式的列表(list)。
2.  **列表元素**：列表中的每个元素都是一个字典(dict)，该字典必须包含以下两个键：
    -   `"caption_id"`: (list of strings) 组成该事件的所有片段的**字符串标识列表**，严格原样使用输入idx。
    -   `"summary_brief"`: (string) 对该事件的简短总结。
3.  **格式示例**：
    -   输入: `{{'test_0': {{'caption': 'A和B在车上'}}, 'test_1': {{'caption': 'A和B开车前往公园'}}}}`
    -   输出: `[{{"caption_id": ["test_0", "test_1"], "summary_brief": "A和B一同乘车，开车前往公园，二人同行的行程连贯展开"}}]`
4.  **严格性**：除了这个JSON格式的列表外，绝对不要输出任何其他解释、说明、介绍或任何无关文字。
5.  **语言**：所有输出内容必须为中文。
6.  **有效性**：请务必确保输出是一个严格有效的JSON格式。确保输出提及的id均在输入的info_dict中，无新增、无修改。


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
    parser = argparse.ArgumentParser(description="step7/step1: group S4 captions by size and regroup in chunk by LLM")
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
    # parser.add_argument("--model", type=str, default="gpt-5.4", help="LLM model name")
    parser.add_argument("--api-key", type=str, default="", help="LLM API key")
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1", help="LLM API base URL")
    parser.add_argument("--disable-llm-grouping", action="store_true", help="skip LLM regrouping inside each chunk")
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
            l = item_len(it)
            if total + l > max_overlap:
                break
            picked.append(it)
            total += l
        picked.reverse()
        return picked, total

    for item in items:
        l = item_len(item)

        if current_group and current_len + l > chunk_size:
            groups.append(current_group)
            overlap_group, overlap_len = calc_overlap_slice(current_group, overlap)
            current_group = overlap_group
            current_len = overlap_len

        current_group.append(item)
        current_len += l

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


def main() -> None:
    args = parse_args()
    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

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

    for idx, group_items in enumerate(groups):
        prompt_input = map_s4_for_prompt(group_items)
        prompt = ""
        raw_output: Optional[str] = None
        parsed_output: Any = []
        relation_output: List[Dict[str, Any]] = []
        llm_error: Optional[str] = None

        if not args.disable_llm_grouping:
            prompt = get_prompt(prompt_input)
            try:
                raw_output = call_llm(client, args.model, prompt)
                parsed_output = parse_llm_output(raw_output)
                relation_output = decorate_relations(parsed_output, group_items)
            except Exception as exc:
                llm_error = str(exc)
                parsed_output = raw_output if raw_output is not None else ""

        out = {
            "related_S4_id_list": parsed_output,
            "S4_relation": relation_output,
            "group_index": idx,
            "group_size": len(group_items),
            "group_total_caption_len": sum(len(str(x.get("S4_caption", ""))) for x in group_items),
            "S4_id_list": [x.get("S4_id") for x in group_items],
            "S4_info_list": group_items,
            "step7_step1_group_info": {
                "input_path": args.input_path,
                "chunk_size": args.chunk_size,
                "overlap": args.overlap,
            },
            "step7_step1_llm_group_info": {
                "enable_llm_grouping": not args.disable_llm_grouping,
                "model": args.model,
                "prompt_input": prompt_input,
                "prompt": prompt,
                "group_index": idx,
                "batch_S4_ids": [x.get("S4_id") for x in group_items],
                "batch_S4_info": copy.deepcopy(group_items),
            },
            "raw_model_output": raw_output,
            "error": llm_error,
        }
        save_path = os.path.join(out_dir, f"group_{idx}.json")
        dump_json(save_path, out)

    print(f"done. total_S4={len(items)} total_groups={len(groups)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
