import argparse
import copy
import json
import os
import re
from collections import defaultdict
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, Iterable, List, Optional, Tuple

from openai import OpenAI

# ====================== 修复1：删除全局变量，彻底解决作用域问题 ======================
# 移除原全局变量 original_l2_id_list，改用参数传递

# ====================== 修复2：替换乱码为标准中文提示词 ======================
from typing import Dict, Any

PROMPT_TEMPLATE = """
我将为你提供一个描述视频内容的字典 `info_dict`。
# 输入数据格式
- `info_dict` 的格式为 `{{idx: id_info}}`。  # 关键修改：单大括号→双大括号
- `idx` 是**片段的唯一字符串标识**，所有片段按时间顺序排列，**idx为字符串类型，绝非数字，禁止转换为数字、禁止缩写、禁止编造**。
- `id_info` 中可能包含如下字段：
  - `caption`: 该片段的直观描述。
  - `implicit_info`: 该片段可能隐含的信息。
  - `key_objects`: 该片段中的关键对象（可能不全）。
  - `event_correlations`: 该视频片段与其他视频片段的**可能**存在的关联（不一定准确）。
# 核心任务
你的任务是：
1.  深入分析整个 `info_dict`，理解所有视频片段之间的内在联系。
2.  将所有片段（`idx`）分组成不同的逻辑事件。
3.  准确列出构成每个事件的所有片段标识（`idx`），**必须严格原样使用输入中的字符串idx，不得修改、转数字、简写、新增**。
4.  为每个事件撰写一个总结 (`summary_brief`),字数不少于80字。总结中要体现所有的核心情节，适当包含细节，并且应当包含一些关于隐含信息的描述。
5.  尽可能多的列出多样的片段序号集合。例如，一个事件idx可以从属于多个集合。
6.  每个集合应当**尽量完整**，例如：输入为：{{a0:A心情不好, a1:A在菜市场买菜, a2:A和菜市场摊主吵架, a3:B在公司上班}}，则[a0,a1,a2]应当分为一组，因为a0暗示了A和摊主吵架的间接原因。请仔细分析不同事件的关联，找出完整的逻辑链。

# 分组与描述规则
在执行任务时，请严格遵循以下规则：
1.  **利用所有结构化信息**：你必须综合利用 `id_info` 字典中的所有信息。`caption` 描述了基本行为，而 `implicit_info`, `key_objects`, `event_correlations` 提供了理解事件深层逻辑的关键线索。例如，`event_correlations` 中提到的因果关系是构建事件链条的核心依据。
2.  **识别多维度的事件关联**：为了准确地分组，你必须识别并理解片段之间的多种逻辑关联。一个完整的事件可能是由以下一种或多种关系构成的：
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

# 输出格式要求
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




def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    """Initialize the OpenAI-compatible client."""
    if not api_key:
        raise ValueError("Missing API key. Provide --api_key or OPENAI_API_KEY.")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    """构建给模型的提示词。"""
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


def extract_json_payload(text: str, prefer_list: bool = True) -> str:
    """
    从模型返回文本中尽量提取 JSON 主体。
    原脚本直接删换行、删引号、按 `[`/`]` 或 `{`/`}` 粗暴截断，
    很容易把正常内容剪坏。这里改成：
    1. 去掉 markdown 代码块包裹；
    2. 优先提取最外层列表；
    3. 失败时再回退提取最外层对象。
    """
    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()

    search_order = [("[", "]"), ("{", "}")]
    if not prefer_list:
        search_order.reverse()

    for left, right in search_order:
        start = cleaned.find(left)
        end = cleaned.rfind(right)
        if start != -1 and end != -1 and end >= start:
            return cleaned[start : end + 1]
    return cleaned


def call_llm(model_name: str, question: str, client: OpenAI) -> str:
    """调用模型并返回经过基础清洗后的文本。"""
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
    return extract_json_payload(str(content), prefer_list=True)


def check_caption_len(save_l2_info_list: Dict[str, Any], key_l2_id_map: Dict[str, str]) -> None:
    """辅助打印每条数据的字符长度。保留原脚本测试能力。"""
    for l2_id, cap in save_l2_info_list.items():
        idx = key_l2_id_map.get(l2_id, l2_id)
        print(f"idx:len(caption)   {l2_id},{idx}:{len(str(cap))}")
    print("len_total:", len(str(save_l2_info_list)))


def get_long_path(path: str) -> str:
    """
    在 Windows 上补长路径前缀，避免深层目录写文件时报错。
    已经带前缀时直接返回，避免重复添加 `\\\\?\\`。
    """
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return f"\\\\?\\{abs_path}"
    return abs_path

def split_dict_v3(
    data: Dict[str, Dict[str, Any]],
    chunk_num: int
) -> List[Dict[str, Dict[str, Any]]]:
    """
    按指定元素个数分割字典。
    
    Args:
        data: 要分割的字典
        chunk_num: 每个块中包含的元素个数
        
    Returns:
        包含分割后字典的列表
        
    Example:
        如果 data={'a': ..., 'b': ..., 'c': ..., 'd': ..., 'e': ...}，chunk_num=2，
        则输出为 [{'a': ..., 'b': ...}, {'c': ..., 'd': ...}, {'e': ...}]
    """
    if chunk_num <= 0:
        raise ValueError("chunk_num must be greater than 0")
    
    items = list(data.items())
    total_items = len(items)
    
    if chunk_num >= total_items:
        # 如果每块的元素数大于等于总元素数，整个字典作为一块返回
        return [dict(items)]
    
    result: List[Dict[str, Dict[str, Any]]] = []
    
    # 按照每块chunk_num个元素进行分割
    for i in range(0, total_items, chunk_num):
        chunk_items = items[i:i + chunk_num]
        chunk_dict = dict(chunk_items)
        result.append(chunk_dict)
    
    return result

def split_dict_v2(
    data: Dict[str, Dict[str, Any]],
    chunk_size: int = 10000,
    overlap: int = 0,
) -> List[Dict[str, Dict[str, Any]]]:
    """
    按字符长度分割字典，并在相邻块之间保留尾部重叠内容。
    这里不再依赖 `key_int_id_value_l2_id_dict`，因为原逻辑用同一个映射做
    `!=` 判断实际上没有任何有效信息，属于冗余条件，容易让人误解。
    """
    result: List[Dict[str, Dict[str, Any]]] = []
    current_chunk: List[Tuple[str, Dict[str, Any]]] = []
    current_length = 0

    def get_overlap_elements(
        chunk: List[Tuple[str, Dict[str, Any]]],
        max_overlap: int,
    ) -> Tuple[List[Tuple[str, Dict[str, Any]]], int]:
        reversed_chunk = list(reversed(chunk))
        total = 0
        overlap_elements: List[Tuple[str, Dict[str, Any]]] = []
        for item in reversed_chunk:
            item_len = len(str(item[1]))
            if total + item_len > max_overlap:
                break
            overlap_elements.append(item)
            total += item_len
        return list(reversed(overlap_elements)), total

    for key, value in data.items():
        item_length = len(str(value))
        if current_chunk and current_length + item_length > chunk_size:
            result.append(dict(current_chunk))
            overlap_elements, overlap_len = get_overlap_elements(current_chunk, overlap)
            current_chunk = overlap_elements
            current_length = overlap_len

        current_chunk.append((key, value))
        current_length += item_length

    if current_chunk:
        result.append(dict(current_chunk))

    return result

# ====================== 核心修改：所有函数增加 original_l2_id_list 参数 ======================
def merge_similar_lists(input_list: List[List[str]], original_l2_id_list: List[str], threshold: float = 0.5) -> List[List[str]]:
    """
    按 Jaccard 相似度合并相近分组。
    原脚本返回结果里还带有 source_dict，但后续完全没用上。
    这里直接返回合并后的 id 列表，减少无效复杂度。
    """
    merged_groups: List[set] = []
    for target_list in input_list:
        target_set = set(target_list)
        if not target_set:
            continue

        merged = False
        for idx, existing in enumerate(merged_groups):
            union = existing | target_set
            if not union:
                continue
            similarity = len(existing & target_set) / len(union)
            if similarity > threshold:
                merged_groups[idx] = union
                merged = True
                break

        if not merged:
            merged_groups.append(set(target_set))

    return [sort_l2_ids_by_original_order(group, original_l2_id_list) for group in merged_groups]


def merge_smaller_group(groups: List[List[str]], original_l2_id_list: List[str]) -> List[List[str]]:
    """移除完全被其他组包含的子集组。"""
    merged_groups: List[List[str]] = []
    group_sets = [set(group) for group in groups]
    for i, current_ids in enumerate(group_sets):
        is_subset = False
        for j, other_ids in enumerate(group_sets):
            if i == j:
                continue
            if current_ids.issubset(other_ids):
                is_subset = True
                break
        if not is_subset:
            merged_groups.append(sort_l2_ids_by_original_order(current_ids, original_l2_id_list))
    return merged_groups


def load_json(path: str) -> Any:
    """统一的 JSON 读取函数。"""
    with open(path, "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    """统一的 JSON 写入函数。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_l2_id(raw_id: str) -> str:
    """兼容输入可能自带 `.json` 扩展名的情况。"""
    return raw_id[:-5] if raw_id.endswith(".json") else raw_id


def build_original_l2_order_map(original_ids: Iterable[str]) -> Dict[str, int]:
    """Build l2_id -> rank map from original_l2_id_list."""
    order_map: Dict[str, int] = {}
    for idx, raw_id in enumerate(original_ids):
        normalized_id = normalize_l2_id(str(raw_id))
        if normalized_id not in order_map:
            order_map[normalized_id] = idx
    return order_map


def l2_order_sort_key(raw_id: str, order_map: Dict[str, int]) -> Tuple[int, int, str]:
    """Sort key: ids in canonical list first, unknown ids later."""
    normalized_id = normalize_l2_id(str(raw_id))
    if normalized_id in order_map:
        return (0, order_map[normalized_id], normalized_id)
    return (1, 0, normalized_id)


def sort_l2_ids_by_original_order(ids: Iterable[str], original_l2_id_list: List[str]) -> List[str]:
    """Sort ids using original_l2_id_list and normalize suffixes."""
    normalized_ids = [normalize_l2_id(str(raw_id)) for raw_id in ids]
    order_map = build_original_l2_order_map(original_l2_id_list)
    return sorted(normalized_ids, key=lambda raw_id: l2_order_sort_key(raw_id, order_map))


def build_l3_to_l2_mapping(l2_idx_list: Iterable[str]) -> Dict[str, List[str]]:
    """
    将 L3 id 映射到属于它的 L2 id 列表。
    原脚本通过 `__` 分割推导父级 id，这里保留该约定。
    """
    result: Dict[str, List[str]] = defaultdict(list)
    for l2_id in l2_idx_list:
        normalized = normalize_l2_id(l2_id)
        l3_id = "_".join(normalized.split("__")[:-1])
        result[l3_id].append(normalized)
    return result


def build_background_info(input_info: Dict[str, Any]) -> Dict[str, Any]:
    """从原始输入里提取需要保留的背景字段。缺字段时给出安全默认值。"""
    return {
        "related_background_id_list": input_info.get("related_background_id_list", []),
        "related_background_reason": input_info.get("related_background_reason", []),
        "background_caption": input_info.get("background_caption", []),
        "background_id_list": input_info.get("background_id_list", []),
        "background_tag": input_info.get("background_tag", []),
        "illustration": input_info.get("illustration", ""),
    }


def load_l2_brief_info(
    input_dir: str,
    l2_idx_list: List[str],
    key_l3_id_value_l2_id_list: Dict[str, List[str]],
    original_l2_id_list: List[str]
) -> Tuple[
    Dict[str, Dict[str, Any]],
    Dict[str, Dict[str, Any]],
    Dict[str, str],
]:
    """
    读取 L2 数据，构建后续处理所需的几套映射。
    返回值：
    - save_l2_info_list: 保存用的完整信息
    - process_l2_info_list: 传给模型的精简信息
    - key_l2_id_map: l2_id -> l2_id（保留映射字段以兼容输出结果）
    """
    save_l2_info_list: Dict[str, Dict[str, Any]] = {}
    process_l2_info_list: Dict[str, Dict[str, Any]] = {}
    key_l2_id_map: Dict[str, str] = {}
    for raw_l2_id in l2_idx_list:
        l2_id = normalize_l2_id(raw_l2_id)
        file_path = get_long_path(os.path.join(input_dir, f"{l2_id}.json"))
        if not os.path.exists(file_path):
            print(f"Skip missing file: {file_path}")
            continue

        data = load_json(file_path)
        implicit_info = data.get("l2_brief_implicit_info", {})
        related_background_info = data.get("l2_brief_related_background_info", [])
        input_info = data.get("l2_brief_implicit_info_input_info", {})

        l2_brief_info = {
            "l2_id": l2_id,
            "caption": data.get("l2_brief_caption", ""),
            "implicit_info": implicit_info.get("implicit_info", ""),
            "key_objects": implicit_info.get("key_objects", []),
            "event_correlations": implicit_info.get("event_correlations", ""),
            "possible_related_l2_id": [],
        }

        for idx, item in enumerate(related_background_info):
            background_id = item.get("background_id")
            possible_related_l2_id = key_l3_id_value_l2_id_list.get(background_id, [])
            l2_brief_info["possible_related_l2_id"].extend(possible_related_l2_id)
            if isinstance(item, dict):
                related_background_info[idx]["possible_related_l2_id"] = possible_related_l2_id

        normalized_possible_related_ids = {
            normalize_l2_id(str(raw_related_id))
            for raw_related_id in l2_brief_info["possible_related_l2_id"]
            if normalize_l2_id(str(raw_related_id))
        }
        l2_brief_info["possible_related_l2_id"] = sort_l2_ids_by_original_order(
            normalized_possible_related_ids, original_l2_id_list
        )

        new_data = copy.deepcopy(data)
        new_data.pop("l2_brief_implicit_info_input_info", None)
        new_data["background_info"] = build_background_info(input_info)

        save_l2_info_list[l2_id] = new_data
        process_l2_info_list[l2_id] = l2_brief_info
        key_l2_id_map[l2_id] = l2_id

    return (
        save_l2_info_list,
        process_l2_info_list,
        key_l2_id_map,
    )


# def expand_batch_with_related_ids(
#     batch: Dict[str, Dict[str, Any]],
#     all_items: Dict[str, Dict[str, Any]],
#     max_total_chars: int,
#     original_l2_id_list: List[str]
# ) -> Dict[str, Dict[str, Any]]:
#     """
#     将当前 batch 中的 `possible_related_l2_id` 展开为实际条目。
#     这里显式做深拷贝，避免原脚本在处理共享字典引用后被隐性污染。
#     """
#     expanded_batch = copy.deepcopy(batch)
#     has_new_entries = True

#     while has_new_entries and len(str(expanded_batch)) < max_total_chars:
#         has_new_entries = False
#         current_items = list(expanded_batch.items())
#         for _, item in current_items:
#             possible_related_ids = item.get("possible_related_l2_id", [])
#             possible_related_ids_resolved: List[str] = []
#             for related_l2_id in possible_related_ids:
#                 normalized_related_l2_id = normalize_l2_id(str(related_l2_id))
#                 if not normalized_related_l2_id:
#                     continue
#                 possible_related_ids_resolved.append(normalized_related_l2_id)
#                 if normalized_related_l2_id not in expanded_batch and normalized_related_l2_id in all_items:
#                     expanded_batch[normalized_related_l2_id] = copy.deepcopy(all_items[normalized_related_l2_id])
#                     has_new_entries = True
#                     if len(str(expanded_batch)) > max_total_chars: 
#                         break

#             item["possible_related_l2_id_resolved"] = sort_l2_ids_by_original_order(
#                 set(possible_related_ids_resolved), original_l2_id_list
#             )

#     sorted_expanded_keys = sort_l2_ids_by_original_order(expanded_batch.keys(), original_l2_id_list)
#     return {k: expanded_batch[k] for k in sorted_expanded_keys}


def expand_batch_with_related_ids(
    batch: Dict[str, Dict[str, Any]],
    all_items: Dict[str, Dict[str, Any]],
    max_total_chars: int,
    original_l2_id_list: List[str],
    times=2
) -> Dict[str, Dict[str, Any]]:
    """
    将当前 batch 中的 `possible_related_l2_id` 展开为实际条目。
    这里显式做深拷贝，避免原脚本在处理共享字典引用后被隐性污染。
    """
    expanded_batch = copy.deepcopy(batch)
    has_new_entries = True
    cur_t=0
    
    # current_items = list(expanded_batch.items())
    # for _, item in current_items:
    #     item['init_circle']=0

    # while cur_t<times and has_new_entries:
    #     has_new_entries = False
    #     current_items = list(expanded_batch.items())
    #     for _, item in current_items:
    #         if item['init_circle']>=times-1: 
    #             continue
    #         possible_related_ids = item.get("possible_related_l2_id", [])
    #         possible_related_ids_resolved: List[str] = []
    #         for related_l2_id in possible_related_ids:
    #             normalized_related_l2_id = normalize_l2_id(str(related_l2_id))
    #             if not normalized_related_l2_id:
    #                 continue
    #             possible_related_ids_resolved.append(normalized_related_l2_id)
    #             if normalized_related_l2_id not in expanded_batch and normalized_related_l2_id in all_items:
    #                 if cur_t+1>=times: 
    #                     continue
    #                 expanded_batch[normalized_related_l2_id] = copy.deepcopy(all_items[normalized_related_l2_id])
    #                 expanded_batch[normalized_related_l2_id]['init_circle']=cur_t+1
    #                 has_new_entries = True
    #                 # if len(str(expanded_batch)) > max_total_chars: 
    #                 #     break

    #         item["possible_related_l2_id_resolved"] = sort_l2_ids_by_original_order(
    #             set(possible_related_ids_resolved), original_l2_id_list
    #         )
    #     cur_t+=1
    
    current_items = list(expanded_batch.items())
    for _, item in current_items:
        possible_related_ids = item.get("possible_related_l2_id", [])
        possible_related_ids_resolved: List[str] = []
        for related_l2_id in possible_related_ids:
            normalized_related_l2_id = normalize_l2_id(str(related_l2_id))
            if not normalized_related_l2_id:
                continue
            possible_related_ids_resolved.append(normalized_related_l2_id)
            if normalized_related_l2_id not in expanded_batch and normalized_related_l2_id in all_items:
                expanded_batch[normalized_related_l2_id] = copy.deepcopy(all_items[normalized_related_l2_id])
                

        item["possible_related_l2_id_resolved"] = sort_l2_ids_by_original_order(
            set(possible_related_ids_resolved), original_l2_id_list
        )

    sorted_expanded_keys = sort_l2_ids_by_original_order(expanded_batch.keys(), original_l2_id_list)
    expanded_batch = {k: expanded_batch[k] for k in sorted_expanded_keys}
    
    return expanded_batch


def expand_batch_with_related_ids_len_restrict(
    batch: Dict[str, Dict[str, Any]],
    all_items: Dict[str, Dict[str, Any]],
    max_total_chars: int,
    original_l2_id_list: List[str],
    times=2
) -> Dict[str, Dict[str, Any]]:
    """
    展开batch的关联ID，并按规则限制输出长度：
    1. 初始Item强制保留，不可剔除
    2. 新增Item按距离初始集合首尾的最小距离排序
    3. 超出长度时，剔除距离最远的新增Item
    4. 距离 = Item在original_l2_id_list中第一次出现的索引差
    """
    # ===================== 1. 原有逻辑：展开关联ID，生成完整expanded_batch =====================
    expanded_batch = copy.deepcopy(batch)
    current_items = list(expanded_batch.items())
    
    # 展开所有关联ID
    for _, item in current_items:
        possible_related_ids = item.get("possible_related_l2_id", [])
        possible_related_ids_resolved: List[str] = []
        
        for related_l2_id in possible_related_ids:
            normalized_related_l2_id = normalize_l2_id(str(related_l2_id))
            if not normalized_related_l2_id:
                continue
            possible_related_ids_resolved.append(normalized_related_l2_id)
            
            # 新增未存在的有效Item
            if normalized_related_l2_id not in expanded_batch and normalized_related_l2_id in all_items:
                expanded_batch[normalized_related_l2_id] = copy.deepcopy(all_items[normalized_related_l2_id])
        
        # 解析并排序关联ID
        item["possible_related_l2_id_resolved"] = sort_l2_ids_by_original_order(
            set(possible_related_ids_resolved), original_l2_id_list
        )

    # 按原始列表排序最终Key（原有逻辑保留）
    sorted_expanded_keys = sort_l2_ids_by_original_order(expanded_batch.keys(), original_l2_id_list)
    expanded_batch = {k: expanded_batch[k] for k in sorted_expanded_keys}

    # ===================== 2. 核心逻辑：按规则裁剪长度 =====================
    # 辅助函数：获取ID在原始列表中【第一次出现】的索引（匹配你的距离定义）
    def get_first_index(id_list: List[str], target_id: str) -> int:
        try:
            return id_list.index(target_id)
        except ValueError:
            # 不存在则返回极大值，优先剔除
            return float('inf')

    # Step1：定义【初始Item集合】（原始batch的key，强制保留，不可剔除）
    init_item_keys = list(batch.keys())
    # 函数内对初始key排序 → 取最早k0、最后k1
    sorted_init_keys = sort_l2_ids_by_original_order(init_item_keys, original_l2_id_list)
    k0 = sorted_init_keys[0]  # 初始集合最早key
    k1 = sorted_init_keys[-1]  # 初始集合最后key

    # Step2：计算初始首尾的索引
    k0_idx = get_first_index(original_l2_id_list, k0)
    k1_idx = get_first_index(original_l2_id_list, k1)

    # Step3：分离【新增Item】（可剔除的对象）
    new_item_keys = [k for k in expanded_batch if k not in init_item_keys]

    # Step4：计算每个新增Item的距离 → min(到k0, 到k1)
    new_item_with_distance = []
    for key in new_item_keys:
        idx = get_first_index(original_l2_id_list, key)
        # 距离计算：索引差的绝对值
        dist_k0 = abs(idx - k0_idx)
        dist_k1 = abs(idx - k1_idx)
        min_dist = min(dist_k0, dist_k1)
        new_item_with_distance.append((min_dist, key))

    # Step5：按【距离升序】排序（距离近的优先保留，远的最后剔除）
    new_item_with_distance.sort(key=lambda x: x[0])
    sorted_new_keys = [item[1] for item in new_item_with_distance]

    # Step6：构建最终结果（先放初始Item，再依次加新增Item，直到长度达标）
    final_batch = {}
    # 1. 先加入所有【初始Item】（强制保留，无论长度）
    for key in sorted_init_keys:
        if key in expanded_batch:
            final_batch[key] = expanded_batch[key]

    # 2. 依次加入【近的新增Item】，检查长度限制
    for key in sorted_new_keys:
        # 临时加入，检查长度
        temp_batch = copy.deepcopy(final_batch)
        temp_batch[key] = expanded_batch[key]
        
        # 符合长度则保留，否则跳过（剔除）
        if len(str(temp_batch)) <= max_total_chars:
            final_batch[key] = expanded_batch[key]
        else:
            continue

    # 最终按原始顺序排序（保证输出顺序一致）
    final_sorted_keys = sort_l2_ids_by_original_order(final_batch.keys(), original_l2_id_list)
    final_result = {k: final_batch[k] for k in final_sorted_keys}

    return final_result

def prepare_prompt_input(cur_l2_brief_info: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    从特征信息中裁剪出真正给模型的字段。
    原脚本直接 `del` 三个字段，若字段缺失会抛异常。
    这里改成安全删除。
    """
    prompt_input = copy.deepcopy(cur_l2_brief_info)
    for value in prompt_input.values():
        value.pop("l2_id", None)
        value.pop("possible_related_l2_id", None)
        value.pop("possible_related_l2_id_resolved", None)
    return prompt_input


def parse_summary_items(output: str) -> Any:
    """
    尝试把模型输出解析成 Python 对象。
  失败时保留原始文本，方便排查。
    """
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        extracted = extract_json_payload(output, prefer_list=True)
        return json.loads(extracted)


def decorate_summary_result(
    summary_items: Any,
    cur_l2_brief_info: Dict[str, Dict[str, Any]],
    cur_key_l2_id_map: Dict[str, str],
) -> Any:
    """
    给模型返回结果补充来源信息，方便后续人工核查。
    如果返回值不是预期的列表结果，则直接原样返回。
    """
    if not isinstance(summary_items, list):
        return summary_items

    decorated_items: List[Dict[str, Any]] = []
    for item in summary_items:
        if not isinstance(item, dict):
            decorated_items.append({"raw_item": item})
            continue

        caption_ids_raw = item.get("caption_id", [])
        if not isinstance(caption_ids_raw, list):
            caption_ids_raw = [caption_ids_raw]

        related_caption_list: Dict[str, Any] = {}
        related_info_list: Dict[str, Any] = {}
        related_caption_id_map: Dict[str, str] = {}
        related_keyword_list: Dict[str, List[Any]] = defaultdict(list)
        normalized_caption_ids: List[str] = []

        for raw_caption_id in caption_ids_raw:
            caption_id = normalize_l2_id(str(raw_caption_id))

            if caption_id not in cur_l2_brief_info:
                continue

            normalized_caption_ids.append(caption_id)
            info = cur_l2_brief_info[caption_id]
            related_info_list[caption_id] = info
            related_caption_list[caption_id] = info.get("caption", "")
            related_caption_id_map[caption_id] = cur_key_l2_id_map.get(caption_id, caption_id)

            for key in ["implicit_info", "event_correlations"]:
                value = info.get(key)
                if value:
                    related_keyword_list[key].append(value)

            for key in ["key_objects", "possible_related_l2_id"]:
                value = info.get(key, [])
                if isinstance(value, list):
                    related_keyword_list[key].extend(value)

        decorated_items.append(
            {
                "from_l2_brief_caption": related_caption_list,
                "from_l2_brief_key_info": dict(related_keyword_list),
                "from_l2_brief_caption_id_map": related_caption_id_map,
                "from_l2_brief_all_info": related_info_list,
                "from_l2_brief_caption_id": normalized_caption_ids,
                "summary_S1_caption_brief(tmp)": item.get("summary_brief", ""),
            }
        )

    return decorated_items


def summary_S1(task: Tuple[Any, ...], client: OpenAI) -> None:
    """
    单个 batch 的执行函数。
    保留线程池处理方式，但把输入、输出和异常都整理清晰。
    """
    (
        batch_index,
        cur_l2_brief_info,
        cur_key_l2_id_map,
        model,
        save_path,
    ) = task

    cur_l2_brief_info_input={}
    cur_l2_brief_info_copy=copy.deepcopy(cur_l2_brief_info)
    for k,v in cur_l2_brief_info_copy.items(): 
        del v['possible_related_l2_id']
        del v['l2_id']
        cur_l2_brief_info_input[k]=v
    prompt_input = prepare_prompt_input(cur_l2_brief_info_input)
    prompt = get_prompt(prompt_input)
    print(f"Processing batch {batch_index}, prompt length: {len(prompt)}")

    raw_output: Optional[str] = None
    parsed_output: Any = None
    summary_S1_output: Any = None
    error_message: Optional[str] = None

    try:
        raw_output = call_llm(model, prompt, client=client)
        parsed_output = parse_summary_items(raw_output)
        summary_S1_output = decorate_summary_result(
            parsed_output,
            cur_l2_brief_info=cur_l2_brief_info,
            cur_key_l2_id_map=cur_key_l2_id_map,
        )
    except Exception as exc:
        error_message = str(exc)
        print(f"Error processing batch {batch_index}: {error_message}")
        if raw_output is None:
            raw_output = ""
        parsed_output = raw_output
        summary_S1_output = raw_output

    out = {
        "related_l2_id_list": parsed_output,
        "summary_S1": summary_S1_output,
        "input_info_summary_S1": {
            "prompt": prompt,
            "l2_brief_info_part": cur_l2_brief_info,
            "l2_brief_info_part_info": prompt_input,
            "key_l2_id_map_part": cur_key_l2_id_map,
            "illustration": (
                "l2_brief_info_part is the full batch input; "
                "l2_brief_info_part_info is the prompt-pruned input; "
                "key_l2_id_map_part is the per-batch l2_id mapping."
            ),
        },
        "raw_model_output": raw_output,
        "error": error_message,
    }
    dump_json(save_path, out)


def parse_args() -> argparse.Namespace:
    """Define CLI arguments."""
    parser = argparse.ArgumentParser(
        description="L2 event grouping and S1 summary generation tool"
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine\l3\gpt-5.3-chat-latest",
        help="Step2 output directory",
    )
    parser.add_argument(
        "--save_l2_brief_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\l2_brief",
        help="Directory to save intermediate L2 brief info",
    )
    parser.add_argument(
        "--l2_idx_list_path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_detail_idxlist.json",
        help="Path to L2 index list JSON",
    )
    parser.add_argument(
        "--l3_idx_list_path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l3_detail_idxlist.json",
        help="Path to L3 index list JSON (kept for compatibility)",
    )
    parser.add_argument(
        "--overlap_size",
        type=int,
        default=500,
        help="Character overlap between adjacent chunks",
    )
    parser.add_argument(
        "--chunk_num",
        type=int,
        default=2,
        help="Character overlap between adjacent chunks",
    )
    parser.add_argument(
        "--save_level1_dir_base",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_nonum_gptog",
        help="Base output directory for grouped results",
    )
    parser.add_argument(
        "--similar_threshold",
        type=float,
        default=0.7,
        help="Jaccard threshold used to merge similar groups",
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
        "--model_list",
        nargs="+",
        default=[ "gpt-5.3-chat-latest","claude-sonnet-4-5-20250929-thinking"],
        help="Model list to run",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=3000,
        help="Target character length for each chunk",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=10,
        help="Number of worker threads",
    )
    return parser.parse_args()


def main() -> None:
    """主流程入口。"""
    args = parse_args()

    save_level1_dir_base = get_long_path(args.save_level1_dir_base)
    save_l2_brief_dir = get_long_path(args.save_l2_brief_dir)
    client = init_openai_client(args.api_key, args.base_url)

    # ====================== 核心：加载 original_l2_id_list 并全局传递 ======================
    l2_idx_list = load_json(args.l2_idx_list_path)
    original_l2_id_list = l2_idx_list  # 你的赋值逻辑，完全保留

    _ = load_json(args.l3_idx_list_path)
    key_l3_id_value_l2_id_list = build_l3_to_l2_mapping(l2_idx_list)
    
    # 传递 original_l2_id_list 给加载函数
    (
        save_l2_info_list,
        process_l2_info_list,
        key_l2_id_map,
    ) = load_l2_brief_info(
        input_dir=args.input_dir,
        l2_idx_list=l2_idx_list,
        key_l3_id_value_l2_id_list=key_l3_id_value_l2_id_list,
        original_l2_id_list=original_l2_id_list
    )

    l2_out = {
        "l2_brief_info": save_l2_info_list,
        "l2_brief_info_for_prompt": process_l2_info_list,
        "l2_brief_mapping": key_l2_id_map,
        "from_l2_brief_path": args.input_dir,
    }
    dump_json(os.path.join(save_l2_brief_dir, "l2_brief_info.json"), l2_out)

    # initial_batches = split_dict_v2(
    #     process_l2_info_list,
    #     chunk_size=args.chunk_size,
    #     overlap=args.overlap_size,
    # )
    
    initial_batches = split_dict_v3(
        process_l2_info_list,
        chunk_num=args.chunk_num,
    )

    # 传递列表给批次扩展函数
    expanded_batches: List[Dict[str, Dict[str, Any]]] = []
    for batch in initial_batches:
        expanded_batches.append(
            expand_batch_with_related_ids(
                batch=batch,
                all_items=process_l2_info_list,
                max_total_chars=args.chunk_size * 3,
                original_l2_id_list=original_l2_id_list
            )
        )

    # 传递列表给合并函数
    batch_id_groups = [list(batch.keys()) for batch in expanded_batches]
    merged_id_groups = merge_similar_lists(batch_id_groups, original_l2_id_list, threshold=args.similar_threshold)
    merged_id_groups = merge_smaller_group(merged_id_groups, original_l2_id_list)

    final_batches: List[Dict[str, Dict[str, Any]]] = []
    final_batch_mappings: List[Dict[str, str]] = []
    for id_group in merged_id_groups:
        id_group=list(set(id_group))
        id_group=sort_l2_ids_by_original_order(id_group,original_l2_id_list)
        current_batch = {idx: copy.deepcopy(process_l2_info_list[idx]) for idx in id_group}
        print(f'batch len: {len(str(current_batch))}')
        final_batches.append(current_batch)
        final_batch_mappings.append({idx: key_l2_id_map[idx] for idx in id_group})

    for model in args.model_list:
        save_qa_dir = os.path.join(
            save_level1_dir_base,
            # f"chunk_size_{args.chunk_size}",
            # f"overlap_size_{args.overlap_size}",
            f"chunk_num_{args.chunk_num}",
            f"merge_similar_thresh_{args.similar_threshold}",
            model,
        )
        os.makedirs(save_qa_dir, exist_ok=True)

        tasks: List[Tuple[Any, ...]] = []
        for batch_index, (cur_batch, cur_mapping) in enumerate(zip(final_batches, final_batch_mappings)):
            save_path = os.path.join(save_qa_dir, f"batch_{batch_index}.json")
            if os.path.exists(save_path):
                print(f"Skip existing file: {save_path}")
                continue
            tasks.append((batch_index, cur_batch, cur_mapping, model, save_path))

        if not tasks:
            print(f"No batches to process for model {model}")
            continue

        print(f"Processing model {model} with {len(tasks)} batches, {args.processes} processes")
        partial_summary = partial(summary_S1, client=client)
        tasks = tasks[:20]
        with Pool(args.processes) as pool:
            pool.map(partial_summary, tasks)
        # for task in tasks:
        #     summary_S1(task,client=client)


if __name__ == "__main__":
    main()