import argparse
import ast
import copy
import json
import os
import re
from collections import defaultdict
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    """
    初始化 OpenAI 兼容客户端。
    目的：后续所有"判断可解析/格式修正/重跑"都复用同一个客户端实例。
    """
    if not api_key:
        raise ValueError("缺少 API Key，请通过 --api_key 传入。")
    return OpenAI(api_key=api_key, base_url=base_url)


def load_json(path: str) -> Any:
    """读取 JSON 文件。"""
    with open(path, "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    """写入 JSON 文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def chat_gpt_gemini(client: OpenAI, model_name: str, question: str) -> str:
    """
    调用模型并做最基础清洗（去 markdown code fence）。
    目的：后续 JSON 提取更稳定。
    """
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
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_fragment(text: str) -> str:
    """
    从文本中截取最可能的 JSON 主体（优先 list，再 object）。
    目的：兼容模型输出前后带解释文字的情况。
    """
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
    """
    尝试把文本解析为 Python 对象。
    目的：先 json.loads，失败再 literal_eval，提高脏数据容错。
    """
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
    """
    判断输入文本是否可解析为目标格式。
    目标格式：[{ "title": "...", "caption_id": [...], "summary_brief": "..." }]
    """
    return f"""
判断下面文本中的一部分是否已经能解析为以下 JSON List 格式：
[
  {{
    "title": "...",
    "caption_id": [...],
    "summary_brief": "..."
  }}
]

如果可以，输出：{{"can_parse": true}}
如果不可以，输出：{{"can_parse": false}}
不要输出任何其他内容。

待判断文本：
{raw_text}
""".strip()


def get_prompt_fix_format(raw_text: str) -> str:
    return f"""
请将输入内容修正为一个严格有效 JSON 对象，仅保留以下结构（不要添加任何解释）：
[
  {{
    "title": "...",
    "caption_id": [...],
    "summary_brief": "..."
  }}
]

输入内容：
{raw_text}
""".strip()


def can_parse_related_list(client: OpenAI, model: str, raw_text: str) -> bool:
    """
    用模型判定当前文本是否"可解析为目标格式"。
    目的：复制 step2 refine 的分流策略（可修/重跑）。
    """
    output = call_llm(client, model, get_prompt_judge_parseable(raw_text))
    parsed = safe_load_json_like(output)
    return isinstance(parsed, dict) and bool(parsed.get("can_parse", False))


def normalize_caption_id_list(raw_caption_id: Any, valid_int_ids: set, valid_l2_to_int: Dict[str, int]) -> List[int]:
    """
    统一 caption_id 到 int 列表。
    处理规则：
    1) 已是合法 int：保留
    2) 数字字符串：转 int 后校验
    3) 若是 L2 字符串（如 L4-0__L3-1__L2-2）：通过映射转 int
    """
    if isinstance(raw_caption_id, list):
        values = raw_caption_id
    elif raw_caption_id in (None, ""):
        values = []
    else:
        values = [raw_caption_id]

    normalized: List[int] = []
    for value in values:
        # 分支1：已经是 int
        if isinstance(value, int):
            if value in valid_int_ids:
                normalized.append(value)
            continue

        # 分支2：尝试把字符串数字转 int
        value_str = str(value).strip()
        if value_str.isdigit():
            value_int = int(value_str)
            if value_int in valid_int_ids:
                normalized.append(value_int)
            continue

        # 分支3：按 L2 id 映射回 int id
        if value_str in valid_l2_to_int:
            normalized.append(valid_l2_to_int[value_str])
            continue

    # 去重并排序，保证稳定输出
    return sorted(set(normalized))


def normalize_related_items(
    parsed_obj: Any,
    valid_int_ids: set,
    valid_l2_to_int: Dict[str, int],
) -> Optional[List[Dict[str, Any]]]:
    """
    把任意解析对象标准化为目标结构 list[dict]。
    目标结构只保留三个字段：title / caption_id / summary_brief。
    """
    if not isinstance(parsed_obj, list):
        return None

    normalized_items: List[Dict[str, Any]] = []
    for item in parsed_obj:
        if not isinstance(item, dict):
            continue
        normalized_caption_ids = normalize_caption_id_list(
            raw_caption_id=item.get("caption_id", []),
            valid_int_ids=valid_int_ids,
            valid_l2_to_int=valid_l2_to_int,
        )
        title = item.get("title", "")
        if title is None:
            title = ""
        summary_brief = item.get("summary_brief", "")
        if summary_brief is None:
            summary_brief = ""
        normalized_items.append(
            {
                "title": str(title),
                "caption_id": normalized_caption_ids,
                "summary_brief": str(summary_brief),
            }
        )
    return normalized_items


def standardize_l2_brief_info_part(raw_part: Any) -> Dict[int, Dict[str, Any]]:
    """
    统一 input_info_summary_S1.l2_brief_info_part 的 key 为 int。
    目的：JSON 落盘后 key 可能变成字符串，后续需要 int 进行索引。
    """
    result: Dict[int, Dict[str, Any]] = {}
    if not isinstance(raw_part, dict):
        return result
    for k, v in raw_part.items():
        try:
            key_int = int(k)
        except Exception:
            continue
        if isinstance(v, dict):
            result[key_int] = v
    return result


def standardize_int_to_l2_map(raw_map: Any) -> Dict[int, str]:
    """
    统一 key_int_id_value_l2_id_dict_part 的 key 为 int，value 为 str。
    目的：支持 caption_id <-> l2_id 互转。
    """
    result: Dict[int, str] = {}
    if not isinstance(raw_map, dict):
        return result
    for k, v in raw_map.items():
        try:
            key_int = int(k)
        except Exception:
            continue
        result[key_int] = str(v)
    return result


def decorate_summary_result(
    normalized_related_list: List[Dict[str, Any]],
    cur_l2_brief_info: Dict[int, Dict[str, Any]],
    key_int_to_l2: Dict[int, str],
) -> List[Dict[str, Any]]:
    """
    复建 summary_S1 字段，保持与原生成脚本的结构一致。
    目的：修正 related_l2_id_list 后，summary_S1 也要同步一致。
    """
    decorated_items: List[Dict[str, Any]] = []
    for item in normalized_related_list:
        caption_ids = item.get("caption_id", [])
        if not isinstance(caption_ids, list):
            caption_ids = []

        related_caption_list: Dict[int, Any] = {}
        related_info_list: Dict[int, Any] = {}
        related_caption_id_map: Dict[int, str] = {}
        related_keyword_list: Dict[str, List[Any]] = defaultdict(list)
        normalized_caption_ids: List[int] = []

        for cid in caption_ids:
            try:
                cid_int = int(cid)
            except Exception:
                continue
            if cid_int not in cur_l2_brief_info:
                continue

            info = cur_l2_brief_info[cid_int]
            normalized_caption_ids.append(cid_int)
            related_info_list[cid_int] = info
            related_caption_list[cid_int] = info.get("caption", "")
            related_caption_id_map[cid_int] = key_int_to_l2.get(cid_int, "")

            # 把隐式信息和关联信息汇总，便于后续人工检查。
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
                "title(tmp)": item.get("title", ""),
                "from_l2_brief_key_info": dict(related_keyword_list),
                "from_l2_brief_caption_id_map": related_caption_id_map,
                "from_l2_brief_all_info": related_info_list,
                "from_l2_brief_caption_id": normalized_caption_ids,
                "summary_S1_caption_brief(tmp)": item.get("summary_brief", ""),
            }
        )

    return decorated_items


def continue_process(save_path: str) -> bool:
    """
    判断目标文件是否已是"修正后可用状态"。
    规则：存在 refine_info.success == True 则跳过。
    """
    if not os.path.exists(save_path):
        return False
    try:
        data = load_json(save_path)
        info = data.get("step3_summary_l2brief_to_S1_step1_group_output_refine_info", {})
        return bool(info.get("success", False))
    except Exception:
        return False


def process_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """
    单文件修正核心流程。
    流程与 step2 refine 对齐：
    1) 判断可解析性
    2) 可解析 -> 格式修正
    3) 不可解析 -> 用原 prompt 重跑
    4) 标准化并重建 summary_S1
    """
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

    # 读取源数据；如果目标已存在且要求覆盖，可以基于目标继续修正（保留已有字段）。
    if overwrite and os.path.exists(dst_path):
        data = load_json(dst_path)
    else:
        data = load_json(src_path)

    input_info = data.get("input_info_summary_S1", {})
    cur_l2_brief_info = standardize_l2_brief_info_part(input_info.get("l2_brief_info_part", {}))
    key_int_to_l2 = standardize_int_to_l2_map(input_info.get("key_int_id_value_l2_id_dict_part", {}))
    # 反向映射：用于把 L2 字符串 id 映射回 int id。
    key_l2_to_int = {v: k for k, v in key_int_to_l2.items()}
    valid_int_ids = set(cur_l2_brief_info.keys())

    related_raw = data.get("related_l2_id_list", "")
    method = "unknown"
    normalized_related: Optional[List[Dict[str, Any]]] = None

    # 先尝试直接解析已有对象（可能已是 list，也可能是 string）。
    parsed_direct = related_raw if isinstance(related_raw, list) else safe_load_json_like(str(related_raw))
    normalized_related = normalize_related_items(parsed_direct, valid_int_ids, key_l2_to_int)
    if normalized_related is not None:
        method = "direct_or_loose_parse"
    else:
        raw_text = str(related_raw)
        if len(raw_text) > 10 and can_parse_related_list(client, judge_model, raw_text):
            # 分支A：可解析，做低成本"格式修正"。
            fixed_text = call_llm(client, fix_model, get_prompt_fix_format(raw_text))
            parsed_fixed = safe_load_json_like(fixed_text)
            normalized_related = normalize_related_items(parsed_fixed, valid_int_ids, key_l2_to_int)
            method = "format_fix"
        else:
            # 分支B：不可解析，重跑原 prompt（更稳但成本更高）。
            prompt = str(input_info.get("prompt", "")).strip()
            if prompt:
                rerun_text = call_llm(client, rerun_model, prompt)
                parsed_rerun = safe_load_json_like(rerun_text)
                normalized_related = normalize_related_items(parsed_rerun, valid_int_ids, key_l2_to_int)
                method = "rerun_prompt"
            else:
                method = "failed_no_prompt"

    success = normalized_related is not None
    if success:
        # 关键修正1：related_l2_id_list 统一成可解析、可复用的标准 list 结构。
        data["related_l2_id_list"] = normalized_related
        # 关键修正2：summary_S1 与 related_l2_id_list 对齐重建，避免字段间不一致。
        data["summary_S1"] = decorate_summary_result(
            normalized_related_list=normalized_related,
            cur_l2_brief_info=cur_l2_brief_info,
            key_int_to_l2=key_int_to_l2,
        )

    # 保留修正审计信息，方便后续排查。
    data["step3_summary_l2brief_to_S1_step1_group_output_refine_info"] = {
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
    """
    递归收集 batch_*.json。
    目的：兼容当前输出目录中按 chunk/model 分层的结构。
    """
    files: List[str] = []
    for root, _, names in os.walk(input_dir):
        for name in names:
            path1 = os.path.join(root, name)
            save = not selected_models
            for s in selected_models:
                if s in path1:
                    save = True
            if name.startswith("batch_") and name.endswith(".json") and save:
                files.append(path1)
    return sorted(files)


def parse_args() -> argparse.Namespace:
    """命令行参数定义。"""
    parser = argparse.ArgumentParser(description="Refine outputs of complete_gptog3 script.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7",
        help="待修正输出目录（step1_group 当前产物根目录）。",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7",
        help="修正后的输出目录（保留原目录层级）。",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="LLM API Key。",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API Base URL。",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1-mini",
        help="用于判断可解析性的模型。",
    )
    parser.add_argument(
        "--fix_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="用于格式修正的模型（可解析分支）。",
    )
    parser.add_argument(
        "--rerun_model",
        type=str,
        default="gpt-5.3-chat-latest",
        help="用于重跑原 prompt 的模型（不可解析分支）。",
    )
    parser.add_argument(
        "--selected_models",
        type=str,
        nargs="+",
        default=["claude-sonnet-4-6","gemini-3.1-pro-preview","gpt-5.3-chat-latest"],
        help="进行后续步骤的模型。",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=20,
        help="并行线程数。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖 output_dir 中已有文件后重跑。",
    )
    return parser.parse_args()


def main() -> None:
    """主流程：扫描输入、并行修正、汇总统计。"""
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    input_dir = get_long_path(args.input_dir)
    output_dir = get_long_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    src_files = collect_batch_json_files(input_dir, selected_models=args.selected_models)
    if not src_files:
        print(f"未找到 batch_*.json: {input_dir}")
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
    # results=[]
    # for t in tasks: 
    #     results_one=process_one(t)
    #     results.append(results_one)

    ok_cnt = sum(1 for x in results if x["status"] == "ok")
    failed_cnt = sum(1 for x in results if x["status"] == "failed")
    skip_cnt = sum(1 for x in results if x["status"] == "skip_exists")

    print(
        f"完成: total={len(results)}, ok={ok_cnt}, failed={failed_cnt}, skip_exists={skip_cnt}, "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
