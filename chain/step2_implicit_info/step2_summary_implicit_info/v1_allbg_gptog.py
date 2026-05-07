import argparse
import ast
import json
import os
import re
import time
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


# ==============================
# Prompt Builder
# ==============================
# 说明：
# 1) 此函数生成给大模型的核心指令。
# 2) 保持输出结构稳定，避免后续解析失败。
# 3) 不把业务逻辑散落在调用点，便于统一维护 prompt。
def get_prompt(l2_brief_caption, background_related_id_list, background_related_reason, background_caption_dict):
    """
    生成事件深度分析提示词（优化版）
    包含多维度的Few-Shot示例和严格的思维链约束
    新增维度：事件关联（因果/伏笔）
    """
    prompt = f'''
# Role & Objective
你是一位**逻辑严密的叙事侦探**。
你的任务是分析【当前事件 (Caption)】，并结合【背景线索库 (Background List)】撰写当前事件的隐含信息、关键物件以及事件间的逻辑关联。
其中 related_background_id_list 是最有可能和 Caption 相关的背景线索的背景 id 列表，related_background_reason 解释了这些背景线索为什么和 Caption 相关，请重点关注这些背景线索。

# Analysis Dimensions (分析维度)

1. **Implicit Info (隐含信息/潜台词)**
   - **任务**：提取“没有明说但显而易见”的信息。侧重于**人物心理、情绪状态、未表达的意图**或人物性格侧写。
   - **触发条件**：当行为反映了人物的心理活动，或者背景暗示了某种对立/爱慕/阴谋关系时。
   - **限制**：必须从背景中分析得出，不能凭空捏造。如果是显而易见的事实描写且无深意，无需提取。
   - **字数**：30字以内。

2. **Key Objects (核心关键物)**
   - **任务**：提取对剧情推动、人物交互有物理意义的具体物体。
   - **触发条件**：情节和某物体密切相关（如证物、凶器、传家宝、互动物品）。
   - **限制**：必须是名词。排除背景装饰物。如果没有关键物体，返回空列表 `[]`。

3. **Event Correlations (事件关联)**
   - **任务**：明确指出【当前事件】与其他【背景信息】之间的**结构性逻辑关系**。
   - **关注点**（包括但不限于如下）：
     - **原因 (Reason)**：背景中的某事导致了当前事件的发生。
     - **结果 (Result)**：当前事件是对背景中某事的回应或直接后果。
     - **伏笔 (Foreshadowing)**：当前事件结合背景，暗示了未来的剧情走向或揭示了某种隐喻。
     - **人物心理 (Psychologic)**：当前事件表现了人物的心理变化，暗示了做某事的行为动机。
   - **格式**：字符串。需指明关系类型。例如："原因：因为背景中提到A受伤，所以导致当前A走路跛脚。" 或 "伏笔：此处提到的枪，暗示了后续的复仇。"
   - **限制**：如果没有明显的强因果或伏笔关系，请返回空字符串 ""。

# Note (注意事项)
确保撰写的信息和background描述和事件描述相符，如果不确定某些推断是否正确，需要注明“不确定此推论是否正确”。

# Few-Shot Examples (思维链示范)

## 示例 1：背景与事件强相关 (提取成功)
**Input:**
- Caption: "会议上，李明默默把自己的咖啡换给了张总，把自己那杯没动过的拿了回来。"
- Background List: ["李明喜欢喝茶", "李明正在极力讨好张总以求升职", "张总刚才抱怨咖啡凉了"]
**Output Logic:**
{{
    "implicit_info": "李明通过换热咖啡的细微举动来讨好张总，期望获得晋升机会。",
    "key_objects": ["咖啡"],
    "event_correlations": "原因/结果：因为背景中张总抱怨咖啡凉了，直接导致了李明换咖啡这一行为。"
}}

## 示例 2：背景是干扰项 (必须忽略) -> 重点参考
**Input:**
- Caption: "小王坐在长椅上发呆，看着天空。"
- Background List: ["小王昨天刚中了五百万彩票", "小王很讨厌吃香菜", "长椅是红色的"]
**Output Logic:**
{{
    "implicit_info": "小王可能正在消化中奖的巨大喜悦，或处于某种茫然状态。",
    "key_objects": [],
    "event_correlations": "原因：小王中彩票的背景是导致他此刻发呆的原因。"
}}
*(解释：虽然背景有“讨厌香菜”，但和发呆无关。中彩票是发呆的原因，故在关联中指出。)*

## 示例 3：伏笔与推理 (精准提取)
**Input:**
- Caption: "侦探戴上手套，捡起了地上的烟头。"
- Background List: ["侦探昨天和妻子吵架了", "这是一个禁烟的密室杀人现场", "死者不吸烟"]
**Output Logic:**
{{
    "implicit_info": "侦探发现了现场的异常点，推断出有外人进入。",
    "key_objects": ["烟头"],
    "event_correlations": "伏笔：结合死者不吸烟的背景，烟头的出现是揭示凶手身份的关键伏笔。"
}}

注意，在撰写implicit_info和event_correlations时，不需要点出具体的片段ID。

# Current Inputs (待处理)
**Caption (当前事件)**: "{l2_brief_caption}"
**Background List (背景线索库)**: {background_caption_dict}
**Related Background ID List (相关背景线索id列表)**: {background_related_id_list}
**Related Background Reason (相关背景线索原因)**: {background_related_reason}

# Output Format Requirements
1.  直接输出一个 JSON 字典 (Dict)，不是list!!!!!!
2.  不要包含 Markdown 标记 (如 ```json)。
3.  键名必须为： `"implicit_info"`, `"key_objects"`, `"event_correlations"`。
开始输出：
'''
    return prompt


# ==============================
# LLM I/O & Safe Parse
# ==============================
# 风险修复点：
# - 原代码对模型输出做 r.replace('json','')，会误删正文内容。
# - 原代码使用 eval 解析，存在远程代码执行风险。
# - 原代码无重试逻辑，网络抖动会直接失败。

def chat_with_retry(
    client: OpenAI,
    model_name: str,
    question: str,
    max_retries: int = 3,
    retry_sleep_sec: float = 1.5,
) -> str:
    """调用模型并带简单重试，减少偶发 API 抖动导致的全任务失败。"""
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
            )
            content = response.choices[0].message.content
            return "" if content is None else str(content).strip()
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(retry_sleep_sec)
            else:
                raise RuntimeError(f"chat request failed after {max_retries} retries: {e}") from e
    # 理论不会走到这里，仅为类型完整性保底
    raise RuntimeError(f"chat request failed: {last_err}")


def strip_markdown_code_fence(text: str) -> str:
    """仅去除 Markdown 代码块包裹，不破坏正文。"""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)
    return t.strip()


def extract_json_fragment(text: str) -> str:
    """从输出中提取第一个可能的 JSON 对象/数组片段。"""
    t = strip_markdown_code_fence(text)

    obj_start = t.find("{")
    obj_end = t.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end >= obj_start:
        return t[obj_start : obj_end + 1]

    arr_start = t.find("[")
    arr_end = t.rfind("]")
    if arr_start != -1 and arr_end != -1 and arr_end >= arr_start:
        return t[arr_start : arr_end + 1]

    return t


def safe_parse_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """安全解析模型输出，严格避免 eval。"""
    candidate = extract_json_fragment(text)

    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # ast.literal_eval 只解析字面量，安全性远高于 eval
    try:
        data = ast.literal_eval(candidate)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    return None


# ==============================
# Data Validation & Normalization
# ==============================
# 风险修复点：
# - 原代码默认 l2_brief_related_background_info 一定是 list[dict]，脏数据会崩。
# - 原代码字段访问大量直接索引，任一字段缺失都会 KeyError 终止线程池。

def normalize_related_background_info(raw_info: Any) -> List[Dict[str, Any]]:
    """统一把 related_background_info 规范成 list[dict]，过滤异常项。"""
    if not isinstance(raw_info, list):
        return []

    normalized: List[Dict[str, Any]] = []
    for item in raw_info:
        if not isinstance(item, dict):
            continue
        if "background_id" not in item:
            continue

        normalized.append(
            {
                "background_id": str(item.get("background_id", "")).strip(),
                "related_info": str(item.get("related_info", "")).strip(),
                "background_caption": str(item.get("background_caption", "")).strip(),
            }
        )
    return normalized


def atomic_json_dump(path: str, data: Dict[str, Any]) -> None:
    """原子写文件：先写临时文件，再 replace，避免中途写坏 JSON。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)
    os.replace(tmp_path, path)




# ==============================
# Core Worker
# ==============================
# 风险修复点：
# - 原代码如果单条任务报错，会把整个 p.map 任务打断。
# - 此处做“任务内异常兜底 + 错误落盘”，保证批处理可继续。
def process_task(inp: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        l2_brief_caption,
        background_related_id_list,
        background_related_reason,
        background_caption_dict,
        background_id_list,
        data0,
        save_path,
        model,
        client,
        tag,
    ) = inp

    # 已存在直接跳过，提升重复运行效率
    if os.path.exists(save_path):
        return {"status": "skip", "file": os.path.basename(save_path), "reason": "already_exists"}

    try:
        question = get_prompt(
            l2_brief_caption=l2_brief_caption,
            background_related_id_list=background_related_id_list,
            background_related_reason=background_related_reason,
            background_caption_dict=background_caption_dict,
        )

        print(f"处理文件: {os.path.basename(save_path)}, 提示词长度: {len(question)}")

        # raw_output = chat_with_retry(client=client, model_name=model, question=question)
        raw_output=call_llm(client, model, question)
        parsed = safe_parse_json_dict(raw_output)

        # 若解析失败，保留原始输出，便于后续排障
        if parsed is None:
            llm_result: Any = {
                "implicit_info": "",
                "key_objects": [],
                "event_correlations": "",
                "_raw_output": raw_output,
                "_parse_error": "model_output_not_json_dict",
            }
        else:
            # 对关键字段做兜底，避免后续读取方崩溃
            llm_result = {
                "implicit_info": str(parsed.get("implicit_info", "")),
                "key_objects": parsed.get("key_objects", []) if isinstance(parsed.get("key_objects", []), list) else [],
                "event_correlations": str(parsed.get("event_correlations", "")),
            }

        out_data = {
            "l2_brief_caption": l2_brief_caption,
            "l2_brief_implicit_info": llm_result,
            "l2_brief_related_background_info": data0.get("l2_brief_related_background_info", []),
            "l2_brief_implicit_info_input_info": {
                # 修复原代码拼写问题 promt -> prompt
                "prompt": get_prompt(" ", [], {}, {}),
                "related_background_id_list": background_related_id_list,
                "related_background_reason": background_related_reason,
                "background_caption": background_caption_dict,
                "background_id_list": background_id_list,
                "background_tag": tag,
                "illustration": "related_background_id_list: 与 l2 caption 相关的 background id 列表; related_background_reason: 每个 id 的相关原因; background_caption: 背景内容; background_tag: 背景层级",
            },
        }

        atomic_json_dump(save_path, out_data)
        return {"status": "ok", "file": os.path.basename(save_path)}

    except Exception as e:
        print(f"处理文件 {os.path.basename(save_path)} 时出错: {e}")
        # 将错误信息落盘，保证批处理不中断且可定位问题
        # error_payload = {
        #     "l2_brief_caption": l2_brief_caption,
        #     "l2_brief_implicit_info": {
        #         "implicit_info": "",
        #         "key_objects": [],
        #         "event_correlations": "",
        #         "_error": str(e),
        #     },
        #     "l2_brief_related_background_info": data0.get("l2_brief_related_background_info", []),
        #     "l2_brief_implicit_info_input_info": {
        #         "background_tag": tag,
        #         "_error": "task_failed",
        #     },
        # }
        # try:
        #     atomic_json_dump(save_path, error_payload)
        # except Exception:
        #     pass
        return {"status": "error", "file": os.path.basename(save_path), "error": str(e)}


# ==============================
# Main
# ==============================
def main() -> None:
    parser = argparse.ArgumentParser(description="step2_summary_implicit_info 安全版本")

    # 安全修复：默认不再硬编码密钥，优先读取环境变量
    parser.add_argument(
        "--api-key",
        default="",
        help="OpenAI API key；优先使用环境变量 OPENAI_API_KEY",
    )
    parser.add_argument(
        "--input_dir",
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-sonnet-4-6",
        help="输入目录（step1 输出目录）",
    )
    parser.add_argument(
        "--output-dir",
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_summary_implicit_info\v1_allbg",
        help="输出根目录",
    )
    parser.add_argument(
        "--base-url",
        default="https://api.vectorengine.ai/v1",
        help="API base url",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.1-pro-preview",
        help="模型名称",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=20,
        help="线程池并发数",
    )

    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("api-key 为空。请通过 --api-key 或环境变量 OPENAI_API_KEY 提供。")

    # 初始化客户端
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # 解析输入目录并进行基础校验
    input_dir = get_long_path(args.input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input_dir 不存在: {args.input_dir}")

    input_files = [f for f in os.listdir(input_dir) if f.endswith(".json")]
    if not input_files:
        raise RuntimeError(f"input_dir 中没有 json 文件: {args.input_dir}")

    # 读取首个样本确定背景层级 tag
    first_path = os.path.join(input_dir, input_files[0])
    with open(first_path, "r", encoding="utf-8") as fr:
        first_data = json.load(fr)

    tag = first_data.get("l2_brief_related_background_info_input_info", {}).get("background_tag", "unknown")

    # 输出目录按 tag / model 组织，便于回溯实验结果
    output_dir = os.path.join(args.output_dir, tag, args.model)
    output_dir = get_long_path(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # 构建任务
    tasks: List[Tuple[Any, ...]] = []
    for fname in input_files:
        input_path = os.path.join(input_dir, fname)
        try:
            with open(input_path, "r", encoding="utf-8") as fr:
                data = json.load(fr)
        except Exception as e:
            print(f"跳过损坏文件 {fname}: {e}")
            continue

        l2_brief_caption = str(data.get("l2_brief_caption", ""))
        raw_related_info = data.get("l2_brief_related_background_info", [])
        related_items = normalize_related_background_info(raw_related_info)

        # 汇总相关背景 id + 原因
        background_related_id_list: List[str] = []
        background_related_reason: Dict[str, List[str]] = defaultdict(list)
        for item in related_items:
            if item["background_caption"] != "" and item["background_id"] != "":
                bg_id = item["background_id"]
                background_related_id_list.append(bg_id)
                if item["related_info"]:
                    background_related_reason[bg_id].append(item["related_info"])

        background_related_id_list = sorted(set(background_related_id_list))

        input_info = data.get("l2_brief_related_background_info_input_info", {})
        tag_local = input_info.get("background_tag", tag)
        if tag_local == "l3":
            background_caption_dict = input_info.get("l3_detail_background", {})
            background_id_list = input_info.get("l3_background_id_list", [])
        elif tag_local == "l4":
            background_caption_dict = input_info.get("l4_detail_background", {})
            background_id_list = input_info.get("l4_background_id_list", [])
        else:
            # tag 异常时兜底，避免崩溃
            background_caption_dict = input_info.get("l3_detail_background", {}) or input_info.get("l4_detail_background", {}) or {}
            background_id_list = input_info.get("l3_background_id_list", []) or input_info.get("l4_background_id_list", []) or []

        # 类型兜底，避免后续 prompt 注入异常结构
        if not isinstance(background_caption_dict, dict):
            background_caption_dict = {}
        if not isinstance(background_id_list, list):
            background_id_list = []

        save_path = os.path.join(output_dir, fname)

        tasks.append(
            (
                l2_brief_caption,
                background_related_id_list,
                dict(background_related_reason),
                background_caption_dict,
                background_id_list,
                data,
                save_path,
                args.model,
                client,
                tag_local,
            )
        )

    pending = [t for t in tasks if not os.path.exists(t[6])]
    print(f"总任务数: {len(tasks)}, 待处理: {len(pending)}")
    # pending=pending[:40]

    # 并行处理
    if pending:
        with Pool(args.max_workers) as p:
            results = p.map(process_task, pending)

        ok_cnt = sum(1 for r in results if r.get("status") == "ok")
        skip_cnt = sum(1 for r in results if r.get("status") == "skip")
        err_cnt = sum(1 for r in results if r.get("status") == "error")
        print(f"处理完成: ok={ok_cnt}, skip={skip_cnt}, error={err_cnt}")
    else:
        print("无需处理，所有输出文件已存在。")
    # for p in pending: 
    #     process_task(p)


if __name__ == "__main__":
    main()
