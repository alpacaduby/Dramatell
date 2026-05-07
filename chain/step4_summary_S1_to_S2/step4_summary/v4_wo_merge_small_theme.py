import argparse
import copy
import json
import os
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Tuple

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

# def get_long_path(path: str) -> str:
#     abs_path = os.path.abspath(path)
#     if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
#         return f"\\\\?\\{abs_path}"
#     return abs_path


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def choose_title_text(item: Dict[str, Any]) -> str:
    title_candidates = ensure_list(item.get("summary_S2_title_candidates(tmp)", []))
    title_candidates = [str(x).strip() for x in title_candidates if str(x).strip()]
    if not title_candidates:
        return ""

    seen = set()
    deduped: List[str] = []
    for title in title_candidates:
        if title in seen:
            continue
        seen.add(title)
        deduped.append(title)
    return "；".join(deduped)


def id_sort_key(v: str):
    if v.isdigit():
        return (0, int(v))
    return (1, v)


def map_input_for_prompt(item: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], int]:
    caption_map = item.get("from_summary_S1_caption", {}) or {}
    keyword_map = item.get("from_summary_S1_keywords", {}) or {}
    related_ids = item.get("related_summary_S1_id_list", []) or []

    id_list = [str(x) for x in related_ids if str(x).strip()]
    if not id_list:
        id_list = [str(k) for k in caption_map.keys()]
    id_list=list(set(id_list))
    id_list.sort(key=lambda x: int(x))

    prompt_input: Dict[str, Dict[str, Any]] = {}
    for sid in id_list:
        sid_int = int(sid) if sid.isdigit() else sid

        caption = caption_map.get(sid, caption_map.get(sid_int, ""))
        kw = keyword_map.get(sid, keyword_map.get(sid_int, {}))
        if not isinstance(kw, dict):
            kw = {}

        prompt_input[sid] = {
            "event": caption,
            "implicit_info": kw.get("implicit_info", ""),
            "key_objects": ensure_list(kw.get("key_objects", [])),
        }

    return prompt_input, len(prompt_input)


def get_prompt(caption_list, wordcnt, title):
    """
    根据结构化数据生成视频摘要Prompt
    要求：具体不模糊 + 不漏事件 + 极度精简、无多余修饰 + 长度严格控制
    输出keywords仅包含：implicit_info, key_objects
    """
    prompt_instructions = f"""
你是专业视频内容分析AI。请严格按输入完成两项任务：生成连贯摘要（description）、整合结构化关键词（keywords）。

# 🔑 输入格式
- 输入 `caption_list` 为字典：{{"片段ID": {{字段}}}}，title为摘要主线信息：{title}
- `caption_list`每个片段固定字段：
  • `event`：事件描述
  • `implicit_info`：隐含信息
  • `key_objects`：关键物体
  • `event_correlations`：事件关联/伏笔

1. 生成摘要
- 结合event和implicit_info生成摘要，摘要中可以适当体现部分隐含信息，使得描述更具有解释性。其余未在摘要中体现的隐含信息写在implicit_info中。
- 注意：event和implicit_info每句话结尾可能附带如 [0] 这类标识，请勿删除。如果摘要中的某一句话参考了不同来源的信息，则结尾需要标注所有出处，格式为[0,1]。例如该摘要参考了event中的“A打了B[0]。”和implicit_info中的“A对B心怀不满[2]。”，生成的摘要为：A对B心怀不满[0]，所以A打了B[2]。该类标识代表时间信息，数字越小，对应内容在剧情中出现的时间越早。可依据此标识规范梳理总结文本的时间顺序。
- **以title信息的为主题撰写摘要，和主题相关的事件可以写得更详细，其他则可以更简略甚至删除，主要任务是交代清楚和主题有关的剧情。**如果事件id1和title关系较小，且和其他一些事件（如id2）关系较为紧密，则总结后句末可用[id1,id2]表示。




# 📝 摘要生成规则
1. 字数**严格控制在 {wordcnt} 字左右**，允许稍微增加字数，但尽可能保证简洁。
2. 保留核心事实：删除不必要的形容词、场景渲染，不写氛围等无关细节。
3. 注意，*片段ID*不一定表示时间先后顺序，结合event和implicit_info中句子末尾的数字标识判断时间，数字越小代表时间越早。
4. 描述必须具体，禁止模糊概括：
   禁止把「A打了B」写成「A与B冲突」；禁止把「赐金创药膏」写成「给予赏赐」；必须写清人物+动作，例如[A打了B]，不能写成[B被打了]。
5. 语句紧凑简洁，不使用长修饰句，不添加额外联想。
6. 不遗漏关键情节、关键人物、关键动作、关键结果。
7. 可能一个事件点在多个片段中均有提及，该事件点只需要在总结中提及一次，注意不同事件点的时间顺序。
8. 仔细检查是否存在重要情节遗漏，如有需要补充。
9. 不要遗漏事件的前因后果（如有交代），保证逻辑的流畅性。


# 2. 整合关键词（keywords）
仅保留以下两个字段：
- `"implicit_info"`：
    - 整理**未在总结中体现**的隐含信息。
    - 不要和总结中的信息重复，只体现总结中未提及的信息，且该信息应该保留原有细节，不能太模糊。
    - 注意：每句话结尾可能附带如 ["0"] 这类标识，请勿删除。该类标识代表时间信息，数字越小，对应内容在剧情中出现的时间越早。可依据此标识规范梳理总结文本的时间顺序。
    - 不宜过长（不得超过总结的1/2），在言简意赅的情况下交代清晰具体。
    - 注意保存的是“隐含信息”，一般是指未在剧情中直接体现的信息，例如某某事件体现了某人的性格、转变，某事件是伏笔等等。只收集符合隐含信息定义的信息。
- `"key_objects"`：合并所有关键物体并去重，返回列表

#3. 生成标题（title）
生成摘要和隐含信息的标题，最好能简短交代核心事件和隐含信息，30字左右。

# ⚠️ 输出格式
1. 只输出**合法JSON**，仅含 `"title"`、 `"description"` 和 `"keywords"`
2. `keywords` 内只允许 `"implicit_info"`、`"key_objects"`
3. 纯中文，无任何多余文字、注释
4. JSON格式规范，无双引号错误、无尾逗号

# 💡 输入输出示例
【输入】
title: "康熙皇帝驾崩，新帝雍正",
caption_list:{{
  "0": {{
    "event": "画面以雍容盛放的红牡丹与飞檐翘角的古典宫殿剪影缓缓展开，朱红宫墙与鎏金殿宇交织出浓郁的清宫氛围，伴随着庄重旁白宣告康熙皇帝驾崩，新帝雍正正式继承皇位，开启清朝新一轮皇权更迭[0]。",
    "implicit_info": "新帝登基，权力更迭之际[0]",
    "key_objects": ["红牡丹", "古典建筑"],
    "event_correlations": ["背景铺垫：引出雍正登基的历史节点"]
  }},
  "1": {{
    "event": "隆科多与年羹尧身着制式官服并肩沿汉白玉石阶登上太和殿，步入金碧辉煌的殿内[2]；雍正帝身着明黄龙袍端坐于龙椅之上，殿下文武百官整齐列队，依次行三叩九拜之礼，向新帝俯首朝贺[3]。",
    "implicit_info": "二人地位显赫，深受新帝倚重[1]",
    "key_objects": ["龙椅", "官服"],
    "event_correlations": ["承接大典，展示核心重臣"]
  }}
}}

【输出】
{{
  "title": "雍正登基，隆科多与年羹尧受倚重",
  "description": "红牡丹与宫殿点明清朝背景，康熙驾崩雍正登基[0]，隆科多与年羹尧入殿[2]，雍正接受百官行礼[3]。",
  "keywords": {{
    "implicit_info": "雍正登基开启权力更迭[0]，隆科多与年羹尧深受新帝倚重[1]",
    "key_objects": ["红牡丹", "古典建筑", "龙椅", "官服"]
  }}
}}

# 🌐 待处理数据
title: {title}
事件描述：{caption_list}

"""
    return prompt_instructions


# def call_llm(client: OpenAI, model_name: str, question: str) -> str:
#     # safety_settings = {
#     #     "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
#     #     "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
#     #     "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
#     #     "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE"
#     # }
#     try:
#         response = client.chat.completions.create(
#             model=model_name,
#             messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
#             # extra_headers={
#             #     "X-Gemini-Safety-Settings": str(safety_settings)  # 具体头字段请参考你的兼容端点文档
#             # }
#         )
#         content = response.choices[0].message.content or ""
#         if isinstance(content, list):
#             parts: List[str] = []
#             for item in content:
#                 if isinstance(item, dict) and item.get("type") == "text":
#                     parts.append(item.get("text", ""))
#                 else:
#                     parts.append(str(item))
#             return "".join(parts)
#         return str(content)
#     except Exception as e:
#         return 'Error Code ' + str(e)

def parse_output(output: str) -> Any:
    text = (output or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and l < r:
        try:
            return json.loads(text[l : r + 1])
        except Exception:
            return text
    return text


def summarize_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    idx, item, input_path, save_dir, model, api_key, base_url = task
    save_path = os.path.join(save_dir, f"{idx}.json")

    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as fr:
            return json.load(fr)

    prompt_input, n_events = map_input_for_prompt(item)
    target_words = n_events * 30
    title_text = choose_title_text(item)
    len_input_str=len(str(prompt_input))+len(title_text)
    print('input_str_len:',len_input_str)
    question = get_prompt(prompt_input, target_words, title_text)

    client = OpenAI(api_key=api_key, base_url=base_url)
    raw_output = call_llm(client, model, question)
    if 'Error' in raw_output:
        parsed_output = raw_output
    else:
        parsed_output = parse_output(raw_output)
    len_out_str=len(str(parsed_output))
    print('len_out_str:',len_out_str)

    if isinstance(parsed_output, dict):
        summary_s2 = {
            "summary_S2_title": parsed_output.get("title", ""),
            "summary_S2_caption": parsed_output.get("description", ""),
            "summary_S2_keywords": parsed_output.get("keywords", {}),
            "from_summary_S1_id_list": item.get("related_summary_S1_id_list", []),
            "from_summary_S1_caption": item.get("from_summary_S1_caption", {}),
            "from_summary_S1_keywords": item.get("from_summary_S1_keywords", {}),
            "from_summary_S1_file": item.get("from_summary_S1_file", {}),
        }
    else:
        summary_s2 = parsed_output

    out = {
        "summary_S2": summary_s2,
        "step4_step3_input_info_summary_S2": {
            "step2_merge_output_path": input_path,
            "prompt_full": question,
            "prompt_input": prompt_input,
            "prompt_title": title_text,
            "prompt_input_len": n_events,
            "raw_input_item": copy.deepcopy(item),
            "model": model,
        },
        "raw_model_output": raw_output,
        "len_input_str":len_input_str,
        "len_output_str":len_out_str,
    }

    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(out, fw, ensure_ascii=False, indent=4)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step4: 基于 merged_related_summary_S1_info 生成 summary_S2")
    parser.add_argument(
        "--input-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step2_merge\chunk_size_30000_overlap_2000\v2_wo_merge_small_gem\step2_sorted_by_first\step2_0.8\merged_related_summary_S1_info.json",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v4_wo_merge_small_theme",
    )
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    # parser.add_argument("--model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        # default="",#!tmp
        default="",
        # default="",#!tmp
        # default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        # default="https://api.pumpkinaigc.online/v1/",
        # default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    return parser.parse_args()

   
def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("缺少 API key，请通过 --api-key 提供")

    input_path = get_long_path(args.input_path)
    save_dir = get_long_path(os.path.join(args.save_dir, args.model))
    os.makedirs(save_dir, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as fr:
        data = json.load(fr)
    
    len_useful_d_list=[]
    num_related_S1_list=[]
    print(f"num related_S1 group: {len(data)}")
    for d in data: 
        useful_d,num_related_S1 = map_input_for_prompt(d)
        len_useful_d_list.append(len(str(useful_d)))
        num_related_S1_list.append(num_related_S1)
        
    print(f"max len_useful_d: {max(len_useful_d_list)}")
    print(f"avg len_useful_d: {sum(len_useful_d_list)/len(len_useful_d_list)}")
    print(f"max num_related_S1: {max(num_related_S1_list)}")
    print(f"avg num_related_S1: {sum(num_related_S1_list)/len(num_related_S1_list)}")
    
    if not isinstance(data, list):
        raise TypeError("输入文件必须是 list")

    print(f"num merged summary_S1 groups: {len(data)}")

    work_items = data[: args.batch_limit] if args.batch_limit else data
    tasks = [
        (idx, item, args.input_path, save_dir, args.model, args.api_key, args.base_url)
        for idx, item in enumerate(work_items)
    ]

    print(f"task_len: {len(tasks)}")
    # tasks=tasks[:10]
    with Pool(args.pool_size) as pool:
        all_results = pool.map(summarize_one, tasks)
    # all_results=[]
    # for task in tasks:
    #     all_results.append(summarize_one(task))
    len_input_str_list = []
    len_output_str_list = []
    missing_metric_count = 0
    for a in all_results:
        len_input_str = a.get("len_input_str")
        len_output_str = a.get("len_output_str")
        if isinstance(len_input_str, (int, float)) and isinstance(len_output_str, (int, float)):
            len_input_str_list.append(len_input_str)
            len_output_str_list.append(len_output_str)
        else:
            missing_metric_count += 1

    if len_input_str_list and len_output_str_list:
        avg_len_input_str = sum(len_input_str_list) / len(len_input_str_list)
        print(f"avg len_input_str: {avg_len_input_str}")
        avg_len_output_str = sum(len_output_str_list) / len(len_output_str_list)
        print(f"avg len_output_str: {avg_len_output_str}")
        print(f"out/in ratio: {avg_len_output_str / avg_len_input_str}")
    else:
        print("No valid len_input_str/len_output_str found in results, skip length statistics.")

    if missing_metric_count:
        print(f"warning: {missing_metric_count} cached result(s) missing len_input_str/len_output_str.")

    print(f"done. total={len(all_results)}")
    print(f"save_dir={save_dir}")


if __name__ == "__main__":
    main()
