import argparse
import ast
import json
import os
import re
from multiprocessing.dummy import Pool

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path

def get_prompt_change_id(cur_id, id_list):
    prompt = f'''
    输入为一个id，和一个id列表，请找出id列表中和该id最相似的一个id。只需要输出最相似id，不需要输出其他内容。例如，输入id为L4-0_L3-5，id列表为[L4-1_L3-5,L4-1_L3-6,L4-1_L3-7]，则输出L4-1_L3-5。
    输入id为：{cur_id}
    id列表为：{id_list}
    '''
    return prompt


def get_prompt_v2(caption_text):
    prompt = f'''
    修正输入内容，确保输出符合以下格式，可被json解析。不要更改其余信息，不要输出其他内容。
    [
        {{
            "background_id": "对应背景的原始ID(保持原样)",
            "related_info": "提炼后的相关背景信息(50字以内)"
        }}
    ]
    输入为：{caption_text}
    '''
    return prompt


def get_prompt(caption_text, background_list, background_id_list):
    prompt = f'''
# Role & Objective
你是一位逻辑严密的叙事分析助手。
你的任务是审视【背景线索库 (Background List)】，从中筛选出能解释或补充【当前事件 (Caption)】的关键信息。

# Analysis Steps

1. 判断相关性
请逐条分析 background_list 中的信息，判断其是否与 caption 存在以下逻辑关联：
- 因果关系：背景是导致事件发生的直接原因
- 心理映射：事件动作反映背景中的性格/情绪
- 关键设定：事件涉及的物品/环境在背景中有说明
任何你认为可能有关的信息，都应当纳入。
输出相关id时，务必检查id是否存在于 Background Id List 中。

2. 信息提炼
对于判定为“相关”的背景：
- 提取与 caption 产生联系的核心信息
- 保持原意准确前提下简化表达
- 每条 related_info 严格控制在50字以内

# Current Inputs
Caption: "{caption_text}"
Background List: {background_list}
Background Id List: {background_id_list}

# Output Format Requirements
1. 仅输出标准 JSON List
2. 格式如下：
[
    {{
        "background_id": "对应背景的原始ID(保持原样)",
        "related_info": "提炼后的相关背景信息(50字以内)"
    }}
]
3. 若没有相关背景，输出 []
4. 禁止输出 Markdown 包裹
'''
    return prompt


def chat_gpt_gemini(client, model_name, question, strip_mode_1=False, strip_mode_2=False):
    content = [{"type": "text", "text": question}]
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}],
    )
    r = response.choices[0].message.content
    if r is None:
        return ""
    r = str(r).strip()
    r = re.sub(r"^```(?:json)?\s*", "", r, flags=re.IGNORECASE)
    r = re.sub(r"\s*```$", "", r)
    return r.strip()


def extract_json_fragment(text):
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


def safe_load_json_like(text):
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


def is_related_bg_list(obj):
    if not isinstance(obj, list):
        return False
    for item in obj:
        if not isinstance(item, dict):
            return False
        if "background_id" not in item or "related_info" not in item:
            return False
    return True


def attach_background_caption(ans, useful_bg, client):
    id_list = list(useful_bg.keys())
    for a in ans:
        bg_id = str(a.get("background_id", "")).strip()
        if bg_id in useful_bg:
            a["background_caption"] = useful_bg[bg_id]
            continue

        change_id_prompt = get_prompt_change_id(bg_id, id_list)
        change_id_output = chat_gpt_gemini(client, "gpt-5.3-chat-latest", change_id_prompt)
        change_id_output = str(change_id_output).strip()
        a["background_caption"] = useful_bg.get(change_id_output, "")
    return ans


def judge_related_bg_parseable(client, related_bg,model):
    judge_prompt = f'''
判断下面文本中的一部分是否已经能解析为以下 JSON List 格式（字段必须包含 background_id 和 related_info）：
[
    {{
        "background_id": "...",
        "related_info": "..."
    }}
]

如果可以，输出：{{"can_parse": true}}
如果不可以，输出：{{"can_parse": false}}
不要输出任何其他内容。

待判断文本：
{related_bg}
'''
    output = chat_gpt_gemini(client, model, judge_prompt)
    parsed = safe_load_json_like(output)
    if isinstance(parsed, dict):
        return bool(parsed.get("can_parse", False))
    return False


def continue_process(save_path): 
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as fr:
            data = json.load(fr)
        try:
            save_info=data['l2_brief_related_background_info']
            if isinstance(save_info, list):
                return True
        except: 
            pass
    return False

def process(inp):
    related_bg, data, save_path, client, model, useful_bg = inp
    
    if continue_process(save_path): 
        return

    question0 = get_prompt_v2(related_bg)
    print(f'处理文件: {os.path.basename(save_path)}, 提示词长度: {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)

    ans = safe_load_json_like(output)
    if is_related_bg_list(ans):
        ans = attach_background_caption(ans, useful_bg, client)
    else:
        ans = output

    data["l2_brief_related_background_info"] = ans
    data["l2_brief_related_background_info_input_info"]['refine_model'] = model

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def summary_sub_event(inp):
    l2_brief_caption, useful_bg, useful_id, save_path, client, model, data = inp

    if continue_process(save_path): 
        return
    
    question0 = get_prompt(l2_brief_caption, useful_bg, useful_id)
    print(f'处理文件: {os.path.basename(save_path)}, 提示词长度: {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)

    ans = safe_load_json_like(output)
    if is_related_bg_list(ans):
        ans = attach_background_caption(ans, useful_bg, client)
    else:
        ans = output

    data["l2_brief_related_background_info"] = ans
    data["l2_brief_related_background_info_input_info"]['refine_model'] = model

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def get_long_path(path):
    abs_path = os.path.abspath(path)
    if os.name == "nt":
        return f"\\\\?\\{abs_path}"
    return abs_path


from tqdm import tqdm
def main():
    parser = argparse.ArgumentParser(description="事件分析解析器")
    parser.add_argument(
        "--api-key",
        default="",
        help="OpenAI API密钥",
    )
    parser.add_argument(
        "--input_dir",
        default=rf"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step1_extract_related_info_from_background\v1_2\l3\claude-sonnet-4-6",
    )

    parser.add_argument(
        "--l2_brief_path",
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_brief.json",
        help="输入文件目录",
    )
    parser.add_argument(
        "--l3_detail_path",
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l3_detail.json",
        help="L3级背景信息文件路径",
    )
    parser.add_argument(
        "--l4_detail_path",
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l4_detail.json",
        help="L4级背景信息文件路径",
    )

    parser.add_argument(
        "--output-dir",
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-sonnet-4-6",
        help="输出结果目录",
    )

    parser.add_argument(
        "--tag",
        default="l3",
        help="使用哪个level作为背景信息，可选l3或l4",
    )

    parser.add_argument(
        "--base-url",
        default="https://api.vectorengine.ai/v1",
        help="API基础地址",
    )

    parser.add_argument("--model", default="gpt-4.1-mini", help="使用的模型名称")
    parser.add_argument("--replace_model", default="claude-sonnet-4-5-20250929-thinking", help="使用的模型名称")

    parser.add_argument("--max-workers", type=int, default=10, help="最大进程数")

    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    args.output_dir = get_long_path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.l3_detail_path, "r", encoding="utf-8") as fr:
        _ = json.load(fr)
    with open(args.l4_detail_path, "r", encoding="utf-8") as fr:
        _ = json.load(fr)

    batch = []
    batch2 = []
    can_parse_cnt={
        'true':0,
        'false':0,
    }

    args.input_dir = get_long_path(args.input_dir)
    model_or = os.path.basename(args.input_dir)

    for i in tqdm(os.listdir(args.input_dir)):
        if not i.endswith(".json"):
            continue

        save_path = os.path.join(args.output_dir, i)
        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as fr:
                data = json.load(fr)
        else:
            with open(os.path.join(args.input_dir, i), "r", encoding="utf-8") as fr:
                data = json.load(fr)

        if isinstance(data.get("l2_brief_related_background_info"), list):
            with open(save_path, "w", encoding="utf-8") as fw:
                json.dump(data, fw, indent=4, ensure_ascii=False)
            continue

        related_bg = data.get("l2_brief_related_background_info", "")
        background_tag = data["l2_brief_related_background_info_input_info"]["background_tag"]
        if background_tag == "l4":
            useful_bg = data["l2_brief_related_background_info_input_info"]["l4_detail_background"]
            useful_id = data["l2_brief_related_background_info_input_info"]["l4_background_id_list"]
        else:
            useful_bg = data["l2_brief_related_background_info_input_info"]["l3_detail_background"]
            useful_id = data["l2_brief_related_background_info_input_info"]["l3_background_id_list"]

        if len(str(related_bg)) > 10:
            can_parse = judge_related_bg_parseable(client, related_bg,model=args.model)
            print(can_parse)
            if can_parse:
                batch.append((related_bg, data, save_path, client, args.model, useful_bg))
                can_parse_cnt['true'] += 1
            else:
                l2_brief_caption = data["l2_brief_caption"]
                batch2.append((l2_brief_caption, useful_bg, useful_id, save_path, client, args.replace_model, data))
                can_parse_cnt['false'] += 1
        else:
            l2_brief_caption = data["l2_brief_caption"]
            batch2.append((l2_brief_caption, useful_bg, useful_id, save_path, client, model_or, data))

    print('len(batch2)', len(batch2))
    print('len(batch)', len(batch))
    print('can_parse_cnt', can_parse_cnt)
    
    with Pool(args.max_workers) as p:
        p.map(summary_sub_event, batch2)

    with Pool(args.max_workers) as p:
        p.map(process, batch)


if __name__ == "__main__":
    main()
