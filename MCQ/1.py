import argparse
"""构建 step7 证据选择多选数据集：从 step6 refined_answer 聚合证据、生成干扰项并输出 MCQ JSON。"""

import json
import multiprocessing as mp
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import DefaultHttpxClient, OpenAI
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from question_generation.utils import call_llm, get_long_path  # type: ignore[reportMissingImports]


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("缺少 API Key，请通过 --api_key 传入。")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=DefaultHttpxClient(verify=False),
        max_retries=0,
    )


def parse_hms_to_seconds(text: str) -> Optional[float]:
    parts = text.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        h = int(parts[0])
        m = int(parts[1])
        s = float(parts[2])
    except Exception:
        return None
    return h * 3600 + m * 60 + s


def parse_time_span(span: str) -> Optional[Tuple[int, float, float]]:
    text = str(span or "").strip()
    if "_" not in text:
        return None
    left, right = text.split("_", 1)
    if "-" not in left or "-" not in right:
        return None
    ep1_text, t1_text = left.split("-", 1)
    ep2_text, t2_text = right.split("-", 1)
    try:
        ep1 = int(ep1_text)
        ep2 = int(ep2_text)
    except Exception:
        return None
    if ep1 != ep2:
        return None
    t1 = parse_hms_to_seconds(t1_text)
    t2 = parse_hms_to_seconds(t2_text)
    if t1 is None or t2 is None:
        return None
    start = min(t1, t2)
    end = max(t1, t2)
    if end <= start:
        return None
    return ep1, start, end


STOPWORDS: Set[str] = {
    "这个",
    "那个",
    "以及",
    "然后",
    "最后",
    "其中",
    "因为",
    "所以",
    "如果",
    "为了",
    "通过",
    "但是",
    "而且",
    "并且",
    "已经",
    "正在",
    "没有",
    "一个",
    "一些",
    "一种",
    "相关",
    "问题",
    "片段",
    "剧情",
    "表现",
    "说明",
    "强调",
    "讨论",
    "表示",
    "认为",
    "选择",
    "最终",
    "进行",
    "之后",
    "之前",
}


def extract_tokens(text: str) -> Set[str]:
    raw = str(text or "").strip().lower()
    if not raw:
        return set()
    out: Set[str] = set()
    for part in re.findall(r"[a-z0-9_]+", raw):
        if len(part) >= 2:
            out.add(part)
    for part in re.findall(r"[\u4e00-\u9fff]{2,8}", raw):
        if part in STOPWORDS:
            continue
        out.add(part)
        if len(part) >= 4:
            for i in range(0, len(part) - 1):
                gram = part[i : i + 2]
                if gram not in STOPWORDS:
                    out.add(gram)
    return out


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    if union <= 0:
        return 0.0
    return inter / union


def iou_1d(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0.0
    return inter / union


def gap_1d(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    if a_end < b_start:
        return b_start - a_end
    if b_end < a_start:
        return a_start - b_end
    return 0.0


def is_time_conflict_or_adjacent(
    cand_time: Optional[Tuple[int, float, float]],
    gold_times: List[Optional[Tuple[int, float, float]]],
    exclude_adjacent_seconds: float,
) -> bool:
    if cand_time is None:
        return False
    ep_c, c_start, c_end = cand_time
    for g_time in gold_times:
        if g_time is None:
            continue
        ep_g, g_start, g_end = g_time
        if ep_c != ep_g:
            continue
        if iou_1d(c_start, c_end, g_start, g_end) > 0:
            return True
        if gap_1d(c_start, c_end, g_start, g_end) <= max(0.0, exclude_adjacent_seconds):
            return True
    return False


def shorten_text(text: str, max_chars: int) -> str:
    t = str(text or "").strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1].rstrip() + "…"


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))


def normalize_text_whitespace(text: str, remove_all_for_cjk: bool = True) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    collapsed = re.sub(r"\s+", " ", raw).strip()
    if remove_all_for_cjk and contains_cjk(collapsed):
        return re.sub(r"\s+", "", collapsed)
    return collapsed


def split_sentences(text: str) -> List[str]:
    cleaned = normalize_text_whitespace(text, remove_all_for_cjk=True)
    if not cleaned:
        return []
    chunks = re.split(r"[。！？；;]", cleaned)
    return [x for x in chunks if x]


def to_declarative_sentence(text: str) -> str:
    s = normalize_text_whitespace(text, remove_all_for_cjk=True)
    if not s:
        return s
    # 去掉“243中/从243可知/该caption中”等引用式前缀，改为直接陈述。
    s = re.sub(
        r"^(?:在)?(?:该|本)?(?:caption|片段)?\s*\d+\s*(?:中|里)?(?:可知|可见|显示|表明|提到|说明)?[，,:：]?",
        "",
        s,
    )
    s = re.sub(
        r"^从(?:该|本)?(?:caption|片段)?\s*\d+\s*(?:中)?(?:可知|可见|显示|表明|提到|说明)?[，,:：]?",
        "",
        s,
    )
    s = re.sub(r"^(?:该|本)(?:caption|片段)(?:中|里)?[，,:：]?", "", s)
    # 清理句中常见“从243可知”等插入式引用。
    s = re.sub(
        r"(?:从)?(?:该|本)?(?:caption|片段)?\s*\d+\s*(?:中|里)?(?:可知|可见|显示|表明|提到|说明)[，,:：]?",
        "",
        s,
    )
    # 清理无前缀编号引用，如“155中...”“idx102中...”及“从155可知...”
    s = re.sub(r"(?:^|[；;，,])(?:idx)?\d+\s*中", "；", s)
    s = re.sub(r"(?:^|[；;，,])从(?:idx)?\d+\s*可知", "；", s)
    s = re.sub(r"(?:^|[；;，,])(?:idx)?\d+\s*里", "；", s)
    s = re.sub(r"[；;]{2,}", "；", s)
    s = s.strip("，,。；;：:!！?？ ")
    return s


def sanitize_snippet_sentence(snippet: str, max_chars: int) -> str:
    s = to_declarative_sentence(snippet)
    if not s:
        return ""
    # Keep full snippet text; do not truncate.
    return s


def merge_text_list(parts: List[str], sep: str = "\n") -> str:
    out: List[str] = []
    seen: Set[str] = set()
    for x in parts:
        s = str(x or "").strip()
        if not s:
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return sep.join(out)


def merge_related_caption(value: Any) -> str:
    if isinstance(value, list):
        return merge_text_list([to_declarative_sentence(x) for x in value if isinstance(x, str)], sep="\n")
    return to_declarative_sentence(str(value or ""))


def normalize_related_groups(value: Any) -> List[List[Dict[str, Any]]]:
    # 统一成“按片段分组”的结构：List[List[Dict]]
    if not isinstance(value, list):
        return []
    if len(value) <= 0:
        return []
    if all(isinstance(x, dict) for x in value):
        return [[dict(x) for x in value if isinstance(x, dict)]]
    out: List[List[Dict[str, Any]]] = []
    for group in value:
        if isinstance(group, list):
            one_group = [dict(x) for x in group if isinstance(x, dict)]
            if one_group:
                out.append(one_group)
    return out


def has_nonempty_related_groups(value: Any) -> bool:
    groups = normalize_related_groups(value)
    return any(len(g) > 0 for g in groups)


def compress_caption_heuristic(description: str, related_caption: str, max_chars: int = 80) -> str:
    desc = to_declarative_sentence(description)
    cap = to_declarative_sentence(related_caption)
    cap_sents = split_sentences(cap)
    lead = cap_sents[0] if cap_sents else cap
    text = "；".join([x for x in [desc, lead] if x])
    if not text:
        text = cap[:max_chars] if cap else desc
    return sanitize_snippet_sentence(text, max_chars=max_chars)


def build_llm_prompt_for_summary(
    description: str,
    related_caption: str,
    question_summary: str,
    max_chars: int,
) -> str:
    return f"""
你是剧情题证据凝练助手。请将下面证据片段压缩成一句中文，供“片段多选题”使用。

要求：
1) 输出仅一行文本，不要加序号、解释、引号。
2) 保留关键人物、关键行为、关键结论，尽量不丢失事实。
3) 长度控制在45-75字，可适当长句，但避免冗余。
4) 避免照抄原文，允许改写。
5) 输出长度不能超过{max_chars}个字符（硬约束）。

证据说明(description)：{description}
片段描述(related_caption)：{related_caption}
""".strip()


def build_llm_prompt_for_summary_and_judge(
    description: str,
    related_caption: str,
    question_summary: str,
    is_question_evidence: bool,
    max_chars: int,
) -> str:
    label_text = "true" if is_question_evidence else "false"
    return f"""
你是剧情题证据凝练与判定助手。请基于输入生成一个 JSON 对象，格式如下：
{{
  "snippet": "一句凝练后的片段描述",
  "is_question_evidence": {label_text},
  "question_relevance_basis": "给出为什么是/否该问题证据的依据"
}}

要求：
1) 只能输出 JSON，不要输出任何解释文字。
2) is_question_evidence 必须严格等于 {label_text}，不要改动。
3) snippet 必须是中性陈述句，45-75字，禁止评判口吻；只能基于description和related_caption，不要引入新事实。
4) snippet 禁止出现泄露标签的词：如“因此/所以/但是/然而/并非/不是/无法/不足以/不能/可见/说明/表明/证据/本题/该题/正确/错误”。
5) 即使 is_question_evidence=false，snippet 也要写得像“看起来合理的证据句”，不能明显暴露为干扰项。
6) question_relevance_basis 需要明确说明为什么（是/否）支持问题“{question_summary}”。

问题：{question_summary}
已知标签(is_question_evidence)：{label_text}
证据说明(description)：{description}
片段描述(related_caption)：{related_caption}
""".strip()


def parse_summary_and_judge(text: str) -> Optional[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    candidate = raw
    l = candidate.find("{")
    r = candidate.rfind("}")
    if l != -1 and r != -1 and r >= l:
        candidate = candidate[l : r + 1]
    try:
        data = json.loads(candidate)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    snippet = str(data.get("snippet", "")).strip()
    if not snippet:
        return None
    return {
        "snippet": snippet,
        "is_question_evidence": bool(data.get("is_question_evidence", False)),
        "question_relevance_basis": str(data.get("question_relevance_basis", "")).strip(),
    }


def is_leaky_snippet(snippet: str) -> bool:
    s = str(snippet or "").strip()
    if not s:
        return True
    leak_terms = [
        "因此",
        "所以",
        "但是",
        "然而",
        "并非",
        "不是",
        "无法",
        "不足以",
        "不能",
        "可见",
        "说明",
        "表明",
        "证据",
        "本题",
        "该题",
        "正确",
        "错误",
    ]
    return any(t in s for t in leak_terms)


def build_llm_prompt_for_counterfactual(
    base_summary: str,
    question_summary: str,
    max_chars: int,
) -> str:
    return f"""
你要生成一个“高迷惑性错误证据句”作为干扰项。

给定真实证据句，请只改动一个不起眼但事实性的点（人物角色/时间先后/地点/数量/动作结果之一），其余尽量保持不变。

必须只输出 JSON：
{{
  "snippet": "改写后的高迷惑性错误证据句",
  "question_relevance_basis": "明确指出该句被改错的事实点，以及它与真实证据的关键冲突"
}}

要求：
1) 只能输出 JSON，不要解释，不要代码块。
2) snippet 风格自然，长度与原句接近，错误要隐蔽但可被仔细核对识别。
3) snippet 长度必须 <= {max_chars} 个字符。
4) snippet 不要使用“并非/不是/错误”等显式提示词。
4) question_relevance_basis 要直接写“改错点”，避免模板化表述（例如“虽包含...但不足以...因此为否”）。
5) question_relevance_basis 需要点名冲突事实（人物/时间/数量/结果中的具体一项）。

问题：{question_summary}
真实证据句：{base_summary}
""".strip()


def build_llm_prompt_for_support_score(
    question_summary: str,
    question_type: List[str],
    candidate_description: str,
    candidate_caption: str,
) -> str:
    return f"""
你是剧情证据判定器。请判断“候选片段”对“问题”的支持强度，并输出 JSON：
{{"support_score": 0到1之间的小数}}

定义：
- 1.0 = 候选片段可以独立且直接回答问题核心
- 0.0 = 候选片段与问题核心无关

要求：
1) 只输出 JSON，不要解释。
2) 如果片段只涉及背景或同场景但不支撑核心结论，分数应低（建议 < 0.35）。

问题：{question_summary}
题型：{", ".join(question_type)}
候选description：{candidate_description}
候选related_caption：{candidate_caption}
""".strip()


def parse_support_score(text: str) -> Optional[float]:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
        score = float(data.get("support_score"))
        return max(0.0, min(1.0, score))
    except Exception:
        pass
    m = re.search(r"([01](?:\.\d+)?)", raw)
    if not m:
        return None
    try:
        score = float(m.group(1))
    except Exception:
        return None
    return max(0.0, min(1.0, score))


def estimate_support_score_heuristic(
    score_q: float,
    score_g: float,
    score_type: float,
) -> float:
    score = 0.55 * score_q + 0.35 * score_g + 0.10 * (1.0 if score_type > 0 else 0.0)
    return max(0.0, min(1.0, score))


def estimate_support_score(
    question_summary: str,
    question_type: List[str],
    candidate_description: str,
    candidate_caption: str,
    heuristic_score: float,
    enable_llm_judge: bool,
    llm_client: Optional[OpenAI],
    llm_model: str,
) -> float:
    if (not enable_llm_judge) or (llm_client is None):
        return heuristic_score
    prompt = build_llm_prompt_for_support_score(
        question_summary=question_summary,
        question_type=question_type,
        candidate_description=candidate_description,
        candidate_caption=candidate_caption,
    )
    out = call_llm(llm_client, llm_model, prompt)
    parsed = parse_support_score(out)
    if parsed is None:
        return heuristic_score
    return parsed


def perturb_text_rule_based(text: str, fallback_name: Optional[str] = None) -> str:
    s = str(text or "").strip()
    if not s:
        return s

    replacements = [
        ("同意", "反对"),
        ("反对", "同意"),
        ("支持", "质疑"),
        ("成功", "受挫"),
        ("缓和", "升级"),
        ("答应", "拒绝"),
        ("离开", "留下"),
        ("留下", "离开"),
        ("先", "后"),
        ("后来", "起初"),
        ("两条", "三条"),
        ("三条", "两条"),
    ]
    for a, b in replacements:
        if a in s:
            return s.replace(a, b, 1)

    num_map = {"一": "二", "二": "三", "三": "二", "1": "2", "2": "3", "3": "2"}
    for a, b in num_map.items():
        if a in s:
            return s.replace(a, b, 1)

    if fallback_name:
        name_match = re.search(r"[\u4e00-\u9fff]{2,4}", s)
        if name_match:
            src = name_match.group(0)
            if src != fallback_name:
                return s.replace(src, fallback_name, 1)

    return s + "，但最终结果与原情节存在细微偏差"


@dataclass
class EvidenceItem:
    global_id: str
    question_index: int
    question_summary: str
    question_type: List[str]
    answer_key: str
    reason_id: str
    description: str
    related_caption: List[str]
    related_dramaqa_qa: List[List[Dict[str, Any]]]
    time_span: List[str]
    parsed_time: Optional[Tuple[int, float, float]]
    source_file_name: str

    @property
    def related_caption_text(self) -> str:
        return merge_related_caption(self.related_caption)

    @property
    def raw_text(self) -> str:
        return "\n".join(
            [
                self.question_summary,
                self.description,
                self.related_caption_text,
            ]
        )


WORKER_CTX: Dict[str, Any] = {}
WORKER_LLM_CLIENT: Optional[OpenAI] = None


def init_worker(ctx: Dict[str, Any]) -> None:
    global WORKER_CTX, WORKER_LLM_CLIENT
    WORKER_CTX = ctx
    WORKER_LLM_CLIENT = None


def get_worker_llm_client() -> Optional[OpenAI]:
    global WORKER_LLM_CLIENT
    if not bool(WORKER_CTX.get("need_llm", False)):
        return None
    if WORKER_LLM_CLIENT is None:
        WORKER_LLM_CLIENT = init_openai_client(
            api_key=str(WORKER_CTX.get("api_key", "")),
            base_url=str(WORKER_CTX.get("base_url", "https://api.vectorengine.ai/v1")),
        )
    return WORKER_LLM_CLIENT


def flatten_evidence(data: List[Dict[str, Any]]) -> Tuple[List[EvidenceItem], Dict[int, List[EvidenceItem]]]:
    all_items: List[EvidenceItem] = []
    by_question: Dict[int, List[EvidenceItem]] = {}
    for q_idx, qa_item in enumerate(data):
        q_summary = str(qa_item.get("question_summary", "")).strip()
        q_type = qa_item.get("question_type", [])
        q_type_l = [str(x).strip() for x in q_type] if isinstance(q_type, list) else []
        file_name = str(qa_item.get("file_name", "")).strip()
        trace_map = qa_item.get("answer_for_question_selection_trace", {})
        if not isinstance(trace_map, dict):
            continue
        one_q_items: List[EvidenceItem] = []
        for answer_key, reason_map in trace_map.items():
            if not isinstance(reason_map, dict):
                continue
            answer_key_s = str(answer_key).strip()
            reason_ids: List[str] = []
            descriptions: List[str] = []
            captions: List[str] = []
            time_spans: List[str] = []
            parsed_times: List[Tuple[int, float, float]] = []
            related_groups: List[List[Dict[str, Any]]] = []

            # 同一 answer_key 下可能有多个片段（多个 reason_id），这里合并成一个 gold。
            for rid_key, reason_info in reason_map.items():
                if not isinstance(reason_info, dict):
                    continue
                reason_id = str(reason_info.get("reason_id", rid_key)).strip()
                if reason_id and reason_id not in reason_ids:
                    reason_ids.append(reason_id)

                description = str(reason_info.get("description", "")).strip()
                if description and description not in descriptions:
                    descriptions.append(description)

                related_caption = str(reason_info.get("related_caption", "")).strip()
                captions.append(related_caption)

                related_dramaqa_qa_raw = reason_info.get("related_dramaqa_qa", [])
                one_group: List[Dict[str, Any]] = []
                one_group_seen: Set[str] = set()
                if isinstance(related_dramaqa_qa_raw, list):
                    for qa_ref in related_dramaqa_qa_raw:
                        if not isinstance(qa_ref, dict):
                            continue
                        try:
                            dedup_key = json.dumps(qa_ref, ensure_ascii=False, sort_keys=True)
                        except Exception:
                            dedup_key = str(qa_ref)
                        if dedup_key in one_group_seen:
                            continue
                        one_group_seen.add(dedup_key)
                        one_group.append(dict(qa_ref))
                related_groups.append(one_group)

                time_span = str(reason_info.get("time_span", "")).strip()
                if time_span and time_span not in time_spans:
                    time_spans.append(time_span)
                    parsed = parse_time_span(time_span)
                    if parsed is not None:
                        parsed_times.append(parsed)

            if len(reason_ids) <= 0:
                continue

            merged_reason_id = "|".join(reason_ids)
            merged_description = "；".join([to_declarative_sentence(x) for x in descriptions if to_declarative_sentence(x)])
            merged_captions = [str(x or "").strip() for x in captions]
            merged_time_span = time_spans
            merged_parsed_time = parsed_times[0] if parsed_times else None

            global_id = f"q{q_idx}::a{answer_key_s}::r{merged_reason_id}"
            item = EvidenceItem(
                global_id=global_id,
                question_index=q_idx,
                question_summary=q_summary,
                question_type=q_type_l,
                answer_key=answer_key_s,
                reason_id=merged_reason_id,
                description=merged_description,
                related_caption=merged_captions,
                related_dramaqa_qa=related_groups,
                time_span=merged_time_span,
                parsed_time=merged_parsed_time,
                source_file_name=file_name,
            )
            one_q_items.append(item)
            all_items.append(item)
        if one_q_items:
            by_question[q_idx] = one_q_items
    return all_items, by_question


def choose_distractors(
    target_item: Dict[str, Any],
    target_gold: List[EvidenceItem],
    candidate_pool: List[EvidenceItem],
    need_count: int,
    rng: random.Random,
    exclude_adjacent_seconds: float,
    min_support_score_for_distractor: float,
    max_support_score_for_distractor: float,
    enable_llm_judge: bool,
    llm_client: Optional[OpenAI],
    llm_judge_model: str,
    llm_judge_top_k: int,
) -> List[Tuple[EvidenceItem, float]]:
    if need_count <= 0:
        return []
    # 用问题文本、金证据文本、题型与时间距离综合打分，挑选“像但不真”的干扰项。
    target_q_tokens = extract_tokens(str(target_item.get("question_summary", "")))
    target_type = {str(x).strip() for x in (target_item.get("question_type", []) or [])}
    target_q_type_l = [str(x).strip() for x in (target_item.get("question_type", []) or [])]
    gold_tokens: Set[str] = set()
    gold_time_list = [x.parsed_time for x in target_gold if x.parsed_time is not None]
    for g in target_gold:
        gold_tokens |= extract_tokens(g.description + " " + g.related_caption_text)

    scored: List[Tuple[float, float, float, EvidenceItem]] = []
    for cand in candidate_pool:
        if is_time_conflict_or_adjacent(
            cand_time=cand.parsed_time,
            gold_times=gold_time_list,
            exclude_adjacent_seconds=exclude_adjacent_seconds,
        ):
            continue
        cand_tokens = extract_tokens(cand.raw_text)
        score_q = jaccard(target_q_tokens, cand_tokens)
        score_g = jaccard(gold_tokens, cand_tokens)
        score_type = 0.2 if target_type & set(cand.question_type) else 0.0
        score_time = 0.0
        if cand.parsed_time is not None and gold_time_list:
            ep_c, c_start, _ = cand.parsed_time
            best = 0.0
            for g_time in gold_time_list:
                if g_time is None:
                    continue
                ep_g, g_start, _ = g_time
                if ep_c != ep_g:
                    continue
                delta = abs(c_start - g_start)
                best = max(best, max(0.0, 1.0 - delta / 300.0))
            score_time = 0.15 * best
        final_score = 0.55 * score_q + 0.25 * score_g + score_type + score_time
        support_score = estimate_support_score_heuristic(score_q=score_q, score_g=score_g, score_type=score_type)
        jitter = rng.random() * 1e-5
        scored.append((final_score, support_score, jitter, cand))

    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3].global_id))
    if enable_llm_judge and llm_client is not None and scored:
        top_k = max(1, min(llm_judge_top_k, len(scored)))
        rescored: List[Tuple[float, float, float, EvidenceItem]] = []
        for i, (final_score, support_score, jitter, cand) in enumerate(scored):
            if i < top_k:
                support_score = estimate_support_score(
                    question_summary=str(target_item.get("question_summary", "")),
                    question_type=target_q_type_l,
                    candidate_description=cand.description,
                    candidate_caption=cand.related_caption_text,
                    heuristic_score=support_score,
                    enable_llm_judge=True,
                    llm_client=llm_client,
                    llm_model=llm_judge_model,
                )
            rescored.append((final_score, support_score, jitter, cand))
        scored = rescored

    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3].global_id))
    out: List[Tuple[EvidenceItem, float]] = []
    per_source_question: Dict[int, int] = {}

    hard_candidates: List[Tuple[float, float, float, EvidenceItem]] = []
    weak_candidates: List[Tuple[float, float, float, EvidenceItem]] = []
    min_support = max(0.0, min(1.0, float(min_support_score_for_distractor)))
    max_support = max(0.0, min(1.0, float(max_support_score_for_distractor)))
    if min_support > max_support:
        min_support = max_support
    for sc, support_score, jitter, cand in scored:
        if support_score > max_support:
            continue
        if support_score >= min_support:
            hard_candidates.append((sc, support_score, jitter, cand))
        else:
            weak_candidates.append((sc, support_score, jitter, cand))

    # 优先取接近阈值上沿的“高迷惑负样本”，再用弱负样本补齐数量。
    hard_candidates.sort(key=lambda x: (-x[1], -x[0], -x[2], x[3].global_id))
    weak_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3].global_id))

    for bucket in (hard_candidates, weak_candidates):
        for sc, _, _, cand in bucket:
            q_cnt = per_source_question.get(cand.question_index, 0)
            if q_cnt >= 2:
                continue
            out.append((cand, sc))
            per_source_question[cand.question_index] = q_cnt + 1
            if len(out) >= need_count:
                return out
    return out


def summarize_evidence(
    item: EvidenceItem,
    question_summary: str,
    llm_client: Optional[OpenAI],
    llm_model: str,
    use_llm: bool,
    max_chars: int,
) -> str:
    related_caption_text = item.related_caption_text
    heuristic = compress_caption_heuristic(item.description, related_caption_text, max_chars=max_chars)
    if not use_llm or llm_client is None:
        return heuristic
    prompt = build_llm_prompt_for_summary(
        description=item.description,
        related_caption=related_caption_text,
        question_summary=question_summary,
        max_chars=max_chars,
    )
    out = call_llm(llm_client, llm_model, prompt)
    out_clean = normalize_text_whitespace(out, remove_all_for_cjk=True)
    if (not out_clean) or out_clean.startswith("Error Code"):
        return heuristic
    cleaned = sanitize_snippet_sentence(out_clean, max_chars=max_chars)
    return cleaned or heuristic


def summarize_and_judge_evidence(
    item: EvidenceItem,
    question_summary: str,
    llm_client: Optional[OpenAI],
    llm_model: str,
    use_llm: bool,
    max_chars: int,
    default_is_evidence: bool,
) -> Dict[str, Any]:
    snippet = summarize_evidence(
        item=item,
        question_summary=question_summary,
        llm_client=llm_client,
        llm_model=llm_model,
        use_llm=use_llm,
        max_chars=max_chars,
    )
    is_question_evidence = default_is_evidence
    basis = build_option_relevance_basis(
        question_summary=question_summary,
        description=item.description,
        related_caption=item.related_caption_text,
        is_question_evidence=default_is_evidence,
    )
    if use_llm and llm_client is not None:
        prompt = build_llm_prompt_for_summary_and_judge(
            description=item.description,
            related_caption=item.related_caption_text,
            question_summary=question_summary,
            is_question_evidence=default_is_evidence,
            max_chars=max_chars,
        )
        out = call_llm(llm_client, llm_model, prompt)
        parsed = parse_summary_and_judge(out)
        if parsed is not None:
            parsed_snippet = sanitize_snippet_sentence(str(parsed.get("snippet", snippet)), max_chars=max_chars)
            # 是否证据由上游已知标签决定，不让模型反向改写。
            is_question_evidence = default_is_evidence
            if parsed_snippet and (not is_leaky_snippet(parsed_snippet)):
                snippet = parsed_snippet
            basis = str(parsed.get("question_relevance_basis", basis)).strip() or basis
    return {
        "snippet": snippet,
        "is_question_evidence": is_question_evidence,
        "question_relevance_basis": basis,
    }


def build_option_relevance_basis(
    question_summary: str,
    description: str,
    related_caption: str,
    is_question_evidence: bool,
) -> str:
    desc_lead = split_sentences(description)
    cap_lead = split_sentences(related_caption)
    desc_text = desc_lead[0] if desc_lead else str(description or "").strip()
    cap_text = cap_lead[0] if cap_lead else str(related_caption or "").strip()
    desc_text = shorten_text(desc_text, max_chars=70)
    cap_text = shorten_text(cap_text, max_chars=70)
    if is_question_evidence:
        return (
            f"依据：description提到“{desc_text}”，且related_caption呈现“{cap_text}”，"
            f"能直接支撑问题“{question_summary}”所需的核心信息。"
        )
    return (
        f"依据：该片段虽包含“{desc_text} / {cap_text}”等相近信息，"
        f"但不足以直接回答问题“{question_summary}”的核心要求，因此判为否。"
    )


def _clean_reason_fragment(text: str, max_chars: int = 28) -> str:
    s = re.sub(r"\s+", "", str(text or "")).strip("，。；;：:!！?？")
    if not s:
        return "片段中的关键信息"
    s = split_sentences(s)[0] if split_sentences(s) else s
    return shorten_text(s, max_chars=max_chars)


def build_llm_prompt_for_correct_reason(
    question_summary: str,
    snippet: str,
    description: str,
) -> str:
    return f"""
你是剧情题“证据理由”出题助手。请只生成“正确理由”1条，用于回答：
“为什么这个 snippet 能作为 question_summary 的佐证？”

必须输出 JSON：
{{
  "correct_reason": "..."
}}

硬性要求：
1) 只能输出 JSON，不要解释，不要代码块。
2) correct_reason 必须基于 description 的关键事实，明确指出 snippet 中哪条关键信息直接支撑问题核心。
3) 22-60 字，自然流畅，不要泛泛复述剧情。
4) 不要出现“正确/错误/干扰项/证据标签”等泄露词。

question_summary：{question_summary}
snippet：{snippet}
证据说明(description)：{description}
""".strip()


def build_llm_prompt_for_wrong_reasons(
    question_summary: str,
    snippet: str,
    wrong_count: int,
    avoid_reason: str = "",
) -> str:
    avoid_text = re.sub(r"\s+", "", str(avoid_reason or "")).strip()
    avoid_block = f"\n需要避开的正确理由：{avoid_text}\n" if avoid_text else "\n"
    return f"""
你是剧情题“证据理由”出题助手。请只生成“错误但高迷惑”的理由选项，用于追问：
“为什么这个 snippet 能作为 question_summary 的佐证？”

必须输出 JSON：
{{
  "wrong_reasons": [
    {{
      "text": "错误理由1",
      "why_not_reference": "说明为什么它并不是可采信的参照依据，而是编造/误导性论证"
    }},
    {{
      "text": "错误理由2",
      "why_not_reference": "说明为什么它并不是可采信的参照依据，而是编造/误导性论证"
    }}
  ]
}}

硬性要求：
1) 只能输出 JSON，不要解释，不要代码块。
2) wrong_reasons 必须至少包含 {wrong_count} 条，去重后保留前 {wrong_count} 条。
3) 每条都要“看起来有道理”，但本质都不能直接支撑问题核心。
4) 各条尽量覆盖不同错误方式，优先覆盖以下手法：
   - 抓 snippet 的非关键信息/背景信息，伪装成核心证据；
   - 因果颠倒（把结果当原因或把前因后果倒置）；
   - 混淆事件主体/人物关系/行为发出者；
   - 轻微改写关键事实（时间、动作结果、数量、立场）导致结论失真。
5) 不要出现“正确/错误/干扰项/证据标签”等泄露词。
6) 每条 22-60 字，语气自然，尽量互不重复。
7) 只写“为什么 snippet 能佐证 question_summary”的论证，不要泛泛讲剧情。
8) 生成内容必须避开给定正确理由，不得与其同义改写、复述同一关键支撑链路。
9) why_not_reference 必须明确指出该条的致命问题（如：使用非关键细节、因果倒置、主体混淆、关键事实被改写），并解释它为何不是参照依据而是“编出来的合理化说法”。
10) why_not_reference 仅用于标注数据质量，不要在 text 中泄露“这是错项”。

question_summary：{question_summary}
snippet：{snippet}
{avoid_block}
""".strip()


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    candidate = raw
    l = candidate.find("{")
    r = candidate.rfind("}")
    if l != -1 and r != -1 and r >= l:
        candidate = candidate[l : r + 1]
    try:
        data = json.loads(candidate)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def parse_correct_reason(text: str) -> Optional[str]:
    data = _extract_json_object(text)
    if data is None:
        return None
    reason = normalize_text_whitespace(
        str(data.get("correct_reason", "")),
        remove_all_for_cjk=False,
    )
    if not reason:
        return None
    return reason


def parse_wrong_reasons(text: str, need_count: int) -> Optional[List[Dict[str, str]]]:
    data = _extract_json_object(text)
    if data is None:
        return None
    raw_reasons = data.get("wrong_reasons")
    if not isinstance(raw_reasons, list):
        return None

    normalized: List[Dict[str, str]] = []
    seen_text: Set[str] = set()
    for x in raw_reasons:
        text_i = ""
        why_not_reference = ""
        if isinstance(x, dict):
            text_i = normalize_text_whitespace(
                str(x.get("text", "")),
                remove_all_for_cjk=False,
            )
            why_not_reference = str(x.get("why_not_reference", "")).strip()
        else:
            # 兼容旧格式：wrong_reasons 为字符串数组
            text_i = normalize_text_whitespace(
                str(x),
                remove_all_for_cjk=False,
            )
            why_not_reference = "未提供错因说明（兼容旧输出格式）。"
        if not text_i:
            continue
        if text_i in seen_text:
            continue
        seen_text.add(text_i)
        if not why_not_reference:
            why_not_reference = "该理由与问题核心支撑链路不匹配，属于误导性论证。"
        normalized.append({"text": text_i, "why_not_reference": why_not_reference})
    if len(normalized) < need_count:
        return None
    normalized = normalized[:need_count]
    return normalized


def _fallback_why_followup_mcq(
    question_summary: str,
    snippet: str,
    description: str,
    related_caption: str,
    is_question_evidence: bool,
    rng: random.Random,
) -> Dict[str, Any]:
    q = f"为什么这个片段可以作为回答“{question_summary}”的佐证？"
    snippet_key = _clean_reason_fragment(snippet, max_chars=26)
    desc_key = _clean_reason_fragment(description, max_chars=26)
    cap_key = _clean_reason_fragment(related_caption, max_chars=26)

    if is_question_evidence:
        correct = (
            f"片段明确呈现“{desc_key}”这一关键事实，且与问题核心直接对应，"
            "可以单独支撑判断。"
        )
        distractors = [
            (
                f"它主要补充了“{cap_key}”这类背景氛围信息，"
                "因此可直接替代问题所需的核心结论。"
            ),
            (
                f"片段出现了与问题同场景的人物与事件（如“{snippet_key}”），"
                "所以无论细节是否一致都能作为充分佐证。"
            ),
            (
                "只要片段时间位置接近相关情节，就可以默认其必然支持问题结论，"
                "无需核对关键动作与结果。"
            ),
        ]
        reasons = [correct] + distractors
        rng.shuffle(reasons)
        options = [{"option_id": f"R{i + 1}", "text": x} for i, x in enumerate(reasons)]
        gold_reason_ids = [op["option_id"] for op in options if op["text"] == correct]
        return {
            "question": q,
            "options": options,
            "gold_reason_ids": gold_reason_ids,
            "has_correct_option": True,
        }

    # 非 gold：4 个都“看起来合理但实际不成立”，不设置正确项。
    wrong_reasons = [
        (
            f"片段提到“{snippet_key}”等相似表述，"
            "与问题话题接近，因此可视为核心证据。"
        ),
        (
            f"相关描述包含“{cap_key}”这一细节，"
            "说明它已经完整回答了问题关注的关键因果。"
        ),
        (
            "该片段与问题发生在相近时间段，"
            "即使缺少关键行为结果，也足以作为直接佐证。"
        ),
        (
            f"出现了“{desc_key}”这类要素，"
            "可据此默认其与问题结论具有一一对应关系。"
        ),
    ]
    rng.shuffle(wrong_reasons)
    options = [{"option_id": f"R{i + 1}", "text": x} for i, x in enumerate(wrong_reasons)]
    return {
        "question": q,
        "options": options,
        "gold_reason_ids": [],
        "has_correct_option": False,
    }


def build_why_followup_mcq(
    question_summary: str,
    snippet: str,
    description: str,
    related_caption: str,
    is_question_evidence: bool,
    rng: random.Random,
    llm_client: Optional[OpenAI],
    llm_model: str,
    use_llm: bool,
) -> Dict[str, Any]:
    q = f"为什么这个片段可以作为回答“{question_summary}”的佐证？"
    if use_llm and llm_client is not None:
        if is_question_evidence:
            correct_prompt = build_llm_prompt_for_correct_reason(
                question_summary=question_summary,
                snippet=snippet,
                description=description,
            )
            correct_out = call_llm(llm_client, llm_model, correct_prompt)
            correct_reason = parse_correct_reason(correct_out)
            if correct_reason:
                wrong_prompt = build_llm_prompt_for_wrong_reasons(
                    question_summary=question_summary,
                    snippet=snippet,
                    wrong_count=3,
                    avoid_reason=correct_reason,
                )
                wrong_out = call_llm(llm_client, llm_model, wrong_prompt)
                wrong_reasons = parse_wrong_reasons(text=wrong_out, need_count=3)
                if wrong_reasons is not None:
                    wrong_reason_map = {x["text"]: x.get("why_not_reference", "") for x in wrong_reasons}
                    texts = [correct_reason] + [x["text"] for x in wrong_reasons]
                    if len(set(texts)) == 4:
                        rng.shuffle(texts)
                        opts = []
                        for i, x in enumerate(texts):
                            opt: Dict[str, Any] = {"option_id": f"R{i + 1}", "text": x}
                            if x in wrong_reason_map:
                                opt["why_not_reference"] = wrong_reason_map[x]
                            opts.append(opt)
                        gold_ids = [op["option_id"] for op in opts if op["text"] == correct_reason]
                        if len(gold_ids) == 1:
                            return {
                                "question": q,
                                "options": opts,
                                "gold_reason_ids": gold_ids,
                                "has_correct_option": True,
                            }
        else:
            wrong_prompt = build_llm_prompt_for_wrong_reasons(
                question_summary=question_summary,
                snippet=snippet,
                wrong_count=4,
            )
            wrong_out = call_llm(llm_client, llm_model, wrong_prompt)
            wrong_reasons = parse_wrong_reasons(text=wrong_out, need_count=4)
            if wrong_reasons is not None:
                wrong_reason_map = {x["text"]: x.get("why_not_reference", "") for x in wrong_reasons}
                texts = [x["text"] for x in wrong_reasons[:4]]
                if len(set(texts)) == 4:
                    rng.shuffle(texts)
                    opts = [
                        {
                            "option_id": f"R{i + 1}",
                            "text": x,
                            "why_not_reference": wrong_reason_map.get(x, ""),
                        }
                        for i, x in enumerate(texts)
                    ]
                    return {
                        "question": q,
                        "options": opts,
                        "gold_reason_ids": [],
                        "has_correct_option": False,
                    }
    return _fallback_why_followup_mcq(
        question_summary=question_summary,
        snippet=snippet,
        description=description,
        related_caption=related_caption,
        is_question_evidence=is_question_evidence,
        rng=rng,
    )


def build_counterfactual_option(
    base_summary: str,
    question_summary: str,
    llm_client: Optional[OpenAI],
    llm_model: str,
    use_llm: bool,
    fallback_name: Optional[str],
    max_chars: int,
) -> Dict[str, str]:
    def _fallback_counterfactual_basis(base_text: str, cf_text: str) -> str:
        base_key = _clean_reason_fragment(base_text, max_chars=36)
        cf_key = _clean_reason_fragment(cf_text, max_chars=36)
        return (
            f"该片段把关键事实由“{base_key}”改写成“{cf_key}”，"
            f"与问题“{question_summary}”所依赖的原始事实不一致。"
        )

    fallback_snippet = sanitize_snippet_sentence(
        perturb_text_rule_based(base_summary, fallback_name=fallback_name),
        max_chars=max_chars,
    )
    fallback_basis = _fallback_counterfactual_basis(base_summary, fallback_snippet)

    if use_llm and llm_client is not None:
        prompt = build_llm_prompt_for_counterfactual(
            base_summary=base_summary,
            question_summary=question_summary,
            max_chars=max_chars,
        )
        out = call_llm(llm_client, llm_model, prompt)
        parsed = _extract_json_object(out)
        if isinstance(parsed, dict):
            parsed_snippet = normalize_text_whitespace(
                str(parsed.get("snippet", "")),
                remove_all_for_cjk=True,
            )
            parsed_basis = str(parsed.get("question_relevance_basis", "")).strip()
            if parsed_snippet and (not parsed_snippet.startswith("Error Code")):
                final_snippet = sanitize_snippet_sentence(parsed_snippet, max_chars=max_chars)
                final_basis = parsed_basis or _fallback_counterfactual_basis(base_summary, final_snippet)
                return {
                    "snippet": final_snippet,
                    "question_relevance_basis": final_basis,
                }

        # 兼容旧模型输出：若未按 JSON 输出，仍将整行作为 snippet，并自动补充“改错点依据”。
        out_clean = normalize_text_whitespace(out, remove_all_for_cjk=True)
        if out_clean and (not out_clean.startswith("Error Code")):
            final_snippet = sanitize_snippet_sentence(out_clean, max_chars=max_chars)
            return {
                "snippet": final_snippet,
                "question_relevance_basis": _fallback_counterfactual_basis(base_summary, final_snippet),
            }

    return {
        "snippet": fallback_snippet,
        "question_relevance_basis": fallback_basis,
    }


def deduplicate_options(options: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for op in options:
        key = re.sub(r"\s+", "", str(op.get("snippet", "")))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(op)
    return out


def process_one_question_worker(q_idx: int) -> Dict[str, Any]:
    data = WORKER_CTX["data"]
    by_question: Dict[int, List[EvidenceItem]] = WORKER_CTX["by_question"]
    all_evidence: List[EvidenceItem] = WORKER_CTX["all_evidence"]
    all_names: List[str] = WORKER_CTX["all_names"]

    qa_item = data[q_idx]
    gold_evidence = by_question.get(q_idx, [])
    if not gold_evidence:
        return {"status": "skipped", "q_idx": q_idx, "gold_used": 0}

    max_gold_keep = int(WORKER_CTX["max_gold_keep"])
    gold_evidence = gold_evidence[: max(1, max_gold_keep)]
    gold_used = len(gold_evidence)

    gold_global_ids = {x.global_id for x in gold_evidence}
    pool = [x for x in all_evidence if x.global_id not in gold_global_ids and x.question_index != q_idx]

    options: List[Dict[str, Any]] = []
    q_summary = str(qa_item.get("question_summary", ""))
    llm_client = get_worker_llm_client()

    local_rng = random.Random(int(WORKER_CTX["seed"]) + q_idx * 7919)
    for ev in gold_evidence:
        judged = summarize_and_judge_evidence(
            item=ev,
            question_summary=q_summary,
            llm_client=llm_client,
            llm_model=str(WORKER_CTX["llm_model"]),
            use_llm=bool(WORKER_CTX["use_llm_summarize"]),
            max_chars=int(WORKER_CTX["snippet_max_chars"]),
            default_is_evidence=True,
        )
        options.append(
            {
                "snippet": judged["snippet"],
                "description": ev.description,
                "related_caption": ev.related_caption,
                "related_dramaqa_qa": ev.related_dramaqa_qa,
                "is_question_evidence": bool(judged["is_question_evidence"]),
                "question_relevance_basis": judged["question_relevance_basis"],
                "is_gold": True,
                "distractor_type": "gold",
                "source": {
                    "question_index": ev.question_index,
                    "answer_key": ev.answer_key,
                    "reason_id": ev.reason_id,
                    "time_span": ev.time_span,
                    "file_name": ev.source_file_name,
                },
            }
        )

    fallback_name = all_names[local_rng.randrange(len(all_names))] if all_names else None
    for i in range(max(0, int(WORKER_CTX["max_counterfactual"]))):
        if len(options) >= int(WORKER_CTX["options_per_question"]):
            break
        if i >= len(gold_evidence):
            break
        base = options[i]["snippet"]
        cf = build_counterfactual_option(
            base_summary=base,
            question_summary=q_summary,
            llm_client=llm_client,
            llm_model=str(WORKER_CTX["llm_model"]),
            use_llm=bool(WORKER_CTX["use_llm_counterfactual"]),
            fallback_name=fallback_name,
            max_chars=int(WORKER_CTX["snippet_max_chars"]),
        )
        options.append(
            {
                "snippet": cf["snippet"],
                "description": gold_evidence[i].description if i < len(gold_evidence) else "",
                "related_caption": gold_evidence[i].related_caption if i < len(gold_evidence) else [],
                "related_dramaqa_qa": gold_evidence[i].related_dramaqa_qa if i < len(gold_evidence) else [],
                "is_question_evidence": False,
                "question_relevance_basis": cf["question_relevance_basis"],
                "is_gold": False,
                "distractor_type": "counterfactual_from_gold",
                "source": {"question_index": q_idx, "reason_id": "counterfactual"},
            }
        )

    need = max(0, int(WORKER_CTX["options_per_question"]) - len(options))
    distractors = choose_distractors(
        target_item=qa_item,
        target_gold=gold_evidence,
        candidate_pool=pool,
        need_count=need,
        rng=local_rng,
        exclude_adjacent_seconds=float(WORKER_CTX["exclude_adjacent_seconds"]),
        min_support_score_for_distractor=float(WORKER_CTX["min_support_score_for_distractor"]),
        max_support_score_for_distractor=float(WORKER_CTX["max_support_score_for_distractor"]),
        enable_llm_judge=bool(WORKER_CTX["enable_llm_judge"]),
        llm_client=llm_client,
        llm_judge_model=str(WORKER_CTX["llm_judge_model"]),
        llm_judge_top_k=int(WORKER_CTX["llm_judge_top_k"]),
    )
    for ev, sim_score in distractors:
        judged = summarize_and_judge_evidence(
            item=ev,
            question_summary=q_summary,
            llm_client=llm_client,
            llm_model=str(WORKER_CTX["llm_model"]),
            use_llm=bool(WORKER_CTX["use_llm_summarize"]),
            max_chars=int(WORKER_CTX["snippet_max_chars"]),
            default_is_evidence=False,
        )
        options.append(
            {
                "snippet": judged["snippet"],
                "description": ev.description,
                "related_caption": ev.related_caption,
                "related_dramaqa_qa": ev.related_dramaqa_qa,
                "is_question_evidence": bool(judged["is_question_evidence"]),
                "question_relevance_basis": judged["question_relevance_basis"],
                "is_gold": False,
                "distractor_type": "semantic_neighbor",
                "sim_score": round(sim_score, 6),
                "source": {
                    "question_index": ev.question_index,
                    "answer_key": ev.answer_key,
                    "reason_id": ev.reason_id,
                    "time_span": ev.time_span,
                    "file_name": ev.source_file_name,
                },
            }
        )

    options = deduplicate_options(options)
    if len(options) < int(WORKER_CTX["options_per_question"]):
        extra_pool = [x for x in pool if x.global_id not in {str(o.get("source", {}).get("reason_id")) for o in options}]
        gold_times = [x.parsed_time for x in gold_evidence if x.parsed_time is not None]
        q_tokens = extract_tokens(q_summary)
        q_type_tokens = [str(x).strip() for x in (qa_item.get("question_type", []) or [])]
        q_type_set = set(q_type_tokens)
        g_tokens: Set[str] = set()
        for g in gold_evidence:
            g_tokens |= extract_tokens(g.description + " " + g.related_caption_text)

        min_support = max(0.0, min(1.0, float(WORKER_CTX["min_support_score_for_distractor"])))
        max_support = max(0.0, min(1.0, float(WORKER_CTX["max_support_score_for_distractor"])))
        if min_support > max_support:
            min_support = max_support

        hard_candidates: List[Tuple[float, float, EvidenceItem]] = []
        weak_candidates: List[Tuple[float, float, EvidenceItem]] = []
        for ev in extra_pool:
            if is_time_conflict_or_adjacent(
                cand_time=ev.parsed_time,
                gold_times=gold_times,
                exclude_adjacent_seconds=float(WORKER_CTX["exclude_adjacent_seconds"]),
            ):
                continue
            ev_tokens = extract_tokens(ev.raw_text)
            score_q = jaccard(q_tokens, ev_tokens)
            score_g = jaccard(g_tokens, ev_tokens)
            type_overlap = 0.2 if q_type_set & set(ev.question_type) else 0.0
            support_score = estimate_support_score_heuristic(
                score_q=score_q,
                score_g=score_g,
                score_type=type_overlap,
            )
            support_score = estimate_support_score(
                question_summary=q_summary,
                question_type=q_type_tokens,
                candidate_description=ev.description,
                candidate_caption=ev.related_caption_text,
                heuristic_score=support_score,
                enable_llm_judge=bool(WORKER_CTX["enable_llm_judge"]),
                llm_client=llm_client,
                llm_model=str(WORKER_CTX["llm_judge_model"]),
            )
            if support_score > max_support:
                continue
            sim_score = 0.6 * score_q + 0.4 * score_g + type_overlap
            if support_score >= min_support:
                hard_candidates.append((sim_score, support_score, ev))
            else:
                weak_candidates.append((sim_score, support_score, ev))

        hard_candidates.sort(key=lambda x: (-x[1], -x[0], x[2].global_id))
        weak_candidates.sort(key=lambda x: (-x[0], -x[1], x[2].global_id))
        extra_sorted = [x[2] for x in hard_candidates] + [x[2] for x in weak_candidates]

        for ev in extra_sorted:
            if len(options) >= int(WORKER_CTX["options_per_question"]):
                break
            judged = summarize_and_judge_evidence(
                item=ev,
                question_summary=q_summary,
                llm_client=llm_client,
                llm_model=str(WORKER_CTX["llm_model"]),
                use_llm=False,
                max_chars=int(WORKER_CTX["snippet_max_chars"]),
                default_is_evidence=False,
            )
            options.append(
                {
                    "snippet": judged["snippet"],
                    "description": ev.description,
                    "related_caption": ev.related_caption,
                    "related_dramaqa_qa": ev.related_dramaqa_qa,
                    "is_question_evidence": bool(judged["is_question_evidence"]),
                    "question_relevance_basis": judged["question_relevance_basis"],
                    "is_gold": False,
                    "distractor_type": "random_fallback",
                    "source": {
                        "question_index": ev.question_index,
                        "answer_key": ev.answer_key,
                        "reason_id": ev.reason_id,
                        "time_span": ev.time_span,
                        "file_name": ev.source_file_name,
                    },
                }
            )

    option_limit = int(WORKER_CTX["options_per_question"])
    gold_options = [x for x in options if bool(x.get("is_gold", False))]
    non_gold_options = [x for x in options if not bool(x.get("is_gold", False))]
    if len(gold_options) >= option_limit:
        local_rng.shuffle(gold_options)
        options = gold_options[:option_limit]
    else:
        local_rng.shuffle(non_gold_options)
        options = gold_options + non_gold_options[: max(0, option_limit - len(gold_options))]
        local_rng.shuffle(options)
    for op in options:
        op["why_evidence_mcq"] = build_why_followup_mcq(
            question_summary=q_summary,
            snippet=str(op.get("snippet", "")),
            description=str(op.get("description", "")),
            related_caption=merge_related_caption(op.get("related_caption", [])),
            is_question_evidence=bool(op.get("is_gold", False)),
            rng=local_rng,
            llm_client=llm_client,
            llm_model=str(WORKER_CTX["llm_model"]),
            use_llm=bool(WORKER_CTX["use_llm_why_followup"]),
        )
    gold_option_index = [i for i, x in enumerate(options) if bool(x.get("is_gold", False))]

    item_out = {
        "question_index": q_idx,
        "question_summary": qa_item.get("question_summary", ""),
        "question_type": qa_item.get("question_type", []),
        "source_file_name": qa_item.get("file_name", ""),
        "instruction": f"请从以下{int(WORKER_CTX['options_per_question'])}个片段中选择所有可以作为该问题佐证的片段（可多选）。",
        "options": [
            {
                "option_id": f"O{i + 1}",
                "snippet": x.get("snippet", ""),
                "description": x.get("description", ""),
                "related_caption": x.get("related_caption", []),
                "related_dramaqa_qa": x.get("related_dramaqa_qa", []),
                "is_question_evidence": bool(x.get("is_question_evidence", False)),
                "question_relevance_basis": x.get("question_relevance_basis", ""),
                "is_gold": bool(x.get("is_gold", False)),
                "distractor_type": x.get("distractor_type", ""),
                "sim_score": x.get("sim_score", None),
                "why_evidence_mcq": x.get("why_evidence_mcq", {}),
                "source": x.get("source", {}),
            }
            for i, x in enumerate(options)
        ],
        "gold_option_ids": [f"O{i + 1}" for i in gold_option_index],
        "meta": {
            "gold_count": len(gold_option_index),
            "option_count": len(options),
            "has_counterfactual": any(x.get("distractor_type") == "counterfactual_from_gold" for x in options),
        },
    }
    return {"status": "ok", "q_idx": q_idx, "item": item_out, "gold_used": gold_used}


def build_output_payload(
    input_path: str,
    args: argparse.Namespace,
    data: List[Dict[str, Any]],
    items_by_index: Dict[int, Dict[str, Any]],
    skipped_no_gold: int,
    total_gold: int,
) -> Dict[str, Any]:
    out_rows = [items_by_index[i] for i in sorted(items_by_index.keys())]
    return {
        "input_path": input_path,
        "config": {
            "options_per_question": args.options_per_question,
            "max_gold_keep": args.max_gold_keep,
            "max_counterfactual": args.max_counterfactual,
            "snippet_max_chars": args.snippet_max_chars,
            "seed": args.seed,
            "exclude_adjacent_seconds": args.exclude_adjacent_seconds,
            "min_support_score_for_distractor": args.min_support_score_for_distractor,
            "max_support_score_for_distractor": args.max_support_score_for_distractor,
            "enable_llm_judge": bool(args.enable_llm_judge),
            "llm_judge_model": str(args.llm_judge_model).strip() or args.llm_model,
            "llm_judge_top_k": args.llm_judge_top_k,
            "use_llm_summarize": bool(args.use_llm_summarize),
            "use_llm_counterfactual": bool(args.use_llm_counterfactual),
            "use_llm_why_followup": bool(args.use_llm_why_followup),
            "llm_model": args.llm_model,
        },
        "stats": {
            "question_total": len(data),
            "question_output": len(out_rows),
            "question_skipped_no_gold": skipped_no_gold,
            "gold_evidence_used": total_gold,
        },
        "items": out_rows,
    }


def load_items_from_output_file(output_path: str) -> Dict[int, Dict[str, Any]]:
    if (not output_path) or (not os.path.exists(output_path)):
        return {}
    try:
        with open(output_path, "r", encoding="utf-8") as fr:
            payload = json.load(fr)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    items = payload.get("items", [])
    if not isinstance(items, list):
        return {}

    items_by_index: Dict[int, Dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        q_idx_raw = item.get("question_index", None)
        try:
            q_idx = int(q_idx_raw)
        except Exception:
            continue
        if q_idx < 0:
            continue
        options = item.get("options", [])
        if not isinstance(options, list) or (len(options) <= 0):
            # 输出项不完整时不视为可复用。
            continue
        items_by_index[q_idx] = item
    return items_by_index


def item_has_empty_related_dramaqa(item: Dict[str, Any]) -> bool:
    options = item.get("options", [])
    if not isinstance(options, list) or len(options) <= 0:
        return True
    for op in options:
        if not isinstance(op, dict):
            return True
        related = op.get("related_dramaqa_qa", [])
        if not has_nonempty_related_groups(related):
            return True
    return False


def summarize_related_dramaqa_coverage(items_by_index: Dict[int, Dict[str, Any]]) -> Dict[str, int]:
    question_count = len(items_by_index)
    option_total = 0
    option_with_related = 0
    option_with_nonempty_related = 0
    question_with_nonempty_related = 0

    for item in items_by_index.values():
        if not isinstance(item, dict):
            continue
        options = item.get("options", [])
        if not isinstance(options, list):
            continue
        has_nonempty_for_question = False
        for op in options:
            if not isinstance(op, dict):
                continue
            option_total += 1
            related = op.get("related_dramaqa_qa", [])
            if isinstance(related, list):
                option_with_related += 1
                if has_nonempty_related_groups(related):
                    option_with_nonempty_related += 1
                    has_nonempty_for_question = True
        if has_nonempty_for_question:
            question_with_nonempty_related += 1

    return {
        "question_count": question_count,
        "question_with_nonempty_related": question_with_nonempty_related,
        "option_total": option_total,
        "option_with_related_field": option_with_related,
        "option_with_nonempty_related": option_with_nonempty_related,
    }


def build_related_lookup_maps(
    data: List[Dict[str, Any]],
) -> Tuple[Dict[Tuple[int, str, str], List[List[Dict[str, Any]]]], Dict[Tuple[int, str, str], List[List[Dict[str, Any]]]]]:
    by_source: Dict[Tuple[int, str, str], List[List[Dict[str, Any]]]] = {}
    by_text: Dict[Tuple[int, str, str], List[List[Dict[str, Any]]]] = {}
    for q_idx, qa_item in enumerate(data):
        trace_map = qa_item.get("answer_for_question_selection_trace", {})
        if not isinstance(trace_map, dict):
            continue
        for answer_key, reason_map in trace_map.items():
            if not isinstance(reason_map, dict):
                continue
            answer_key_s = str(answer_key).strip()
            for rid_key, reason_info in reason_map.items():
                if not isinstance(reason_info, dict):
                    continue
                reason_id = str(reason_info.get("reason_id", rid_key)).strip()
                related = reason_info.get("related_dramaqa_qa", [])
                if not isinstance(related, list) or len(related) <= 0:
                    continue
                related_copy = [dict(x) for x in related if isinstance(x, dict)]
                if len(related_copy) <= 0:
                    continue
                by_source[(q_idx, answer_key_s, reason_id)] = [related_copy]
                desc = str(reason_info.get("description", "")).strip()
                cap = str(reason_info.get("related_caption", "")).strip()
                by_text[(q_idx, desc, merge_related_caption([cap]))] = [related_copy]
    return by_source, by_text


def backfill_related_only(
    input_path: str,
    output_path: str,
    data: List[Dict[str, Any]],
    replace_nonempty: bool = False,
) -> Dict[str, int]:
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"Output not found for backfill: {output_path}")
    with open(output_path, "r", encoding="utf-8") as fr:
        payload = json.load(fr)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid step7 output format: {output_path}")
    items = payload.get("items", [])
    if not isinstance(items, list):
        raise ValueError(f"Invalid step7 output items list: {output_path}")

    by_source, by_text = build_related_lookup_maps(data)

    option_total = 0
    option_empty_before = 0
    option_nonempty_before = 0
    option_backfilled = 0
    option_replaced = 0
    item_touched: Set[int] = set()
    unresolved = 0

    for item in items:
        if not isinstance(item, dict):
            continue
        q_idx = int(item.get("question_index", -1))
        options = item.get("options", [])
        if not isinstance(options, list):
            continue
        for op in options:
            if not isinstance(op, dict):
                continue
            option_total += 1
            related = op.get("related_dramaqa_qa", [])
            has_nonempty_related = has_nonempty_related_groups(related)
            if has_nonempty_related:
                option_nonempty_before += 1
            if has_nonempty_related and (not replace_nonempty):
                continue
            if not has_nonempty_related:
                option_empty_before += 1

            src = op.get("source", {})
            src = src if isinstance(src, dict) else {}
            answer_key = str(src.get("answer_key", "")).strip()
            reason_id = str(src.get("reason_id", "")).strip()

            patched: List[List[Dict[str, Any]]] = []
            if answer_key and reason_id and reason_id != "counterfactual":
                patched = by_source.get((q_idx, answer_key, reason_id), [])
            if len(patched) <= 0:
                desc = str(op.get("description", "")).strip()
                cap = merge_related_caption(op.get("related_caption", []))
                patched = by_text.get((q_idx, desc, cap), [])

            if len(patched) > 0:
                op["related_dramaqa_qa"] = [[dict(x) for x in grp if isinstance(x, dict)] for grp in patched]
                if has_nonempty_related:
                    option_replaced += 1
                else:
                    option_backfilled += 1
                item_touched.add(q_idx)
            else:
                unresolved += 1

    with open(output_path, "w", encoding="utf-8") as fw:
        json.dump(payload, fw, ensure_ascii=False, indent=4)

    return {
        "question_total": len(items),
        "option_total": option_total,
        "option_empty_before": option_empty_before,
        "option_nonempty_before": option_nonempty_before,
        "option_backfilled": option_backfilled,
        "option_replaced": option_replaced,
        "option_unresolved": unresolved,
        "question_touched": len(item_touched),
    }


def save_progress(
    output_path: str,
    checkpoint_path: str,
    input_path: str,
    args: argparse.Namespace,
    data: List[Dict[str, Any]],
    items_by_index: Dict[int, Dict[str, Any]],
    skipped_indices: Set[int],
    skipped_no_gold: int,
    total_gold: int,
) -> None:
    output_payload = build_output_payload(
        input_path=input_path,
        args=args,
        data=data,
        items_by_index=items_by_index,
        skipped_no_gold=skipped_no_gold,
        total_gold=total_gold,
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fw:
        json.dump(output_payload, fw, ensure_ascii=False, indent=4)

    checkpoint_payload = {
        "input_path": input_path,
        "output_path": output_path,
        "stats": {
            "question_total": len(data),
            "question_output": len(items_by_index),
            "question_skipped_no_gold": skipped_no_gold,
            "gold_evidence_used": total_gold,
        },
        "processed_indices": sorted(items_by_index.keys()),
        "skipped_indices": sorted(skipped_indices),
        "items_by_index": {str(k): v for k, v in items_by_index.items()},
    }
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    with open(checkpoint_path, "w", encoding="utf-8") as fw:
        json.dump(checkpoint_payload, fw, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build step7 evidence-selection multiple-choice dataset.")
    parser.add_argument(
        "--input_path",
        type=str,
        default=r"question_generation\test_v4_qa\test_ans_by_related_l1_v4\res\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251028\step6_gather_refined_answer_followup\v2_refine\refined_answer.json",
        help="Path to step6 refined_answer.json.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=r"question_generation\test_v4_qa\test_ans_by_related_l1_v4\res\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251028\step7_build_evidence_selection\v1\evidence_selection_mcq.json",
        help="Output path for step7 dataset.",
    )
    parser.add_argument("--options_per_question", type=int, default=10, help="Total options per question.")
    parser.add_argument("--max_gold_keep", type=int, default=6, help="Max gold evidences to keep in options.")
    parser.add_argument("--max_counterfactual", type=int, default=1, help="Max counterfactual distractors per question.")
    parser.add_argument("--snippet_max_chars", type=int, default=86, help="Max chars for one snippet.")
    parser.add_argument("--seed", type=int, default=20260419, help="Random seed.")

    parser.add_argument("--use_llm_summarize", action="store_true", help="Use LLM to summarize evidence caption.")
    parser.add_argument("--use_llm_counterfactual", action="store_true", help="Use LLM to build counterfactual distractor.")
    parser.add_argument(
        "--use_llm_why_followup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use LLM to generate 4-way follow-up reasons for each option.",
    )
    parser.add_argument("--llm_model", type=str, default="gpt-5.3-chat-latest", help="Model for step7 LLM calls.")
    parser.add_argument("--api_key", type=str, default="", help="API key for optional LLM steps.")
    parser.add_argument("--base_url", type=str, default="https://api.vectorengine.ai/v1", help="LLM base url.")
    parser.add_argument(
        "--exclude_adjacent_seconds",
        type=float,
        default=120.0,
        help="Exclude distractors whose time span overlaps or is within this gap to any gold span.",
    )
    parser.add_argument(
        "--min_support_score_for_distractor",
        type=float,
        default=0.18,
        help="Prefer hard distractors whose support_score >= this floor (then fill with weaker ones if needed).",
    )
    parser.add_argument(
        "--max_support_score_for_distractor",
        type=float,
        default=0.35,
        help="Binary filtering threshold: keep distractor only if support_score <= this value.",
    )
    parser.add_argument(
        "--enable_llm_judge",
        action="store_true",
        help="Optional LLM support scoring for candidate filtering (default off).",
    )
    parser.add_argument(
        "--llm_judge_model",
        type=str,
        default="",
        help="Model for optional LLM judge. Default: fallback to --llm_model.",
    )
    parser.add_argument(
        "--llm_judge_top_k",
        type=int,
        default=30,
        help="When LLM judge enabled, only re-score top-K candidates by heuristic similarity.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="",
        help="Checkpoint path for resume. Default: <output_path>.checkpoint.json",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if exists.")
    parser.add_argument(
        "--autosave_every",
        type=int,
        default=1,
        help="Save output/checkpoint every N processed questions.",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=50,
        help="Worker processes for parallel question processing.",
    )
    parser.add_argument(
        "--keep_checkpoint",
        action="store_true",
        help="Keep checkpoint file after successful completion.",
    )
    parser.add_argument(
        "--resume_rebuild_empty_related",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When resume is enabled, drop existing items whose any option has empty related_dramaqa_qa and rebuild them.",
    )
    parser.add_argument(
        "--backfill_related_only",
        action="store_true",
        help="Only backfill empty related_dramaqa_qa in existing output from step6 input, without regenerating options.",
    )
    parser.add_argument(
        "--auto_backfill_before_regen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When resume is on, auto try related_dramaqa_qa backfill first; skip regeneration if coverage is complete.",
    )
    return parser.parse_args()


def main() -> None:
    # Step 1: 解析参数并初始化随机种子、输入输出路径。
    args = parse_args()
    rng = random.Random(args.seed)
    input_path = get_long_path(args.input_path)
    output_path = get_long_path(args.output_path)
    checkpoint_path = get_long_path(args.checkpoint_path) if str(args.checkpoint_path).strip() else (output_path + ".checkpoint.json")

    # Step 2: 读取 step6 的 refined_answer 数据。
    with open(input_path, "r", encoding="utf-8") as fr:
        data = json.load(fr)
    if not isinstance(data, list):
        raise ValueError(f"Invalid refined_answer list: {args.input_path}")
    if bool(args.backfill_related_only):
        stats = backfill_related_only(
            input_path=input_path,
            output_path=output_path,
            data=data,
            replace_nonempty=False,
        )
        print(
            "Backfill done. "
            f"question_total={stats['question_total']}, "
            f"question_touched={stats['question_touched']}, "
            f"option_backfilled={stats['option_backfilled']}/{stats['option_empty_before']}, "
            f"option_replaced={stats['option_replaced']}/{stats['option_nonempty_before']}, "
            f"option_unresolved={stats['option_unresolved']}, "
            f"output={output_path}"
        )
        return
    if bool(args.auto_backfill_before_regen) and bool(args.resume) and os.path.exists(output_path):
        auto_stats = backfill_related_only(
            input_path=input_path,
            output_path=output_path,
            data=data,
            replace_nonempty=True,
        )
        recovered_items = load_items_from_output_file(output_path)
        auto_cov = summarize_related_dramaqa_coverage(recovered_items)
        print(
            "Auto backfill check: "
            f"option_backfilled={auto_stats['option_backfilled']}/{auto_stats['option_empty_before']}, "
            f"option_replaced={auto_stats['option_replaced']}/{auto_stats['option_nonempty_before']}, "
            f"option_unresolved={auto_stats['option_unresolved']}, "
            f"question_with_nonempty_related={auto_cov['question_with_nonempty_related']}/{auto_cov['question_count']}, "
            f"option_with_nonempty_related={auto_cov['option_with_nonempty_related']}/{auto_cov['option_total']}"
        )
        if (
            auto_cov["question_count"] >= len(data)
            and auto_cov["question_with_nonempty_related"] >= len(data)
            and auto_cov["option_total"] > 0
            and auto_cov["option_with_nonempty_related"] >= auto_cov["option_total"]
        ):
            print("Auto decide: backfill already completed full coverage; skip LLM regeneration.")
            return

    # Step 3: 按开关决定是否启用 LLM（摘要/反事实/可选裁判）。
    need_llm = args.use_llm_summarize or args.use_llm_counterfactual or args.enable_llm_judge or args.use_llm_why_followup
    llm_client: Optional[OpenAI] = None
    if need_llm:
        llm_client = init_openai_client(api_key=args.api_key, base_url=args.base_url)
    llm_judge_model = str(args.llm_judge_model).strip() or args.llm_model

    # Step 4: 展平所有证据，建立“按问题索引”的证据映射，并收集角色名候选。
    all_evidence, by_question = flatten_evidence(data)
    all_names: List[str] = sorted(
        {
            x
            for ev in all_evidence
            for x in re.findall(r"[\u4e00-\u9fff]{2,4}", ev.question_summary + ev.description + ev.related_caption_text)
            if len(x) >= 2
        }
    )

    items_by_index: Dict[int, Dict[str, Any]] = {}
    skipped_indices: Set[int] = set()
    skipped_no_gold = 0
    total_gold = 0

    if args.resume and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as fr:
            cp = json.load(fr)
        cp_items = cp.get("items_by_index", {})
        if isinstance(cp_items, dict):
            for k, v in cp_items.items():
                try:
                    items_by_index[int(str(k))] = v
                except Exception:
                    continue
        cp_skipped = cp.get("skipped_indices", [])
        if isinstance(cp_skipped, list):
            for x in cp_skipped:
                try:
                    skipped_indices.add(int(str(x)))
                except Exception:
                    continue
        skipped_no_gold = int(cp.get("stats", {}).get("question_skipped_no_gold", len(skipped_indices)))
        total_gold = int(cp.get("stats", {}).get("gold_evidence_used", 0))
        if bool(args.resume_rebuild_empty_related):
            stale_from_checkpoint = [q_idx for q_idx, item in items_by_index.items() if item_has_empty_related_dramaqa(item)]
            for q_idx in stale_from_checkpoint:
                items_by_index.pop(q_idx, None)
            if stale_from_checkpoint:
                print(f"Resume: dropped {len(stale_from_checkpoint)} stale items from checkpoint (empty related_dramaqa_qa).")

    # 兜底恢复：即使 checkpoint 缺失，也可复用现有 output 中已完成的 question_index。
    if args.resume and os.path.exists(output_path):
        output_items = load_items_from_output_file(output_path)
        recovered_from_output = 0
        skipped_stale_output = 0
        for q_idx, item in output_items.items():
            if bool(args.resume_rebuild_empty_related) and item_has_empty_related_dramaqa(item):
                skipped_stale_output += 1
                continue
            if q_idx not in items_by_index:
                items_by_index[q_idx] = item
                recovered_from_output += 1
        if recovered_from_output > 0:
            print(f"Resume: recovered {recovered_from_output} items from existing output.")
        if skipped_stale_output > 0:
            print(f"Resume: skipped {skipped_stale_output} stale items from existing output (empty related_dramaqa_qa).")

        coverage_before = summarize_related_dramaqa_coverage(items_by_index)
        print(
            "Resume coverage: "
            f"question_with_nonempty_related={coverage_before['question_with_nonempty_related']}/"
            f"{coverage_before['question_count']}, "
            f"option_with_nonempty_related={coverage_before['option_with_nonempty_related']}/"
            f"{coverage_before['option_total']}"
        )

    processed_or_skipped = set(items_by_index.keys()) | skipped_indices
    pending_indices = [i for i in range(len(data)) if i not in processed_or_skipped]
    print(f"Progress: total={len(data)}, processed_or_skipped={len(processed_or_skipped)}, pending={len(pending_indices)}")
    # Step 5: 多进程并发处理每个问题，支持断点续跑与增量落盘。
    processed_since_last_save = 0
    worker_ctx = {
        "data": data,
        "by_question": by_question,
        "all_evidence": all_evidence,
        "all_names": all_names,
        "need_llm": need_llm,
        "api_key": args.api_key,
        "base_url": args.base_url,
        "seed": args.seed,
        "llm_model": args.llm_model,
        "llm_judge_model": llm_judge_model,
        "use_llm_summarize": bool(args.use_llm_summarize),
        "use_llm_counterfactual": bool(args.use_llm_counterfactual),
        "use_llm_why_followup": bool(args.use_llm_why_followup),
        "options_per_question": args.options_per_question,
        "max_gold_keep": args.max_gold_keep,
        "max_counterfactual": args.max_counterfactual,
        "snippet_max_chars": args.snippet_max_chars,
        "exclude_adjacent_seconds": args.exclude_adjacent_seconds,
        "min_support_score_for_distractor": args.min_support_score_for_distractor,
        "max_support_score_for_distractor": args.max_support_score_for_distractor,
        "enable_llm_judge": bool(args.enable_llm_judge),
        "llm_judge_top_k": args.llm_judge_top_k,
    }

    if pending_indices:
        worker_count = max(1, min(int(args.processes), len(pending_indices)))
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=worker_count, initializer=init_worker, initargs=(worker_ctx,)) as pool:
            for result in tqdm(pool.imap_unordered(process_one_question_worker, pending_indices), total=len(pending_indices)):
                q_idx = int(result.get("q_idx", -1))
                status = str(result.get("status", ""))
                if status == "ok":
                    items_by_index[q_idx] = result["item"]
                    total_gold += int(result.get("gold_used", 0))
                elif status == "skipped":
                    skipped_no_gold += 1
                    skipped_indices.add(q_idx)
                else:
                    raise RuntimeError(f"Worker failed at question {q_idx}: {result}")

                processed_since_last_save += 1
                if processed_since_last_save >= max(1, args.autosave_every):
                    save_progress(
                        output_path=output_path,
                        checkpoint_path=checkpoint_path,
                        input_path=input_path,
                        args=args,
                        data=data,
                        items_by_index=items_by_index,
                        skipped_indices=skipped_indices,
                        skipped_no_gold=skipped_no_gold,
                        total_gold=total_gold,
                    )
                    processed_since_last_save = 0

    # Step 6: 收尾保存最终结果。
    save_progress(
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        input_path=input_path,
        args=args,
        data=data,
        items_by_index=items_by_index,
        skipped_indices=skipped_indices,
        skipped_no_gold=skipped_no_gold,
        total_gold=total_gold,
    )
    if (not args.keep_checkpoint) and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(
        f"Done. question_output={len(items_by_index)}/{len(data)}, "
        f"skipped_no_gold={skipped_no_gold}, output={output_path}"
    )
    coverage_after = summarize_related_dramaqa_coverage(items_by_index)
    print(
        "Related DramaQA coverage: "
        f"question_with_nonempty_related={coverage_after['question_with_nonempty_related']}/"
        f"{coverage_after['question_count']}, "
        f"option_with_nonempty_related={coverage_after['option_with_nonempty_related']}/"
        f"{coverage_after['option_total']}, "
        f"option_with_related_field={coverage_after['option_with_related_field']}/"
        f"{coverage_after['option_total']}"
    )


if __name__ == "__main__":
    main()