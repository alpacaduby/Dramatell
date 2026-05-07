import argparse
import copy
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
浣犱細鏀跺埌涓€缁勪汉鐗╁叧绯?浜虹墿鍛借繍/浜虹墿鎬ф牸鍙樺寲鐩稿叧鐨勬爣棰樸€?浣犵殑浠诲姟鏄妸鈥滆涔夊熀鏈竴鑷达紝鎻忚堪鍚屼竴缁勪汉鐗╁叧绯荤嚎/鍛借繍绾?鎬ф牸婕斿彉绾库€濈殑缁勬爣棰樺垎鍒板悓涓€缁勩€?
鍒ゅ畾蹇呴』涓ユ牸锛?1. 蹇呴』鏄悓涓€缁勬牳蹇冧汉鐗╋紝鎴栭珮搴﹂噸鍚堢殑浜虹墿鍏崇郴銆?2. 蹇呴』鎻忚堪鍚屼竴鏉″叧绯荤嚎/鍛借繍绾?鎬ф牸婕斿彉绾匡紝鑰屼笉鍙槸閮藉睘浜庡悓涓€澶у墽鎯呫€?3. 涓嶈兘鍥犱负閮芥彁鍒板悓涓€浜虹墿銆佸悓涓€鏃舵湡銆佸悓涓€瀹枟鑳屾櫙灏卞悎骞躲€?4. 濡傛灉涓嶇‘瀹氾紝瀹佸彲涓嶈鍚堝苟銆?5. 姣忎釜 title_id 蹇呴』涓斿彧鑳藉嚭鐜颁竴娆°€?6. 杈撳嚭鏃跺彧鑳戒娇鐢ㄨ緭鍏ラ噷鐪熷疄瀛樺湪鐨?title_id銆?
杈撳叆鏍囬鍒楄〃锛?{title_items}

璇峰彧杈撳嚭鍚堟硶 JSON锛屾牸寮忓涓嬶細
[
  {{
    "group_title": "杩欑粍鏍囬鐨勬鎷€у悕绉帮紝鍙畝鐭?,
    "title_id_list": [1, 2, 3]
  }}
]
""".strip()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def id_sort_key(value: str) -> Tuple[int, Any]:
    text = normalize_text(value)
    if text.isdigit():
        return 0, int(text)
    nums = re.findall(r"\d+", text)
    if nums:
        return 1, int(nums[-1]), text
    return 2, text


def normalize_id_list(values: Any) -> List[str]:
    if isinstance(values, list):
        raw_list = values
    elif values in (None, ""):
        raw_list = []
    else:
        raw_list = [values]

    out: List[str] = []
    seen: Set[str] = set()
    for value in raw_list:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return sorted(out, key=id_sort_key)


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def collect_group_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    files: List[str] = []
    for cur_root, _, names in os.walk(root):
        for name in names:
            if name.startswith("group_") and name.endswith(".json"):
                files.append(os.path.join(cur_root, name))
    return sorted(files)


def extract_related_l3_items(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)
    related_l3_id_list = data.get("related_l3_id_list", [])
    if not isinstance(related_l3_id_list, list):
        return []

    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(related_l3_id_list):
        if not isinstance(item, dict):
            continue

        title = normalize_text(item.get("title", ""))
        caption_id = normalize_id_list(item.get("caption_id", []))
        summary_brief = normalize_text(item.get("summary_brief", ""))
        if not title:
            continue

        out.append(
            {
                "title": title,
                "caption_id": caption_id,
                "summary_brief": summary_brief,
                "source_file": path,
                "source_index": idx,
                "raw_item": copy.deepcopy(item),
            }
        )
    return out


def merge_exact_title_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for item in items:
        title = item["title"]
        bucket = grouped.setdefault(
            title,
            {
                "title": title,
                "caption_id_set": set(),
                "summary_brief_list": [],
                "source_items": [],
            },
        )
        bucket["caption_id_set"].update(item.get("caption_id", []))
        summary_brief = normalize_text(item.get("summary_brief", ""))
        if summary_brief:
            bucket["summary_brief_list"].append(summary_brief)
        bucket["source_items"].append(item)

    merged: List[Dict[str, Any]] = []
    for title, bucket in grouped.items():
        merged.append(
            {
                "title": title,
                "caption_id": sorted(bucket["caption_id_set"], key=id_sort_key),
                "summary_brief_list": deduplicate_preserve_order(bucket["summary_brief_list"]),
                "source_items": bucket["source_items"],
                "source_item_count": len(bucket["source_items"]),
            }
        )
    merged.sort(key=lambda x: x["title"])
    return merged


def extract_json_payload(text: str) -> str:
    cleaned = normalize_text(text)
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


def parse_json_like(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return None


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def build_batch_prompt(batch_items: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for idx, item in enumerate(batch_items, start=1):
        # summary_hint = "锛?.join(item.get("summary_brief_list", [])[:2])
        # lines.append(f'{idx}. title="{item["title"]}" ; summary_hint="{summary_hint}"')
        lines.append(f'{idx}. title="{item["title"]}"')
    return PROMPT_TEMPLATE.format(title_items="\n".join(lines))


def validate_batch_groups(parsed_output: Any, batch_items: List[Dict[str, Any]]) -> List[List[int]]:
    if not isinstance(parsed_output, list):
        raise TypeError("LLM output must be a list")

    valid_ids = set(range(1, len(batch_items) + 1))
    seen: Set[int] = set()
    out: List[List[int]] = []

    for item in parsed_output:
        if not isinstance(item, dict):
            continue
        raw_ids = item.get("title_id_list", [])
        if not isinstance(raw_ids, list):
            continue

        group_ids: List[int] = []
        for value in raw_ids:
            try:
                title_id = int(value)
            except Exception:
                continue
            if title_id in valid_ids and title_id not in group_ids:
                group_ids.append(title_id)

        if not group_ids:
            continue

        overlap = seen.intersection(group_ids)
        # if overlap:
        #     raise ValueError(f"duplicated title ids in llm output: {sorted(overlap)}")
        seen.update(group_ids)
        out.append(group_ids)

    missing = valid_ids - seen
    for title_id in sorted(missing):
        out.append([title_id])
    return out


def merge_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    title_list = deduplicate_preserve_order([normalize_text(row.get("title", "")) for row in rows if normalize_text(row.get("title", ""))])

    caption_id_set: Set[str] = set()
    summary_brief_list: List[str] = []
    source_items: List[Dict[str, Any]] = []
    for row in rows:
        caption_id_set.update(normalize_id_list(row.get("caption_id", [])))
        summary_brief_list.extend(row.get("summary_brief_list", []))
        source_items.extend(row.get("source_items", []))

    merged_title = title_list[0] if title_list else ""
    return {
        "merged_title": merged_title,
        "title_list": title_list,
        "title_count": len(title_list),
        "caption_id": sorted(caption_id_set, key=id_sort_key),
        "caption_id_count": len(caption_id_set),
        "summary_brief_list": deduplicate_preserve_order(summary_brief_list),
        "source_item_count": len(source_items),
        "source_items": source_items,
    }


def batch_items_with_overlap(items: List[Dict[str, Any]], batch_size: int, overlap: int) -> List[List[Dict[str, Any]]]:
    if batch_size <= 0:
        return [items]
    if overlap < 0:
        overlap = 0
    if overlap >= batch_size:
        raise ValueError("batch_overlap must be smaller than batch_size")

    step = batch_size - overlap
    out: List[List[Dict[str, Any]]] = []
    for start in range(0, len(items), step):
        batch = items[start : start + batch_size]
        if not batch:
            continue
        out.append(batch)
        if start + batch_size >= len(items):
            break
    return out


def merge_batches_by_union_find(
    batch_group_results: List[List[List[str]]],
    title_to_item: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    all_titles = list(title_to_item.keys())
    parent = {title: title for title in all_titles}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for group_list in batch_group_results:
        for title_group in group_list:
            if len(title_group) <= 1:
                continue
            head = title_group[0]
            for title in title_group[1:]:
                union(head, title)

    root_to_titles: Dict[str, List[str]] = {}
    for title in all_titles:
        root = find(title)
        root_to_titles.setdefault(root, []).append(title)

    merged: List[Dict[str, Any]] = []
    for title_group in root_to_titles.values():
        rows = [title_to_item[title] for title in sorted(title_group)]
        merged.append(merge_rows(rows))

    merged.sort(key=lambda x: (-x["title_count"], x["merged_title"]))
    return merged


def run_batch_clustering(
    exact_merged_items: List[Dict[str, Any]],
    client: Optional[OpenAI],
    model: str,
    batch_size: int,
    batch_overlap: int,
    disable_llm: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    title_to_item = {item["title"]: item for item in exact_merged_items}
    batches = batch_items_with_overlap(exact_merged_items, batch_size=batch_size, overlap=batch_overlap)

    batch_outputs: List[Dict[str, Any]] = []
    batch_group_results: List[List[List[str]]] = []

    for batch_index, batch_items in enumerate(batches):
        if disable_llm:
            title_groups = [[item["title"]] for item in batch_items]
            batch_outputs.append(
                {
                    "batch_index": batch_index,
                    "batch_size": len(batch_items),
                    "title_groups": title_groups,
                    "disable_llm": True,
                }
            )
            batch_group_results.append(title_groups)
            continue

        if client is None:
            raise ValueError("client is required when LLM clustering is enabled")

        prompt = build_batch_prompt(batch_items)
        print(f"len(str(prompt))={len(str(prompt))}")
        raw_output = call_llm(client, model, prompt)
        parsed_output = parse_json_like(raw_output)
        group_ids = validate_batch_groups(parsed_output, batch_items)
        title_groups = [[batch_items[idx - 1]["title"] for idx in group] for group in group_ids]
        similar_title_l3_ids=[]
        for group in group_ids: 
            related_titles=[]
            related_caption_ids=[]
            for idx in group: 
                cur_title=batch_items[idx - 1]["title"]
                related_titles.append(cur_title)
                related_caption_ids.extend(batch_items[idx - 1]["caption_id"])
            similar_title_l3_ids.append(
                {
                    'titles':related_titles,
                    'related_l3_ids':list(set(related_caption_ids)),
                }
            )
            
        batch_outputs.append(
            {
                'similar_title_l3_ids':similar_title_l3_ids,
                "batch_index": batch_index,
                "batch_size": len(batch_items),
                "prompt_len": len(prompt),
                "raw_model_output": raw_output,
                "title_groups": title_groups,
                
            }
        )
        batch_group_results.append(title_groups)

    # merged_clusters = merge_batches_by_union_find(batch_group_results, title_to_item)
    return  batch_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-cluster semantically similar related_l3 titles and union their caption_id."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_2_find_related_l3\v1_short_with_brief_title_personfirst_refine\gemini-3.1-pro-preview"
        ),
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v2\similar_title_l3_ids_person"
        ),
    )
    # parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    # parser.add_argument("--model", type=str, default="qwen3.6-plus")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--batch-overlap", type=int, default=20)
    parser.add_argument("--disable-llm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client: Optional[OpenAI] = None
    if not args.disable_llm:
        client = init_openai_client(args.api_key, args.base_url)

    args.save_path = os.path.join(args.save_path, args.model+".json")
    
    group_files = collect_group_files(args.input_dir)
    if not group_files:
        raise ValueError(f"no group_*.json found under: {args.input_dir}")

    all_items: List[Dict[str, Any]] = []
    for path in group_files:
        all_items.extend(extract_related_l3_items(path))
    if not all_items:
        raise ValueError("no valid related_l3_id_list items found")

    exact_merged_items = merge_exact_title_items(all_items)
    batch_outputs = run_batch_clustering(
        exact_merged_items=exact_merged_items,
        client=client,
        model=args.model,
        batch_size=args.batch_size,
        batch_overlap=args.batch_overlap,
        disable_llm=args.disable_llm,
    )

    result = {
        "meta": {
            "input_dir": args.input_dir,
            "save_path": args.save_path,
            "model": args.model,
            "disable_llm": args.disable_llm,
            "group_file_count": len(group_files),
            "raw_item_count": len(all_items),
            "exact_title_count": len(exact_merged_items),
            "batch_size": args.batch_size,
            "batch_overlap": args.batch_overlap,
        },
        "batch_outputs": batch_outputs,
    }

    dump_json(args.save_path, result)
    print(f"group_file_count={len(group_files)}")
    print(f"raw_item_count={len(all_items)}")
    print(f"exact_title_count={len(exact_merged_items)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
