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


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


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


def id_sort_key(value: str) -> Tuple[int, Any]:
    text = normalize_text(value)
    if text.isdigit():
        return 0, int(text)
    nums = re.findall(r"\d+", text)
    if nums:
        return 1, int(nums[-1]), text
    return 2, text


def collect_group_files(input_dir: str) -> List[str]:
    root = get_long_path(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    files: List[str] = []
    for cur_root, _, names in os.walk(root):
        for name in names:
            if not (name.startswith("group_") and name.endswith(".json")):
                continue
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
    cleaned = normalize_text(text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]

    start = cleaned.find("[")
    end = cleaned.rfind("]")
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


def build_match_prompt(candidate_title: str, candidate_summary_list: List[str], clusters: List[Dict[str, Any]]) -> str:
    candidate_summary_text = "锛?.join(candidate_summary_list[:3]) if candidate_summary_list else ""
    cluster_lines: List[str] = []
    for cluster in clusters:
        title_examples = "锛?.join(cluster.get("title_list", [])[:5])
        cluster_lines.append(
            f'{cluster["cluster_id"]}. representative="{cluster["representative_title"]}" ; examples="{title_examples}"'
        )

    cluster_text = "\n".join(cluster_lines) if cluster_lines else "鏃?

    return f"""
浣犺鍒ゆ柇涓€涓€滀汉鐗╁叧绯?浜虹墿鍛借繍/浜虹墿鎬ф牸鍙樺寲鈥濅富棰樻爣棰橈紝鏄惁涓庡凡鏈夋煇浜涙爣棰樼粍璇箟鐩稿悓锛屽彲浠ュ悎骞躲€?
鍒ゆ柇鏍囧噯蹇呴』涓ユ牸锛?1. 蹇呴』鏄悓涓€缁勬牳蹇冧汉鐗╋紝鎴栭珮搴﹂噸鍚堢殑浜虹墿鍏崇郴銆?2. 蹇呴』鎻忚堪鍚屼竴鏉″叧绯荤嚎/鍛借繍绾?鎬ф牸婕斿彉绾匡紝鑰屼笉鍙槸閮藉睘浜庡悓涓€澶у墽鎯呫€?3. 涓嶈兘鍥犱负閮芥彁鍒板悓涓€浜虹墿銆佸悓涓€鏃舵湡銆佸悓涓€瀹枟鑳屾櫙灏卞悎骞躲€?4. 濡傛灉浣犱笉纭畾锛屽畞鍙笉鍚堝苟銆?
鍊欓€夋爣棰橈細
title="{candidate_title}"
summary_hint="{candidate_summary_text}"

宸叉湁鏍囬缁勶細
{cluster_text}

璇峰彧杈撳嚭 JSON锛?{{
  "matched_cluster_ids": [鍙悎骞剁殑cluster_id锛屾寜鐩稿叧鎬ф帓搴廬,
  "reason": "涓€鍙ョ畝鐭腑鏂囩悊鐢?
}}

濡傛灉閮戒笉搴斿悎骞讹紝杩斿洖锛?{{
  "matched_cluster_ids": [],
  "reason": "..."
}}
""".strip()


def llm_match_cluster_ids(
    client: OpenAI,
    model: str,
    candidate_item: Dict[str, Any],
    cluster_batch: List[Dict[str, Any]],
) -> List[int]:
    if not cluster_batch:
        return []

    prompt = build_match_prompt(
        candidate_title=candidate_item["title"],
        candidate_summary_list=candidate_item.get("summary_brief_list", []),
        clusters=cluster_batch,
    )
    output = call_llm(client, model, prompt)
    parsed = parse_json_like(output)
    if not isinstance(parsed, dict):
        return []

    raw_ids = parsed.get("matched_cluster_ids", [])
    if not isinstance(raw_ids, list):
        return []

    valid_ids = {cluster["cluster_id"] for cluster in cluster_batch}
    matched_ids: List[int] = []
    for value in raw_ids:
        try:
            cluster_id = int(value)
        except Exception:
            continue
        if cluster_id in valid_ids and cluster_id not in matched_ids:
            matched_ids.append(cluster_id)
    return matched_ids


def merge_item_into_cluster(cluster: Dict[str, Any], item: Dict[str, Any]) -> None:
    cluster["caption_id_set"].update(item.get("caption_id", []))
    cluster["title_list"].append(item["title"])
    cluster["title_list"] = deduplicate_preserve_order(cluster["title_list"])
    cluster["summary_brief_list"].extend(item.get("summary_brief_list", []))
    cluster["summary_brief_list"] = deduplicate_preserve_order(cluster["summary_brief_list"])
    cluster["source_items"].extend(item.get("source_items", []))


def merge_similar_title_items(
    items: List[Dict[str, Any]],
    client: Optional[OpenAI],
    model: str,
    cluster_batch_size: int,
    disable_llm: bool,
) -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []

    for item in items:
        if not clusters:
            clusters.append(
                {
                    "cluster_id": 1,
                    "representative_title": item["title"],
                    "title_list": [item["title"]],
                    "caption_id_set": set(item.get("caption_id", [])),
                    "summary_brief_list": list(item.get("summary_brief_list", [])),
                    "source_items": list(item.get("source_items", [])),
                }
            )
            continue

        matched_cluster_ids: List[int] = []
        if not disable_llm and client is not None:
            for start in range(0, len(clusters), cluster_batch_size):
                cluster_batch = clusters[start : start + cluster_batch_size]
                matched_cluster_ids.extend(
                    llm_match_cluster_ids(
                        client=client,
                        model=model,
                        candidate_item=item,
                        cluster_batch=cluster_batch,
                    )
                )
            matched_cluster_ids = deduplicate_int_list(matched_cluster_ids)

        if matched_cluster_ids:
            for cluster in clusters:
                if cluster["cluster_id"] in matched_cluster_ids:
                    merge_item_into_cluster(cluster, item)
        else:
            clusters.append(
                {
                    "cluster_id": len(clusters) + 1,
                    "representative_title": item["title"],
                    "title_list": [item["title"]],
                    "caption_id_set": set(item.get("caption_id", [])),
                    "summary_brief_list": list(item.get("summary_brief_list", [])),
                    "source_items": list(item.get("source_items", [])),
                }
            )

    merged_output: List[Dict[str, Any]] = []
    for cluster in clusters:
        merged_output.append(
            {
                "merged_title": cluster["representative_title"],
                "title_list": cluster["title_list"],
                "title_count": len(cluster["title_list"]),
                "caption_id": sorted(cluster["caption_id_set"], key=id_sort_key),
                "caption_id_count": len(cluster["caption_id_set"]),
                "summary_brief_list": cluster["summary_brief_list"],
                "source_item_count": len(cluster["source_items"]),
                "source_items": cluster["source_items"],
            }
        )
    return merged_output


def deduplicate_int_list(values: List[int]) -> List[int]:
    seen: Set[int] = set()
    out: List[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge semantically similar related_l3 titles and union their caption_id."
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
            r"\step13_find_related_l2_based_on_S4\step2_3_merge_related_person_relations\v1\merged_related_l3_titles.json"
        ),
    )
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
    )
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--cluster-batch-size", type=int, default=30)
    parser.add_argument("--disable-llm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client: Optional[OpenAI] = None
    if not args.disable_llm:
        client = init_openai_client(args.api_key, args.base_url)

    group_files = collect_group_files(args.input_dir)
    if not group_files:
        raise ValueError(f"no group_*.json found under: {args.input_dir}")

    all_items: List[Dict[str, Any]] = []
    for path in group_files:
        all_items.extend(extract_related_l3_items(path))

    if not all_items:
        raise ValueError("no valid related_l3_id_list items found")

    exact_merged_items = merge_exact_title_items(all_items)
    merged_clusters = merge_similar_title_items(
        items=exact_merged_items,
        client=client,
        model=args.model,
        cluster_batch_size=args.cluster_batch_size,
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
            "merged_group_count": len(merged_clusters),
        },
        "merged_related_person_relations": merged_clusters,
    }

    dump_json(args.save_path, result)
    print(f"group_file_count={len(group_files)}")
    print(f"raw_item_count={len(all_items)}")
    print(f"exact_title_count={len(exact_merged_items)}")
    print(f"merged_group_count={len(merged_clusters)}")
    print(f"save_path={args.save_path}")


if __name__ == "__main__":
    main()
