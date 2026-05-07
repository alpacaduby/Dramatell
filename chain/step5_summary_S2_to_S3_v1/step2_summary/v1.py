import argparse
import json
import math
import os
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
import sys

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import call_llm, get_long_path


DEFAULT_INPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
    r"\step5_summary_S2_to_S3_tmp\step1_similar_summary\merge_similar_summary3_refine"
    r"\step1_chunk_size_30000_overlap_0\merge\gpt-5.3-chat-latest"
)
DEFAULT_OUTPUT_DIR = (
    r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
    r"\step5_summary_S2_to_S3_tmp\step2_summary"
)


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(normalize_text(item) for item in value)
    if isinstance(value, dict):
        return "".join(normalize_text(v) for v in value.values())
    return str(value)


def count_chars(value: Any) -> int:
    text = normalize_text(value)
    return sum(1 for ch in text if not ch.isspace())


def list_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for entry in os.scandir(get_long_path(input_dir)):
        if entry.is_file() and entry.name.endswith(".json"):
            files.append(os.path.join(input_dir, entry.name))
    files.sort()
    return files


def build_fallback_input_dirs(input_dir: str, model: str) -> List[str]:
    candidates = [input_dir]
    replaced = input_dir
    if "step5_summary_S2_to_S3\\" in replaced:
        candidates.append(replaced.replace("step5_summary_S2_to_S3\\", "step5_summary_S2_to_S3_tmp\\"))
    if "merge_similar_summary3_refine" in replaced:
        candidates.append(replaced.replace("merge_similar_summary3_refine", "merge_similar_summary3"))

    base_variants = list(candidates)
    for cand in base_variants:
        if cand.endswith(f"\\{model}"):
            candidates.append(cand[: -(len(model) + 1)])
        else:
            candidates.append(os.path.join(cand, model))

    if "merge_similar_summary3_refine" in input_dir and "step5_summary_S2_to_S3\\" in input_dir:
        combined = input_dir.replace("step5_summary_S2_to_S3\\", "step5_summary_S2_to_S3_tmp\\")
        combined = combined.replace("merge_similar_summary3_refine", "merge_similar_summary3")
        candidates.append(combined)
        if combined.endswith(f"\\{model}"):
            candidates.append(combined[: -(len(model) + 1)])
        else:
            candidates.append(os.path.join(combined, model))

    unique_candidates: List[str] = []
    seen = set()
    for cand in candidates:
        cand_abs = os.path.abspath(cand)
        if cand_abs in seen:
            continue
        seen.add(cand_abs)
        unique_candidates.append(cand)
    return unique_candidates


def resolve_input_dir(input_dir: str, model: str) -> str:
    for cand in build_fallback_input_dirs(input_dir, model):
        if os.path.isdir(get_long_path(cand)):
            return cand
    raise FileNotFoundError(f"鏈壘鍒板彲鐢ㄨ緭鍏ョ洰褰? {input_dir}")


def get_summary_fields(data: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    merged_summary_s2 = data.get("merged_summary_S2", {}) or {}
    summary_s2_caption = normalize_text(merged_summary_s2.get("summary_S2_caption", ""))
    summary_s2_keywords = merged_summary_s2.get("summary_S2_keywords", {}) or {}
    implicit_info = normalize_text(summary_s2_keywords.get("implicit_info", ""))
    return summary_s2_caption, implicit_info, merged_summary_s2


def parse_plain_text_output(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```text", "").replace("```", "").strip()
    return cleaned


def build_prompt(summary_s2_caption: str, implicit_info: str, target_chars: int) -> str:
    return f"""
浣犳槸涓€鍚嶅墽鎯呮憳瑕佸帇缂╁姪鎵嬨€傝鎶婅緭鍏ヤ腑鐨?summary_S2_caption 涓?implicit_info 鍚堝苟鍘嬬缉鎴愪竴娈典腑鏂囨憳瑕?S4銆?
瑕佹眰锛?1. S4 鍙兘杈撳嚭涓€娈佃瘽锛屼笉瑕佸垎鐐癸紝涓嶈鏍囬锛屼笉瑕?JSON锛屼笉瑕佽В閲娿€?2. S4 涓嶅啀鍖哄垎 caption 鎴?implicit_info锛岃鑷劧铻嶅悎鎴愪竴娈靛畬鏁村彊杩般€?3. 淇濈暀鍏抽敭浜虹墿銆佸叧閿簨浠躲€佸叧閿洜鏋溿€侀噸瑕侀殣鍚俊鎭紝鍒犲幓閲嶅琛ㄨ堪鍜屾瑕佷慨楗般€傜敤绠€娲佺殑璇█鎻忚堪浜嬩欢銆?4. 涓嶈缂栭€犺緭鍏ヤ腑娌℃湁鐨勪俊鎭€?5. 鐩爣瀛楁暟涓?{target_chars} 瀛楀乏鍙筹紝鍏佽灏忓箙娴姩锛屼絾灏介噺璐磋繎銆?6. 杈撳嚭蹇呴』鏄函涓枃姝ｆ枃銆?7. 娉ㄦ剰锛歝aption鍜宨mplicit_info鐨勫彞瀛愭湯灏惧瓨鍦ㄦ椂闂存爣璇嗭紝鏃堕棿鏍囪瘑浠ｈ〃鏃堕棿鍏堝悗椤哄簭锛屾椂闂存爣璇嗚秺灏忥紝鏃堕棿瓒婃棭銆?*鎸夌収璇ユ椂闂存彁绀洪『搴忕敓鎴愪簨浠舵弿杩般€傛墍鏈夊嚭鐜拌緝鏃╃殑浜嬩欢鏀惧墠闈紝杈冩櫄鐨勬斁鍚庨潰銆?*鍦ㄧ敓鎴愮殑鎬荤粨鏂囨湰涓簲褰撳湪鐩稿簲鐨勬枃鏈浣撶幇杩欎釜鏃堕棿鏍囪瘑銆傚鏋滄妸鏉ヨ嚜涓や釜鏃堕棿鐨勫彞瀛怺0]鍜孾1]鍚堝苟涓轰竴鍙ヨ瘽锛屽垯杩欏彞璇濈殑鏈熬鍙互鏍囪涓篬0,1]銆?8. 纭繚浜嬪疄鐨勫噯纭€э紝涓嶈寮鸿缂栭€犲洜鏋滐紝渚嬪涓嶈鎶夾鍘熷洜璇存垚B鍘熷洜銆?
杈撳叆锛?summary_S2_caption:
{summary_s2_caption}

implicit_info:
{implicit_info}
""".strip()


def summarize_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        input_path,
        output_dir,
        model,
        api_key,
        base_url,
        target_chars,
        source_chars,
        total_source_chars,
        final_target_chars,
        file_count,
    ) = task

    file_name = os.path.basename(input_path)
    save_path = os.path.join(output_dir, file_name)
    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    data = load_json(input_path)
    summary_s2_caption, implicit_info, merged_summary_s2 = get_summary_fields(data)
    prompt = build_prompt(summary_s2_caption, implicit_info, target_chars)
    client = OpenAI(api_key=api_key, base_url=base_url)
    raw_output = call_llm(client, model, prompt)
    summary_s4 = parse_plain_text_output(raw_output)
    
    merged_summary_s2['merged_summary_s2_path'] = input_path

    out = {
        "summary_S4": summary_s4,
        "S3": merged_summary_s2,
        "input_info_summary_S4": {
            "input_file_path": input_path,
            "input_file_name": file_name,
            "model": model,
            "target_chars": target_chars,
            "source_chars": source_chars,
            "total_source_chars_W0": total_source_chars,
            "final_target_chars_W": final_target_chars,
            "json_file_count": file_count,
            "prompt_full": prompt,
            "raw_model_output": raw_output,
        },
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="灏?step1 鐨?merged_summary_S2 鍘嬬缉鎬荤粨涓?S4銆?)
    parser.add_argument("--input-dir", type=str, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest")
    parser.add_argument("--target-total-chars", type=int, default=60000)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="LLM API key锛屼紭鍏堝缓璁€氳繃鐜鍙橀噺 OPENAI_API_KEY 鎻愪緵銆?,
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL", "https://api.vectorengine.ai/v1"),
        help="LLM API base URL銆?,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("缂哄皯 API key锛岃閫氳繃 --api-key 鎴栫幆澧冨彉閲?OPENAI_API_KEY 鎻愪緵銆?)

    resolved_input_dir = resolve_input_dir(args.input_dir, args.model)
    json_files = list_json_files(resolved_input_dir)
    if not json_files:
        raise FileNotFoundError(f"杈撳叆鐩綍涓嬫湭鎵惧埌 json 鏂囦欢: {resolved_input_dir}")

    file_infos: List[Dict[str, Any]] = []
    total_source_chars = 0
    for path in json_files[: args.batch_limit] if args.batch_limit else json_files:
        data = load_json(path)
        summary_s2_caption, implicit_info, _ = get_summary_fields(data)
        source_chars = count_chars(summary_s2_caption) + count_chars(implicit_info)
        total_source_chars += source_chars
        file_infos.append(
            {
                "input_path": path,
                "file_name": os.path.basename(path),
                "source_chars": source_chars,
            }
        )

    file_count = len(file_infos)
    if total_source_chars <= 0:
        raise ValueError("鎵€鏈夎緭鍏ユ枃浠剁殑 summary_S2_caption + implicit_info 鎬诲瓧鏁颁负 0銆?)

    # 鐢ㄦ埛缁欏嚭鐨勫帇缂╂瘮瀹氫箟涓?R=W0/W銆傝嫢鐩存帴浣跨敤 R*w_i 浼氭斁澶ф枃鏈紝
    # 瀹為檯鍒嗛厤鐩爣瀛楁暟閲囩敤 w_i/R = w_i*W/W0锛屼娇鎬荤洰鏍囧瓧鏁版帴杩?W銆?    compression_ratio = total_source_chars / args.target_total_chars
    for info in file_infos:
        target_chars = max(1, int(round(info["source_chars"] / compression_ratio)))
        info["target_chars"] = target_chars

    output_dir = os.path.join(args.output_dir, f"target_total_chars_{args.target_total_chars}", args.model)
    os.makedirs(get_long_path(output_dir), exist_ok=True)

    tasks = [
        (
            info["input_path"],
            output_dir,
            args.model,
            args.api_key,
            args.base_url,
            info["target_chars"],
            info["source_chars"],
            total_source_chars,
            args.target_total_chars,
            file_count,
        )
        for info in file_infos
    ]

    with Pool(args.pool_size) as pool:
        pool.map(summarize_one, tasks)
    # for task in tasks:
    #     summarize_one(task)

    stats = {
        "resolved_input_dir": resolved_input_dir,
        "output_dir": output_dir,
        "model": args.model,
        "json_file_count": file_count,
        "total_source_chars_W0": total_source_chars,
        "final_target_chars_W": args.target_total_chars,
        "compression_ratio_R": compression_ratio,
        "avg_target_chars": sum(info["target_chars"] for info in file_infos) / file_count,
        "files": file_infos,
    }
    dump_json(os.path.join(output_dir, "_stats.json"), stats)

    print(f"resolved_input_dir: {resolved_input_dir}")
    print(f"json_file_count: {file_count}")
    print(f"total_source_chars_W0: {total_source_chars}")
    print(f"final_target_chars_W: {args.target_total_chars}")
    print(f"compression_ratio_R: {compression_ratio}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()
