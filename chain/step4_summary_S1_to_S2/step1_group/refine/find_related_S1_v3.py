import os
import re
import sys
from typing import Any, Dict, List, Set

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)

import find_related_S1_v2 as base


def normalize_caption_id_list_v3(raw_caption_id: Any, valid_ids: Set[int]) -> List[int]:
    if isinstance(raw_caption_id, list):
        values = raw_caption_id
    elif raw_caption_id in (None, ""):
        values = []
    else:
        values = [raw_caption_id]

    normalized: List[int] = []
    for value in values:
        if isinstance(value, int):
            if value in valid_ids:
                normalized.append(value)
            continue

        value_str = str(value).strip()
        if not value_str:
            continue

        if value_str.isdigit():
            value_int = int(value_str)
            if value_int in valid_ids:
                normalized.append(value_int)
            continue

        for match in re.findall(r"\d+", value_str):
            value_int = int(match)
            if value_int in valid_ids:
                normalized.append(value_int)

    return sorted(set(normalized))


def normalize_related_items_v3(parsed_obj: Any, valid_ids: Set[int]) -> List[Dict[str, Any]] | None:
    if not isinstance(parsed_obj, list):
        return None

    out: List[Dict[str, Any]] = []
    for item in parsed_obj:
        if not isinstance(item, dict):
            continue

        caption_id = normalize_caption_id_list_v3(item.get("caption_id", []), valid_ids)
        if not caption_id:
            continue

        title = item.get("title", "")
        if title is None:
            title = ""
        summary_brief = item.get("summary_brief", "")
        if summary_brief is None:
            summary_brief = ""

        out.append(
            {
                "caption_id": caption_id,
                "title": str(title),
                "summary_brief": str(summary_brief),
            }
        )
    return out


base.normalize_caption_id_list = normalize_caption_id_list_v3
base.normalize_related_items = normalize_related_items_v3


if __name__ == "__main__":
    base.main()
