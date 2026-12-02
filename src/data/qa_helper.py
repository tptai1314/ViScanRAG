"""Generate candidate Vietnamese QA pairs from clean page images using Gemini 2.5 Flash.

Outputs a candidate JSONL file for human review/editing to build the final
150-question gold benchmark (`data/annotations/qa_150.jsonl`).

Usage:
    set GEMINI_API_KEY=...
    python -m src.data.qa_helper --config configs/experiment.yaml --num-per-doc 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from tqdm import tqdm

PROMPT_TEMPLATE = """Bạn là chuyên gia xây dựng bộ dữ liệu đánh giá Multimodal RAG tiếng Việt (ViScanRAG).
Hãy quan sát trang tài liệu tiếng Việt đính kèm và tạo đúng 1 câu hỏi QA chất lượng cao thuộc loại: `{q_type}`.

Quy định phân loại:
- `text`: Hỏi thông tin chi tiết trong đoạn văn bản, điều khoản, tên riêng, số hiệu văn bản.
- `table`: Hỏi số liệu, so sánh hoặc tra cứu giá trị cụ thể trong bảng biểu.
- `chart`: Hỏi thông tin từ biểu đồ, sơ đồ, hình vẽ hoặc bố cục trực quan (nhiều cột, hộp ghi chú).

Yêu cầu bắt buộc:
1. Câu hỏi và câu trả lời bằng tiếng Việt, ngắn gọn, chính xác, CHỈ dựa trên nội dung trang này.
2. Không tạo câu hỏi có thể trả lời bằng kiến thức nền mà không cần nhìn trang tài liệu.
3. Nếu trang không chứa nội dung phù hợp với loại `{q_type}`, trả về `{"skip": true}`.
4. Trả về đúng định dạng JSON (không thêm markdown thừa):
{
  "skip": false,
  "question": "...",
  "answer": "..."
}
"""


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_candidates(
    cfg: dict[str, Any], num_per_doc: int = 4, out_file: str | None = None
) -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY before running qa_helper."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model_name = cfg["generation"]["model"]

    manifest_path = Path(cfg["paths"]["manifest_file"])
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run pdf_to_images first."
        )

    out_path = Path(
        out_file or (Path(cfg["paths"]["annotations_dir"]) / "qa_candidates.jsonl")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    docs: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            docs[row["doc_id"]].append(row)

    q_types = ["text", "table", "chart"]
    written = 0
    idx_counter = 1

    with open(out_path, "w", encoding="utf-8") as fout:
        for doc_id, pages in tqdm(docs.items(), desc="Generating QA candidates"):
            sampled_pages = pages[:num_per_doc]
            for i, page_row in enumerate(sampled_pages):
                q_type = q_types[(idx_counter + i) % len(q_types)]
                img = Image.open(page_row["clean_image"])
                prompt = PROMPT_TEMPLATE.replace("{q_type}", q_type)

                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[prompt, img],
                        config=types.GenerateContentConfig(
                            temperature=0.2,
                            response_mime_type="application/json",
                        ),
                    )
                    data = json.loads(resp.text)
                except Exception as exc:
                    print(f"[WARN] Failed on {doc_id} p.{page_row['page_num']}: {exc}")
                    continue

                if data.get("skip"):
                    continue

                record = {
                    "qid": f"{page_row['domain'][:3]}_{idx_counter:03d}",
                    "doc_id": doc_id,
                    "domain": page_row["domain"],
                    "q_type": q_type,
                    "question": data.get("question", "").strip(),
                    "answer": data.get("answer", "").strip(),
                    "evidence_pages": [int(page_row["page_num"])],
                    "verified": False,
                }
                if record["question"] and record["answer"]:
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                    idx_counter += 1

    print(
        f"[DONE] Wrote {written} candidate QA pairs -> {out_path}. "
        "Review and curate into data/annotations/qa_150.jsonl."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate candidate Vietnamese QA pairs with Gemini."
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--num-per-doc", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate_candidates(cfg, num_per_doc=args.num_per_doc, out_file=args.out)


if __name__ == "__main__":
    main()
