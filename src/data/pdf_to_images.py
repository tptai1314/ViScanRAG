"""Render source Vietnamese PDFs into clean page images and export a manifest CSV.

Usage:
    python -m src.data.pdf_to_images --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import yaml
from tqdm import tqdm


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def render_pdfs(cfg: dict[str, Any]) -> None:
    raw_dir = Path(cfg["paths"]["raw_pdfs_dir"])
    clean_dir = Path(cfg["paths"]["pages_dir"]) / "clean"
    manifest_path = Path(cfg["paths"]["manifest_file"])

    clean_dpi = int(cfg["rendering"]["clean_dpi"])
    max_pages = int(cfg["rendering"].get("max_pages_per_doc", 0))
    img_fmt = cfg["rendering"].get("image_format", "png")
    domains = cfg.get("domains", ["finance", "legal", "textbook"])

    clean_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_entries: list[tuple[str, Path]] = []
    for domain in domains:
        domain_dir = raw_dir / domain
        if not domain_dir.exists():
            continue
        for pdf_path in sorted(domain_dir.glob("*.pdf")):
            pdf_entries.append((domain, pdf_path))

    if not pdf_entries:
        print(
            f"[WARN] No PDFs found under {raw_dir}. "
            f"Place PDFs in {raw_dir}/<domain>/ ({', '.join(domains)})."
        )
        return

    rows: list[dict[str, Any]] = []
    total_pages = 0

    for domain, pdf_path in tqdm(pdf_entries, desc="Rendering PDFs"):
        doc_id = f"{domain}_{pdf_path.stem}"
        doc_out_dir = clean_dir / doc_id
        doc_out_dir.mkdir(parents=True, exist_ok=True)

        with fitz.open(pdf_path) as doc:
            num_pages = len(doc)
            pages_to_render = (
                min(num_pages, max_pages) if max_pages > 0 else num_pages
            )

            for page_idx in range(pages_to_render):
                page_num = page_idx + 1
                page = doc[page_idx]
                pix = page.get_pixmap(dpi=clean_dpi, alpha=False)
                out_file = doc_out_dir / f"page_{page_num:03d}.{img_fmt}"
                pix.save(str(out_file))

                # Extract born-digital text (useful as clean reference for DER/CER)
                ref_text = page.get_text("text").strip()
                txt_file = doc_out_dir / f"page_{page_num:03d}.txt"
                txt_file.write_text(ref_text, encoding="utf-8")

                rows.append(
                    {
                        "doc_id": doc_id,
                        "domain": domain,
                        "source_pdf": str(pdf_path).replace("\\", "/"),
                        "page_num": page_num,
                        "total_doc_pages": num_pages,
                        "clean_image": str(out_file).replace("\\", "/"),
                        "width": pix.width,
                        "height": pix.height,
                        "has_embedded_text": len(ref_text) > 20,
                    }
                )
                total_pages += 1

    fieldnames = [
        "doc_id",
        "domain",
        "source_pdf",
        "page_num",
        "total_doc_pages",
        "clean_image",
        "width",
        "height",
        "has_embedded_text",
    ]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"[DONE] Rendered {total_pages} pages from {len(pdf_entries)} PDFs "
        f"at {clean_dpi} DPI -> {manifest_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDFs to clean page images.")
    parser.add_argument(
        "--config", default="configs/experiment.yaml", help="Path to YAML config."
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    render_pdfs(cfg)


if __name__ == "__main__":
    main()
