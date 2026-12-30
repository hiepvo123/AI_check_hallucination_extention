"""
Automatic Pipeline: Parse Scanned SGK PDF Files to Passages DB & Eval Dataset
================================================================================
Paper Alignment:
  - SAFE (Wei et al., 2024): Atomic Fact Extraction from Textbooks
  - Math Verification (Xia et al., 2024): Formula & Definition Harvesting
  - C-FedRAG (Addison et al., 2024): Multi-tier Confidential RAG Grounding

Engine: PyMuPDF (fitz) + RapidOCR (ONNX)
Input: seed_data/pdf_books/*.pdf
Output:
  1. SQLite local_database.db -> table `textbook_passages`
  2. thesis_output/eval_datasets/textbook_eval_sgk_real.json

Usage:
  python seed_data/parse_pdf_textbooks.py
"""

import os
import sys
import re
import json
import sqlite3
import pymupdf
import numpy as np
from rapidocr_onnxruntime import RapidOCR

# Configure system path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', 'nlp_engine'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from configs.config import DB_FILE

# Book mapping metadata
PDF_METADATA = {
    "sgk-ket-noi-tri-thuc-toan-10-tap-1.pdf": {
        "textbook_name": "Toán 10 - Tập 1 (Kết nối tri thức với cuộc sống)",
        "grade": "10",
        "publisher": "NXB Giáo dục Việt Nam"
    },
    "sach-giao-khoa-toan-10-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf": {
        "textbook_name": "Toán 10 - Tập 2 (Kết nối tri thức với cuộc sống)",
        "grade": "10",
        "publisher": "NXB Giáo dục Việt Nam"
    },
    "sach-giao-khoa-toan-11-tap-1-ket-noi-tri-thuc-voi-cuoc-song.pdf": {
        "textbook_name": "Toán 11 - Tập 1 (Kết nối tri thức với cuộc sống)",
        "grade": "11",
        "publisher": "NXB Giáo dục Việt Nam"
    },
    "sach-giao-khoa-toan-11-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf": {
        "textbook_name": "Toán 11 - Tập 2 (Kết nối tri thức với cuộc sống)",
        "grade": "11",
        "publisher": "NXB Giáo dục Việt Nam"
    },
    "sach-giao-khoa-toan-12-tap-1-ket-noi-tri-thuc-voi-cuoc-song.pdf": {
        "textbook_name": "Toán 12 - Tập 1 (Kết nối tri thức với cuộc sống)",
        "grade": "12",
        "publisher": "NXB Giáo dục Việt Nam"
    },
    "sach-giao-khoa-toan-12-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf": {
        "textbook_name": "Toán 12 - Tập 2 (Kết nối tri thức với cuộc sống)",
        "grade": "12",
        "publisher": "NXB Giáo dục Việt Nam"
    }
}


def _existing_texts(db_path: str) -> set:
    """Read existing passages to prevent duplicates."""
    if not os.path.isfile(db_path):
        return set()
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT text FROM textbook_passages").fetchall()
        return {r[0].strip() for r in rows}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def clean_line(text: str) -> str:
    """Clean OCR line artifacts."""
    text = text.strip()
    # Remove header/footer page numbers and noise
    if re.match(r'^\d+$', text):
        return ""
    if re.match(r'^Trang \d+$', text, re.I):
        return ""
    if "BỘ GIÁO DỤC VÀ ĐÀO TẠO" in text or "NXB GIÁO DỤC" in text:
        return ""
    return text


def extract_paragraphs_from_pdf(pdf_path: str, ocr_engine: RapidOCR, start_page: int = 5, max_pages: int | None = None) -> list[str]:
    """Render PDF pages and extract text paragraphs using RapidOCR."""
    doc = pymupdf.open(pdf_path)
    paragraphs = []
    
    total_pages = len(doc)
    end_page = total_pages if max_pages is None else min(total_pages, start_page + max_pages)
    
    for page_idx in range(start_page, end_page):
        page = doc.load_page(page_idx)
        # Render page to grayscale image for faster & high-accuracy OCR
        pix = page.get_pixmap(dpi=130, colorspace=pymupdf.csGRAY)
        img_bytes = pix.tobytes("png")
        
        ocr_res, _ = ocr_engine(img_bytes)
        if not ocr_res:
            continue
            
        page_lines = []
        for item in ocr_res:
            line_text = clean_line(item[1])
            if line_text:
                page_lines.append(line_text)
                
        # Group lines into atomic mathematical passages (sentences ending with . : ;)
        current_para = []
        for line in page_lines:
            current_para.append(line)
            if line.endswith(('.', ':', ';', '?', '!')) or len(' '.join(current_para)) > 200:
                para_text = ' '.join(current_para).strip()
                if len(para_text) >= 25:  # filter out short snippets
                    paragraphs.append(para_text)
                current_para = []
        if current_para:
            para_text = ' '.join(current_para).strip()
            if len(para_text) >= 25:
                paragraphs.append(para_text)
                
    doc.close()
    return paragraphs


def process_all_pdfs():
    pdf_dir = os.path.join(os.path.dirname(__file__), 'pdf_books')
    db_path = os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', DB_FILE)
    
    print("======================================================================")
    print("OCR Pipeline: Parsing 6 SGK PDFs (PyMuPDF + RapidOCR)")
    print("======================================================================")
    
    from textbook_verifier import TextbookPassageStore
    from nlp_engine.retriever import _load_embed_model
    _load_embed_model()
    
    store = TextbookPassageStore(db_path)
    existing = _existing_texts(db_path)
    print(f"Current passages in DB: {len(existing)}")
    
    ocr_engine = RapidOCR()
    total_added = 0
    extracted_eval_claims = []
    
    pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith('.pdf')]
    print(f"Found {len(pdf_files)} PDF files in {pdf_dir}")
    
    for filename in sorted(pdf_files):
        pdf_path = os.path.join(pdf_dir, filename)
        meta = PDF_METADATA.get(filename, {
            "textbook_name": filename.replace('.pdf', ''),
            "grade": "10",
            "publisher": "NXB Giáo dục Việt Nam"
        })
        
        print(f"\n[Processing] {filename} -> {meta['textbook_name']} ...")
        paras = extract_paragraphs_from_pdf(pdf_path, ocr_engine)
        print(f"  Extracted {len(paras)} candidate passages.")
        
        added_for_book = 0
        for p_text in paras:
            if p_text in existing:
                continue
            
            # Store in SQLite database
            store.add_passage(
                text=p_text,
                subject="Toán",
                grade=meta["grade"],
                textbook_name=meta["textbook_name"],
                publisher=meta["publisher"],
                tier=1,
                source_doc=filename
            )
            existing.add(p_text)
            added_for_book += 1
            total_added += 1
            
            # Generate evaluation claim candidate if it looks like a theorem/definition/formula
            if any(kw in p_text.lower() for kw in ["định lý", "định nghĩa", "tính chất", "công thức", "cho hàm số", "với mọi", "tồn tại"]):
                eval_id = f"tb_sgk_{len(extracted_eval_claims)+1:03d}"
                extracted_eval_claims.append({
                    "id": eval_id,
                    "claim": p_text,
                    "expected_label": "SUPPORTED",
                    "expected_hallucination": False,
                    "perturbation_type": "none",
                    "source_book": meta["textbook_name"]
                })
                
        print(f"  Inserted {added_for_book} new passages to DB.")
        
    print(f"\nTotal new passages inserted: {total_added}")
    print(f"Total passages in DB now: {store.count()}")
    
    # Save extracted evaluation claims dataset
    eval_dir = os.path.join(os.path.dirname(__file__), '..', 'thesis_output', 'eval_datasets')
    os.makedirs(eval_dir, exist_ok=True)
    eval_json_path = os.path.join(eval_dir, 'textbook_eval_sgk_real.json')
    
    with open(eval_json_path, 'w', encoding='utf-8') as f:
        json.dump(extracted_eval_claims, f, ensure_ascii=False, indent=2)
        
    print(f"Saved {len(extracted_eval_claims)} evaluation claims to {eval_json_path}")
    print("======================================================================")


if __name__ == "__main__":
    process_all_pdfs()
