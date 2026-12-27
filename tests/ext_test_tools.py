#!/usr/bin/env python3
"""ext_test_tools.py - Unit test suite for manuscript check scripts (Job TOOLS).

Tests:
1. Abstract counter (whitespace vs hyphen/en-dash splitting, limit 250)
2. Keyword counter (3-5 limit, semicolon/comma splitting)
3. Abbreviation extraction from abstract
4. Synthetic PDF float citation order (FLOAT BEFORE CITATION vs OK)
5. Synthetic PDF caption placement (table above body, figure below graphics)
6. Layout meter body-line equivalents and page fill calculations
7. Reference parser (cites vs bibitems, years, post-2016 share)
8. Number audit extraction and en-dash handling
9. Language audit (repeated words, double spaces, spelling variants)
10. Build submission safety checks (refusal of paper/ directory)
"""

import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import os
import re
import pytest
import fitz

from ops.tools.check_edas import check_abstract, check_keywords, check_citations_and_references
from ops.tools.check_floats import analyze_floats
from ops.tools.layout_meter import analyze_layout, USABLE_COL_HEIGHT_PT, BASELINE_PT
from ops.tools.number_audit import extract_body_numbers
from ops.tools.language_report import (
    check_repeated_words,
    check_double_spaces,
    check_spelling_variants_and_mix,
    check_sentences_length_and_fragments,
)
from ops.tools.build_submission import validate_safety


def test_abstract_counter_whitespace_and_hyphen():
    tex = r"""
    \begin{abstract}
    This state-of-the-art deep-learning framework evaluates satellite-image time-series models accurately.
    \end{abstract}
    """
    res = check_abstract(tex)
    assert res["words_ws"] < res["words_hyphen"]
    assert "PASS" in res["verdict"]

    # Test limit check (> 250 words)
    long_tex = r"\begin{abstract}" + " word" * 260 + r"\end{abstract}"
    res_long = check_abstract(long_tex)
    assert res_long["words_ws"] == 260
    assert "FAIL" in res_long["verdict"]


def test_keyword_counter():
    tex_ok = r"""
    \begin{IEEEkeywords}
    Deep learning, Crop phenology, Time series, Remote sensing.
    \end{IEEEkeywords}
    """
    res_ok = check_keywords(tex_ok)
    assert res_ok["count"] == 4
    assert res_ok["verdict"] == "PASS"

    # 2 keywords (FAIL)
    tex_few = r"\begin{IEEEkeywords} AI, Vision \end{IEEEkeywords}"
    res_few = check_keywords(tex_few)
    assert res_few["count"] == 2
    assert "FAIL" in res_few["verdict"]

    # 6 keywords (FAIL)
    tex_many = r"\begin{IEEEkeywords} A, B, C, D, E, F \end{IEEEkeywords}"
    res_many = check_keywords(tex_many)
    assert res_many["count"] == 6
    assert "FAIL" in res_many["verdict"]


def test_abbreviation_extractor():
    tex = r"""
    \begin{abstract}
    We propose CBA-PhenoNet with CNN and SICKLE benchmarks over NDVI time series.
    \end{abstract}
    """
    res = check_abstract(tex)
    assert "CBA" in res["abbreviations"]
    assert "CNN" in res["abbreviations"]
    assert "SICKLE" in res["abbreviations"]
    assert "NDVI" in res["abbreviations"]


def test_synthetic_pdf_float_citation_order(tmp_path):
    pdf_path = tmp_path / "synthetic_float_test.pdf"
    doc = fitz.open()

    # Page 1: Float caption placed BEFORE prose citation
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(fitz.Point(50, 100), "TABLE I\nTEST BENCHMARK RESULTS")
    p1.insert_text(fitz.Point(50, 150), "Model A 0.95\nModel B 0.90")
    p1.insert_text(fitz.Point(50, 300), "As shown in Table I, the model performs well.")

    # Page 2: Figure caption placed AFTER prose citation
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(fitz.Point(50, 100), "We illustrate the confusion matrix in Fig. 1.")
    p2.draw_rect(fitz.Rect(50, 150, 250, 250), color=(0, 0, 0), fill=(0.8, 0.8, 0.8))
    p2.insert_text(fitz.Point(50, 270), "Fig. 1. Synthetic confusion matrix diagram.")

    doc.save(pdf_path)
    doc.close()

    res = analyze_floats(pdf_path)
    res_dict = {r["id"]: r for r in res["results"]}

    assert "Table I" in res_dict
    assert res_dict["Table I"]["verdict"] == "FLOAT BEFORE CITATION"

    assert "Fig. 1" in res_dict
    assert res_dict["Fig. 1"]["verdict"] == "OK"


def test_synthetic_caption_relative_placement(tmp_path):
    pdf_path = tmp_path / "synthetic_caption_pos.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(fitz.Point(50, 100), "TABLE I\nSYNTHETIC TABLE")
    p1.insert_text(fitz.Point(50, 150), "Row 1 data values")
    doc.save(pdf_path)
    doc.close()

    res = analyze_floats(pdf_path)
    assert res["results"][0]["caption_placement_ok"] is True
    assert "ABOVE table body" in res["results"][0]["caption_placement"]


def test_layout_meter_body_lines(tmp_path):
    pdf_path = tmp_path / "synthetic_layout.pdf"
    doc = fitz.open()
    for _ in range(7):
        p = doc.new_page(width=612, height=792)
        p.insert_text(fitz.Point(50, 100), "Line 1 of content\nLine 2 of content")
    doc.save(pdf_path)
    doc.close()

    res = analyze_layout(pdf_path)
    assert res["total_pages"] == 7
    assert res["lines_to_remove_6_pages"] > 0
    assert res["lines_to_remove_5_pages"] > res["lines_to_remove_6_pages"]


def test_reference_parser():
    tex = r"""
    \cite{author2020, smith2015}
    \begin{thebibliography}{9}
    \bibitem{author2020} A. Author, "Deep learning," in CVPR, 2020, pp. 100-110.
    \bibitem{smith2015} B. Smith, "Old models," in ICML, 2015, pp. 20-30.
    \end{thebibliography}
    """
    res = check_citations_and_references(tex)
    assert res["total_cites"] == 2
    assert res["total_bibitems"] == 2
    assert len(res["missing_in_bib"]) == 0
    assert len(res["unused_in_bib"]) == 0
    assert res["post_2016_count"] == 1
    assert res["post_2016_share"] == 50.0


def test_number_audit_extraction(tmp_path):
    tex_path = tmp_path / "synthetic_numbers.tex"
    tex_content = r"""
    \documentclass{article}
    \begin{document}
    The accuracy was 90.6\% across 399 seasons with 73 steps.
    Between 2018--2022, the drop was 0.066 and cite \cite{savitzky1964}.
    \begin{thebibliography}{1}
    \bibitem{savitzky1964} A. Savitzky, 1964.
    \end{thebibliography}
    \end{document}
    """
    tex_path.write_text(tex_content, encoding="utf-8")
    tokens = extract_body_numbers(tex_path)
    tok_vals = [t[1] for t in tokens]
    assert "90.6%" in tok_vals
    assert "399" in tok_vals
    assert "73" in tok_vals
    assert "2018" in tok_vals
    assert "2022" in tok_vals
    assert "0.066" in tok_vals
    assert "1964" not in tok_vals


def test_language_auditor_rules():
    lines = [(1, "This is the the best model in tests.")]
    rep = check_repeated_words(lines)
    assert len(rep) == 1
    assert rep[0]["word"].lower() == "the"

    lines_dbl = [(2, "This has  two spaces between words.")]
    dbl = check_double_spaces(lines_dbl)
    assert len(dbl) == 1

    prose = "The labeling procedure uses labeling for datasets."
    res = check_spelling_variants_and_mix(prose)
    assert res["dialect_status"] == "CONSISTENT_US"


def test_build_submission_safety_refusal(tmp_path):
    paper_dir = Path("paper/dasa_revision")
    source_tex = Path("paper/submission/main.tex")
    with pytest.raises(ValueError, match="REFUSED: Build dir .* is under paper/"):
        validate_safety(source_tex, paper_dir)
