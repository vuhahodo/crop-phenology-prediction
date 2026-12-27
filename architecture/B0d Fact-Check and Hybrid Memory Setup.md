---
title: B0d Fact-Check and Hybrid Memory Setup
type: scan-summary
permalink: timeseries-final-crop-phenology/architecture/b0d-fact-check-and-hybrid-memory-setup
pinned: true
importance: 1.0
tags:
- b0d
- fact-check
- hybrid-memory
- gitnexus
---

# Ket qua Kiem dinh B0d va Thiet lap Bo nho Hybrid

## 1. Trang thai Kiem dinh Manuscript v2
- Hoan thanh va PASS toan bo 5 muc adversarial fact-check.
- Khong co su chenh lech co y nghia thong ke giua Standard Transformer va 6 bien the calendar-aware (min p_adj = 0.063343).
- XGBoost full-season dat 0.7477 +- 0.0000; RF full-season dat 0.7154 +- 0.0023.
- Xac nhan 4 pitfall thuc nghiem: Checkpoint reuse, Zero-DOY cloud dropout artifact, Milestone denominator (EOS N=234/399), va Double-Logistic boundary clamping.
- Thu muc trich dan References [1]-[15] da khoi phuc day du ten tac gia va tieu de, khop 100% ban goc.

## 2. He thong Hybrid Memory da ket noi
- GitNexus: Da index repo TimeSeries (crop-phenology-prediction: 17,821 nodes, 31,495 edges) va NLP (vietnamese-hate-speech-detection).
- Serena: San sang qua uvx voi role kiem tra symbol va AST thoi gian thuc.
- Basic Memory: Da dang ky cac project rieng biet (timeseries-final-crop-phenology, nlp-commerce-doctor, computervision-workplace-safety).

## Relations
- depends_on [[Playbook Van Hanh - MCP-CONFIG]]
- implements [[Kien Truc Hybrid Memory System]]