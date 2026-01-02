from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
import time

import pandas as pd


class LegalTextPreprocessor:
    def __init__(self, spacy_model: str = "en_core_web_sm", spacy_max_chars: int = 40_000):
        self.spacy_model = spacy_model
        self.spacy_max_chars = spacy_max_chars
        self._nlp = None

        self.citation_patterns = {
            # -------- US (existing) --------
            "us_reports": r"\b\d+\s+U\.S\.\s+\d+\b",
            "f_reporter": r"\b\d+\s+F\.(?:2d|3d|Supp\.)?\s*\d+\b",
            "sct": r"\b\d+\s+S\.Ct\.\s+\d+\b",
            "led": r"\b\d+\s+L\.Ed\.(?:2d|3d)?\s+\d+\b",
            "cfr": r"\b\d+\s+C\.F\.R\.\s+\d+(?:\.\d+)?\b",
            "usc": r"\b\d+\s+U\.S\.C\.\s+§\s*\d+(?:\w|-)*\b",
            "section": r"§\s*\d+(?:\.\d+)*",
            "case_v": r"\b[A-Z][A-Za-z&.\-']+(?:\s+[A-Z][A-Za-z&.\-']+){0,5}\s+v\.\s+[A-Z][A-Za-z&.\-']+(?:\s+[A-Z][A-Za-z&.\-']+){0,5}\b",


            # -------- AU / common law reporters --------
            # Neutral citations like: [2007] FCAFC 170, [2000] HCA 12, [1999] FCA 1821
            "neutral_citation": r"\[\d{4}\]\s+[A-Z][A-Z0-9]{1,10}\s+\d+\b",

        # Bracketed report citations like: [2000] 202 CLR 45
            "bracketed_report": r"\[\d{4}\]\s+\d+\s+(?:CLR|ALR|FCR|NSWLR|VR)\s+\d+\b",

            # Unbracketed report citations like: 169 ALR 1, 159 FCR 359, 202 CLR 45
            "report_citation": r"\b\d+\s+(?:CLR|ALR|FCR|NSWLR|VR)\s+\d+\b",

            # -------- UK / Canada neutral (optional but helps “most types”) --------
            # e.g., [2019] UKSC 1, [2018] EWCA Civ 123, [2020] EWHC 100 (Admin)
            "uk_neutral": r"\[\d{4}\]\s+(?:UKSC|UKHL|EWCA\s+(?:Civ|Crim)|EWHC)\s+\d+\b",
            "paren_report": r"\(\d{4}\)\s+\d+\s+(?:CLR|ALR|FCR|NSWLR|VR)\s+\d+\b",

            # e.g., 2010 SCC 12, 2008 ONCA 123
            "ca_neutral": r"\b\d{4}\s+(?:SCC|ONCA|BCCA|ABCA)\s+\d+\b",
        }


        self.boilerplate_regexes = [
            r"\bIT\s+IS\s+SO\s+ORDERED\b",
            r"\bMEMORANDUM\s+AND\s+ORDER\b",
            r"\bORDERED\s+AND\s+ADJUDGED\b",
            r"\bThis\s+matter\s+comes\s+before\s+the\s+Court\b",
            r"\bFor\s+the\s+reasons\s+set\s+forth\b",
            r"\bDISSENTING\s+OPINION\b|\bCONCURRING\s+OPINION\b",
        ]

        self._abbr_map = {
            "u.s.": "<US>",
            "s.ct.": "<SCT>",
            "l.ed.": "<LED>",
            "f.2d": "<F2D>",
            "f.3d": "<F3D>",
            "v.": "<V>",
            "e.g.": "<EG>",
            "i.e.": "<IE>",
        }

    def _lazy_load_spacy(self) -> None:
        if self._nlp is not None:
            return
        try:
            import spacy
            self._nlp = spacy.load(self.spacy_model)
        except Exception:
            self._nlp = None

    def normalize(self, text: str, normalize_whitespace: bool = True) -> str:
        if not isinstance(text, str):
            return ""
        t = text.replace("\r\n", "\n").replace("\r", "\n")
        t = re.sub(r"[ \t]+", " ", t)
        if normalize_whitespace:
            t = re.sub(r"\n{3,}", "\n\n", t)
            t = re.sub(r"\s{2,}", " ", t)
        return t.strip()

    def remove_boilerplate(self, text: str) -> str:
        t = text
        for rgx in self.boilerplate_regexes:
            t = re.sub(rgx, " ", t, flags=re.IGNORECASE)
        return re.sub(r"\s{2,}", " ", t).strip()

    def extract_citations(self, text: str) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for k, pat in self.citation_patterns.items():
            hits = re.findall(pat, text)
            if hits:
                out[k] = sorted(set(hits))
        return out

    def split_sentences(self, text: str) -> List[str]:
        low = text.lower()
        for ab, ph in self._abbr_map.items():
            low = low.replace(ab, ph)

        parts = re.split(r"(?<=[\.\?\!])\s+", low)

        inv = {v: k for k, v in self._abbr_map.items()}
        sents: List[str] = []
        for p in parts:
            for ph, ab in inv.items():
                p = p.replace(ph, ab)
            p = p.strip()
            if len(p) >= 2:
                sents.append(p)
        return sents

    def compute_stats(self, text: str, citations: Dict[str, List[str]]) -> Dict[str, float]:
        words = text.split()
        sents = self.split_sentences(text)

        n_words = len(words)
        n_sents = max(1, len(sents))
        avg_words_sent = n_words / n_sents

        total_cits = sum(len(v) for v in citations.values())
        citation_density = total_cits / max(1, n_words)

        return {
            "n_chars": float(len(text)),
            "n_words": float(n_words),
            "n_sentences": float(len(sents)),
            "avg_words_per_sentence": float(avg_words_sent),
            "total_citations": float(total_cits),
            "citation_density": float(citation_density),
        }

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        self._lazy_load_spacy()
        if self._nlp is None:
            return {"PERSON": [], "ORG": [], "GPE": []}

        doc = self._nlp(text[: self.spacy_max_chars])
        ents = {"PERSON": [], "ORG": [], "GPE": []}
        for e in doc.ents:
            if e.label_ in ents:
                ents[e.label_].append(e.text)
        for k in ents:
            ents[k] = sorted(set(ents[k]))[:50]
        return ents

    def preprocess_one(
        self,
        case_id: Any,
        case_title: str,
        case_text: str,
        remove_boilerplate: bool = True,
        normalize_whitespace: bool = True,
    ) -> Dict[str, Any]:
        t = self.normalize(case_text, normalize_whitespace=normalize_whitespace)
        if remove_boilerplate:
            t = self.remove_boilerplate(t)

        citations = self.extract_citations(t)
        stats = self.compute_stats(t, citations)
        entities = self.extract_entities(t)

        return {
            "case_id": case_id,
            "case_title": case_title if isinstance(case_title, str) else "",
            "cleaned_text": t,
            "citations": citations,
            "stats": stats,
            "entities": entities,
        }

    def preprocess_dataframe(
        self,
        df: pd.DataFrame,
        case_id_col: str,
        title_col: str,
        text_col: str,
        outcome_col: Optional[str] = None,
        remove_boilerplate: bool = True,
        normalize_whitespace: bool = True,
        log_every: int = 200,
    ) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        total = len(df)

        t0 = time.time()
        for i, (_, r) in enumerate(df.iterrows(), start=1):
            item = self.preprocess_one(
                case_id=r[case_id_col],
                case_title=r[title_col],
                case_text=r[text_col],
                remove_boilerplate=remove_boilerplate,
                normalize_whitespace=normalize_whitespace,
            )
            if outcome_col is not None:
                item["case_outcome"] = r[outcome_col]
            rows.append(item)

            if (i == 1) or (i % log_every == 0) or (i == total):
                elapsed = time.time() - t0
                rate = i / max(1e-9, elapsed)
                remaining = (total - i) / max(1e-9, rate)
                print(f"[preprocess] {i}/{total} rows | {rate:.2f} rows/s | ETA {remaining/60:.1f} min")

        out = pd.DataFrame(rows)

        # flatten stats into columns
        stats_df = pd.json_normalize(out["stats"])
        out = pd.concat([out.drop(columns=["stats"]), stats_df], axis=1)
        return out
