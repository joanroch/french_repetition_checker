#!/usr/bin/env python3
"""Compare un manuscrit avec un texte de source (OURS) phrase par phrase.

Transformation:
- remplace chaque nom et verbe par son lemme
- remplace chaque pronom par son cgram
- supprime toute ponctuation, sauf les points

Analyse:
- pour chaque phrase du manuscrit transformé, cherche une phrase identique
  dans le texte de l'OURS transformé

Sortie:
- page HTML avec manuscrit original à gauche
- correspondances exactes par phrases à droite
- statistiques de réutilisation en haut
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from lexicon_loader import Lexicon
from word_classifier import WordClassifier, WordClassification

WORD_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ']+|[.]", re.UNICODE)
APOSTROPHE_RE = re.compile(r"[’‘`´′]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=\.)\s+")
STRONG_SENTENCE_SPLIT_RE = re.compile(r"[:;—]")

NOUN_TAGS = ('NOM', 'NOM:')
VERB_TAGS = ('VER', 'AUX')
ADJ_PREFIX = 'ADJ'
PRONOUN_PREFIX = 'PRO:'


def normalize_apostrophes(text: str) -> str:
    return APOSTROPHE_RE.sub("'", text)


def escape_html(text: str) -> str:
    return (text.replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;'))


class TextTransformer:
    def __init__(self, classifier: WordClassifier):
        self.classifier = classifier
        self.cache: Dict[str, str] = {}

    def _map_token(self, token: str) -> str:
        normalized = normalize_apostrophes(token)
        lower = normalized.lower()

        if lower in self.cache:
            return self.cache[lower]

        classification = self.classifier.classify_word(normalized, case_sensitive=False, disambiguate_by_frequency=True)
        result = lower

        if classification.status == WordClassification.CLASSIFIED and classification.cgram:
            cgram = classification.cgram

            if cgram.startswith(PRONOUN_PREFIX):
                result = cgram
            elif any(cgram == tag or cgram.startswith(tag) for tag in NOUN_TAGS):
                if classification.entry and getattr(classification.entry, 'lemme', None):
                    result = classification.entry.lemme.lower()
            elif any(cgram == tag or cgram.startswith(tag) for tag in VERB_TAGS):
                if classification.entry and getattr(classification.entry, 'lemme', None):
                    result = classification.entry.lemme.lower()
            elif cgram.startswith(ADJ_PREFIX):
                if classification.entry and getattr(classification.entry, 'lemme', None):
                    result = classification.entry.lemme.lower()
            else:
                result = ''

        self.cache[lower] = result
        return result

    def transform_text(self, text: str) -> str:
        text = normalize_apostrophes(text)
        tokens = WORD_TOKEN_RE.findall(text)
        transformed_tokens: List[str] = []

        for token in tokens:
            if token == '.':
                transformed_tokens.append('.')
                continue

            subwords = [w for w in token.split("'") if w]
            for subword in subwords:
                if not subword:
                    continue
                mapped = self._map_token(subword)
                if mapped:
                    transformed_tokens.append(mapped)

        transformed = ' '.join(transformed_tokens)
        transformed = re.sub(r'\s+\.', '.', transformed)
        transformed = re.sub(r'\s+', ' ', transformed).strip()
        return transformed

    def split_sentences(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []

        sentences: List[str] = []
        for sentence in SENTENCE_SPLIT_RE.split(text):
            for segment in STRONG_SENTENCE_SPLIT_RE.split(sentence):
                segment = segment.strip()
                if segment:
                    sentences.append(segment)

        return sentences

    def transform_and_split(self, text: str) -> List[str]:
        sentences = self.split_sentences(text)
        return [self.transform_text(sentence) for sentence in sentences]


def load_text(path: Path) -> str:
    return path.read_text(encoding='utf-8')


def split_original_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []

    sentences: List[str] = []
    for sentence in SENTENCE_SPLIT_RE.split(text):
        for segment in STRONG_SENTENCE_SPLIT_RE.split(sentence):
            segment = segment.strip()
            if segment:
                sentences.append(segment)

    return sentences


def build_source_index(source_sentences: List[str]) -> Dict[str, List[int]]:
    index: Dict[str, List[int]] = defaultdict(list)
    for idx, sentence in enumerate(source_sentences):
        if sentence:
            index[sentence].append(idx)
    return index


def find_exact_matches(source_sentences: List[str], dest_sentences: List[str]) -> List[Dict]:
    index = build_source_index(source_sentences)
    matches: List[Dict] = []

    for dest_idx, dest_sentence in enumerate(dest_sentences):
        if not dest_sentence:
            continue

        source_indices = index.get(dest_sentence)
        if source_indices:
            for src_idx in source_indices:
                matches.append({
                    'src_idx': src_idx,
                    'dest_idx': dest_idx,
                    'sentence': dest_sentence,
                    'match_type': 'exact',
                })
            continue

        for src_idx, src_sentence in enumerate(source_sentences):
            if dest_sentence in src_sentence:
                matches.append({
                    'src_idx': src_idx,
                    'dest_idx': dest_idx,
                    'sentence': dest_sentence,
                    'match_type': 'contained',
                })

    return matches


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ']+", text, re.UNICODE))


def highlight_diff_words(source: str, target: str) -> (str, str):
    """Return HTML for source and target sentences with differing words highlighted."""
    import difflib

    token_re = re.compile(r"\s+|[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ']+|[^\sA-Za-zÀ-ÖØ-öø-ÿœŒæÆ']+", re.UNICODE)
    source_tokens = token_re.findall(source)
    target_tokens = token_re.findall(target)

    matcher = difflib.SequenceMatcher(None, source_tokens, target_tokens)
    source_html_parts = []
    target_html_parts = []

    for opcode, i1, i2, j1, j2 in matcher.get_opcodes():
        if opcode == 'equal':
            for token in source_tokens[i1:i2]:
                source_html_parts.append(escape_html(token))
            for token in target_tokens[j1:j2]:
                target_html_parts.append(escape_html(token))
        else:
            if opcode in ('replace', 'delete'):
                for token in source_tokens[i1:i2]:
                    if token.isspace():
                        source_html_parts.append(escape_html(token))
                    else:
                        source_html_parts.append(f"<span class='word-diff source'>{escape_html(token)}</span>")
            if opcode in ('replace', 'insert'):
                for token in target_tokens[j1:j2]:
                    if token.isspace():
                        target_html_parts.append(escape_html(token))
                    else:
                        target_html_parts.append(f"<span class='word-diff target'>{escape_html(token)}</span>")

    return ''.join(source_html_parts), ''.join(target_html_parts)


def generate_html_report(
    manuscript_original: str,
    source_original: str,
    dest_sentences: List[str],
    src_sentences: List[str],
    matches: List[Dict],
    output_path: Path,
    manuscript_path: Path,
    source_path: Path,
) -> None:
    matched_dest = {m['dest_idx'] for m in matches}
    matched_src = {m['src_idx'] for m in matches}
    total_dest = len(dest_sentences)
    total_src = len(src_sentences)
    matched_dest_count = len(matched_dest)
    matched_src_count = len(matched_src)

    total_dest_words = count_words(manuscript_original)
    matched_dest_words = sum(count_words(dest_sentences[idx]) for idx in sorted(matched_dest))
    reuse_percent_sentences = (matched_dest_count / total_dest * 100) if total_dest else 0.0
    reuse_percent_words = (matched_dest_words / total_dest_words * 100) if total_dest_words else 0.0

    html = [
        '<!DOCTYPE html>',
        '<html lang="fr">',
        '<head>',
        '  <meta charset="UTF-8">',
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">',
        f'  <title>Réutilisation de OURS dans manuscrit</title>',
        '  <style>',
        '    body { margin: 0; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif; background:#f5f7fb; color:#111; }',
        '    .page { display:grid; grid-template-rows:auto 1fr; min-height:100vh; }',
        '    .header { background:#1f2937; color:#fff; padding:24px 28px; }',
        '    .header h1 { margin:0 0 12px; font-size:1.6rem; }',
        '    .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }',
        '    .stat-card { background:#111827; border-radius:14px; padding:14px 18px; }',
        '    .stat-card strong { display:block; font-size:1.4rem; color:#fff; }',
        '    .stat-card span { color:#d1d5db; font-size:0.92rem; }',
        '    .content { display:grid; grid-template-columns:1fr; gap:0; padding:22px 28px; }',
        '    .grid-header { display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-bottom:18px; }',
        '    .column-title { background:#eef2ff; padding:16px 20px; border-radius:16px; font-weight:700; }',
        '    .pairs { display:grid; gap:12px; }',
        '    .pair-row { display:grid; grid-template-columns:1fr 1fr; gap:18px; align-items:start; padding:16px 18px; background:#fff; border-radius:18px; box-shadow:0 10px 24px rgba(15,23,42,.05); }',
        '    .left-cell, .right-cell { min-width:0; }',
        '    .sentence { margin-bottom:0; line-height:1.65; }',
        '    .sentence.matched { background:#e0f2fe; border-left:4px solid #2563eb; padding:10px 14px; border-radius:10px; }',
        '    .sentence.unmatched { opacity:.78; padding:10px 14px; border-radius:10px; }',
        '    .sentence-index { display:inline-block; min-width:34px; font-weight:700; color:#2563eb; margin-right:10px; }',
        '    .match-ref { display:inline-block; margin-left:12px; padding:2px 6px; background:#dbeafe; color:#1e40af; border-radius:999px; font-size:0.9rem; }',
        '    .match-text { padding:12px 14px; border-radius:12px; background:#fff; margin-bottom:10px; }',
        '    .match-text.target { border:1px solid #c7d2fe; background:#eef2ff; }',
        '    .word-diff.source { background:#fde68a; color:#92400e; border-radius:5px; padding:2px 4px; }',
        '    .word-diff.target { background:#bfdbfe; color:#1e3a8a; border-radius:5px; padding:2px 4px; }',
        '    .footer { padding:0 28px 24px; font-size:0.9rem; color:#475569; }',
        '    @media (max-width: 960px) { .content { grid-template-columns:1fr; } .pair-row { grid-template-columns:1fr; } }',
        '  </style>',
        '</head>',
        '<body>',
        '  <div class="page">',
        '    <section class="header">',
        '      <h1>Analyse de réutilisation : manuscrit vs OURS</h1>',
        '      <div class="stats">',
        f'        <div class="stat-card"><strong>{total_dest}</strong><span>phrases manuscrit</span></div>',
        f'        <div class="stat-card"><strong>{matched_dest_count}</strong><span>phrases réutilisées</span></div>',
        f'        <div class="stat-card"><strong>{reuse_percent_sentences:.1f}%</strong><span>couverture phrase</span></div>',
        f'        <div class="stat-card"><strong>{matched_dest_words}</strong><span>mots dans phrases réutilisées</span></div>',
        f'        <div class="stat-card"><strong>{reuse_percent_words:.1f}%</strong><span>couverture mots</span></div>',
        '      </div>',
        '      <div style="margin-top:16px; color:#d1d5db; font-size:0.95rem;">',
        f'        Manuscrit : <strong>{escape_html(str(manuscript_path))}</strong> · OURS : <strong>{escape_html(str(source_path))}</strong>',
        '      </div>',
        '    </section>',
    ]

    original_dest_sentences = split_original_sentences(manuscript_original)
    original_src_sentences = split_original_sentences(source_original)
    dest_lookup = defaultdict(list)
    for match in matches:
        dest_lookup[match['dest_idx']].append(match['src_idx'])

    html.extend([
        '    <section class="content">',
        '      <div class="grid-header">',
        '        <div class="column-title">Manuscrit (texte original)</div>',
        '        <div class="column-title">OURS correspondant</div>',
        '      </div>',
        '      <div class="pairs">',
    ])

    for idx, sentence in enumerate(original_dest_sentences):
        css = 'matched' if idx in matched_dest else 'unmatched'
        right_content = ''
        if idx in dest_lookup:
            row_matches = [m for m in sorted(matches, key=lambda m: m['src_idx']) if m['dest_idx'] == idx]
            for match in row_matches:
                src_refs = str(match['src_idx'] + 1)
                match_label = 'Exacte' if match.get('match_type') == 'exact' else 'Incluse'
                src_sentence = original_src_sentences[match['src_idx']]
                _, src_highlighted = highlight_diff_words(sentence, src_sentence)
                right_content += (
                    f'<div class="match-text target">'
                    f'<span class="match-ref">OURS #{src_refs} ({match_label})</span> {src_highlighted}</div>'
                )
        else:
            right_content = '<div class="match-text target" style="opacity:0.55;">Aucune correspondance</div>'

        html.extend([
            '      <div class="pair-row">',
            f'        <div class="left-cell sentence {css}">{escape_html(sentence)}</div>',
            f'        <div class="right-cell">{right_content}</div>',
            '      </div>',
        ])

    html.extend([
        '      </div>',
        '    </section>',
        '    <footer class="footer">',
        '      Rapport généré automatiquement par find_ours_reuse.py',
        '    </footer>',
        '  </div>',
        '</body>',
        '</html>',
    ])

    output_path.write_text('\n'.join(html), encoding='utf-8')
    print(f'Rapport généré : {output_path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Comparer un manuscrit avec OURS phrase par phrase.')
    parser.add_argument('manuscript', type=Path, help='Chemin du manuscrit à analyser')
    parser.add_argument('source', type=Path, help='Chemin du texte OURS')
    parser.add_argument('--lexicon', type=Path, default=Path('data/OpenLexicon.tsv'), help='Chemin du fichier lexique TSV')
    parser.add_argument('--output', type=Path, default=Path('reuse_report.html'), help='Chemin du rapport HTML de sortie')
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.manuscript.exists():
        print(f"Erreur : fichier manuscrit introuvable : {args.manuscript}")
        return 1
    if not args.source.exists():
        print(f"Erreur : fichier source introuvable : {args.source}")
        return 1
    if not args.lexicon.exists():
        print(f"Erreur : fichier lexique introuvable : {args.lexicon}")
        return 1

    manuscript_original = load_text(args.manuscript)
    source_original = load_text(args.source)

    lexicon = Lexicon(str(args.lexicon))
    classifier = WordClassifier(lexicon)
    transformer = TextTransformer(classifier)

    dest_transformed_sentences = transformer.transform_and_split(manuscript_original)
    src_transformed_sentences = transformer.transform_and_split(source_original)

    matches = find_exact_matches(src_transformed_sentences, dest_transformed_sentences)

    generate_html_report(
        manuscript_original=manuscript_original,
        source_original=source_original,
        dest_sentences=dest_transformed_sentences,
        src_sentences=src_transformed_sentences,
        matches=matches,
        output_path=args.output,
        manuscript_path=args.manuscript,
        source_path=args.source,
    )

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
