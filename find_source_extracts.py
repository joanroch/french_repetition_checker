#!/usr/bin/env python3
"""
Script pour identifier les extraits d'Ours.txt qui ont été repris dans DNF.txt.

Utilise l'analyse des lemmes pour s'affranchir des variations grammaticales,
d'orthographe, etc. Les mots sont remplacés par leurs lemmes, sauf les pronoms
où on utilise la catégorie grammaticale (cgram).
"""

import re
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Set
from collections import defaultdict
import csv

from lexicon_loader import Lexicon
from word_classifier import WordClassifier, WordClassification


class TextSimplifier:
    """Classe pour simplifier les textes en remplaçant les mots par leurs lemmes."""
    
    def __init__(self, lexicon: Lexicon, custom_lexicon: Dict = None):
        """Initialise le simplificateur."""
        self.lexicon = lexicon
        self.classifier = WordClassifier(lexicon)
        self.classification_cache = {}
        
        # Intégrer le custom_lexicon si fourni
        if custom_lexicon:
            lexicon_words = lexicon.get_all_words_set()
            for word_lower, entry in custom_lexicon.items():
                ortho = entry['ortho'].strip()
                lexicon_words.add(ortho.lower())
            
            # Stocker les entrées personnalisées
            if not hasattr(lexicon, '_custom_entries'):
                lexicon._custom_entries = {}
            
            for word_lower, entry in custom_lexicon.items():
                ortho = entry['ortho'].strip()
                lexicon._custom_entries[ortho.lower()] = {
                    'ortho': ortho,
                    'lemme': entry['lemme'].strip(),
                    'cgram': entry['cgram'].strip()
                }
                
                # Pré-charger en cache
                self.classification_cache[ortho.lower()] = entry['lemme'].strip().lower()
    
    def _get_lemma(self, word: str) -> str:
        """Obtient le lemme d'un mot avec caching."""
        word_lower = word.lower()
        
        if word_lower in self.classification_cache:
            return self.classification_cache[word_lower]
        
        classification = self.classifier.classify_word(word, case_sensitive=False, 
                                                       disambiguate_by_frequency=True)
        
        result = word_lower
        
        if classification.status == WordClassification.CLASSIFIED:
            cgram = classification.cgram
            
            if cgram and cgram.startswith('PRO:'):
                result = f"[{cgram}]"
            elif classification.entry and hasattr(classification.entry, 'lemme'):
                result = classification.entry.lemme.lower()
        
        self.classification_cache[word_lower] = result
        return result
    
    def simplify_text(self, text: str) -> str:
        """Simplifie un texte en remplaçant les mots par leurs lemmes."""
        # Tokeniser par mots et ponctuation
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        
        simplified_tokens = []
        for token in tokens:
            # Ignorer la ponctuation pure
            if not re.search(r'\w', token, re.UNICODE):
                simplified_tokens.append(token)
                continue
            
            lemma = self._get_lemma(token)
            simplified_tokens.append(lemma)
        
        # Reconstruire et nettoyer
        result = ' '.join(simplified_tokens)
        result = re.sub(r'\s+', ' ', result).strip()
        return result.lower()
    
    def split_into_sentences(self, text: str) -> List[str]:
        """Divise un texte en phrases."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]


class SourceExtractFinder:
    """Classe pour trouver les extraits d'une source dans un texte de destination."""
    
    def __init__(self, source_text: str, dest_text: str, simplifier: TextSimplifier):
        """Initialise le chercheur d'extraits."""
        self.source_text = source_text
        self.dest_text = dest_text
        self.simplifier = simplifier
        
        # Pré-traiter les textes
        print("  Division en phrases...")
        self.source_sentences = simplifier.split_into_sentences(source_text)
        self.dest_sentences = simplifier.split_into_sentences(dest_text)
        
        print(f"  Source: {len(self.source_sentences)} phrases")
        print(f"  Destination: {len(self.dest_sentences)} phrases")
        
        # Simplifier les phrases
        print("  Simplification des phrases source...")
        self.source_simplified = []
        for i, s in enumerate(self.source_sentences):
            if (i + 1) % max(1, len(self.source_sentences) // 10) == 0:
                print(f"    {i + 1}/{len(self.source_sentences)}")
            self.source_simplified.append(simplifier.simplify_text(s))
        
        print("  Simplification des phrases destination...")
        self.dest_simplified = []
        for i, s in enumerate(self.dest_sentences):
            if (i + 1) % max(1, len(self.dest_sentences) // 10) == 0:
                print(f"    {i + 1}/{len(self.dest_sentences)}")
            self.dest_simplified.append(simplifier.simplify_text(s))
    
    def find_matches(self, min_similarity: float = 0.85, min_ngram_size: int = 5, 
                     min_phrase_length: int = 80) -> Dict:
        """
        Trouve les correspondances entre phrases destination et source.
        Inverse: cherche l'origine de chaque phrase de DNF dans Ours.
        
        Args:
            min_similarity: Score de similarité minimum (0.75 pour réduire le bruit)
            min_ngram_size: Taille minimale des n-grammes (4 pour phrases significatives)
            min_phrase_length: Longueur minimale des phrases en caractères
        """
        print("  Indexation des phrases source...")
        source_ngrams = self._build_ngram_index(self.source_simplified, min_ngram_size)
        
        matches = []
        
        # INVERSE: itérer sur les phrases destination
        for dst_idx, dst_simplified in enumerate(self.dest_simplified):
            dst_words = dst_simplified.split()
            dst_original = self.dest_sentences[dst_idx]
            
            # Filtrer les phrases trop courtes
            if len(dst_words) < min_ngram_size or len(dst_original) < min_phrase_length:
                continue
            
            dst_ngrams = self._extract_ngrams(dst_simplified, min_ngram_size)
            
            if not dst_ngrams:
                continue
            
            # Trouver les phrases source qui partagent des n-grammes
            candidate_sources = {}
            for ngram in dst_ngrams:
                if ngram in source_ngrams:
                    for src_idx in source_ngrams[ngram]:
                        candidate_sources[src_idx] = candidate_sources.get(src_idx, 0) + 1
            
            # Vérifier les correspondances
            best_match = None
            best_similarity = 0
            
            for src_idx in candidate_sources:
                src_simplified = self.source_simplified[src_idx]
                src_original = self.source_sentences[src_idx]
                
                # Filtrer les sources trop courtes aussi
                if len(src_original) < min_phrase_length:
                    continue
                
                if dst_simplified in src_simplified:
                    similarity = 1.0
                    match_type = 'exact'
                elif src_simplified in dst_simplified:
                    similarity = 1.0
                    match_type = 'exact'
                else:
                    similarity = self._calculate_similarity(src_simplified, dst_simplified)
                    match_type = 'partial'
                
                # Garder le meilleur match pour cette destination
                if similarity >= min_similarity and similarity > best_similarity:
                    best_similarity = similarity
                    best_match = {
                        'source_idx': src_idx,
                        'source_original': src_original,
                        'source_simplified': src_simplified,
                        'dest_idx': dst_idx,
                        'dest_original': dst_original,
                        'dest_simplified': dst_simplified,
                        'similarity': similarity,
                        'match_type': match_type
                    }
            
            if best_match:
                matches.append(best_match)
        
        return self._group_by_destination(matches)
    
    def _build_ngram_index(self, texts: List[str], min_size: int) -> Dict[str, List[int]]:
        """Construit un index de n-grammes des textes."""
        index = defaultdict(list)
        
        for text_idx, text in enumerate(texts):
            ngrams = self._extract_ngrams(text, min_size)
            for ngram in ngrams:
                if text_idx not in index[ngram]:
                    index[ngram].append(text_idx)
        
        return index
    
    def _extract_ngrams(self, text: str, min_size: int) -> Set[str]:
        """Extrait les n-grammes d'un texte."""
        words = text.split()
        ngrams = set()
        
        for n in [min_size, min_size + 1]:
            for i in range(len(words) - n + 1):
                ngram = ' '.join(words[i:i+n])
                ngrams.add(ngram)
        
        return ngrams
    
    def _calculate_similarity(self, source: str, dest: str) -> float:
        """Calcule le score de similarité Jaccard."""
        src_words = set(source.split())
        dst_words = set(dest.split())
        
        if not src_words or not dst_words:
            return 0.0
        
        intersection = len(src_words & dst_words)
        union = len(src_words | dst_words)
        
        return intersection / union if union > 0 else 0.0
    
    def _group_by_destination(self, matches: List[Dict]) -> Dict:
        """Groupe les correspondances par indice de destination (ordre de DNF)."""
        if not matches:
            return {'matches': [], 'total_matches': 0}
        
        # Trier par index destination
        matches.sort(key=lambda m: m['dest_idx'])
        
        return {
            'matches': matches,
            'total_matches': len(matches)
        }


def group_matches_into_runs(matches: List[Dict], tolerance: int = 2) -> List[Dict]:
    """
    Groupe les correspondances en séquences (runs) basées sur la proximité des indices.
    
    Groups consecutive matches with a tolerance for gaps.
    
    Args:
        matches: List of match dictionaries with 'dest_idx', 'source_idx', 'similarity'
        tolerance: Maximum number of phrases to bridge between matches
    
    Returns:
        List of runs, each containing:
        - dest_start, dest_end: destination phrase indices
        - min_source, max_source: source phrase indices
        - matches: list of matches in this run
    """
    if not matches:
        return []
    
    # Sort matches by destination index
    sorted_matches = sorted(matches, key=lambda m: m['dest_idx'])
    
    runs = []
    current_run = {
        'dest_start': sorted_matches[0]['dest_idx'],
        'dest_end': sorted_matches[0]['dest_idx'],
        'min_source': sorted_matches[0]['source_idx'],
        'max_source': sorted_matches[0]['source_idx'],
        'matches': [sorted_matches[0]]
    }
    
    for match in sorted_matches[1:]:
        dest_idx = match['dest_idx']
        src_idx = match['source_idx']
        
        # Check if this match should be added to current run or start a new one
        if dest_idx - current_run['dest_end'] <= tolerance:
            # Add to current run
            current_run['dest_end'] = dest_idx
            current_run['min_source'] = min(current_run['min_source'], src_idx)
            current_run['max_source'] = max(current_run['max_source'], src_idx)
            current_run['matches'].append(match)
        else:
            # Start a new run
            runs.append(current_run)
            current_run = {
                'dest_start': dest_idx,
                'dest_end': dest_idx,
                'min_source': src_idx,
                'max_source': src_idx,
                'matches': [match]
            }
    
    # Don't forget the last run
    runs.append(current_run)
    
    return runs


def highlight_diff_words(source: str, dest: str, match_type: str) -> Tuple[str, str]:

    """
    Compare deux phrases mot par mot et retourne du HTML avec coloration.
    
    Pour les phrases non-exactes:
    - Mots identiques: pâle (light)
    - Mots différents/manquants/ajoutés: foncé (dark)
    
    Args:
        source: texte source (Ours.txt)
        dest: texte destination (DNF.txt)
        match_type: 'exact', 'conserved', ou 'added'
    
    Returns:
        (html_source, html_dest)
    """
    if match_type == 'exact':
        # Pas de surbrillance pour les correspondances exactes
        return source, dest
    
    if match_type == 'added':
        # Phrase ajoutée: surbrillance rouge pour dest, pas de source
        dest_escaped = dest.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        return '', dest_escaped
    
    # Pour les phrases conservées/différentes, comparer au niveau des mots
    src_words = source.split()
    dst_words = dest.split()
    
    # Créer des sets pour comparaison rapide
    src_set = set(src_words)
    dst_set = set(dst_words)
    common_words = src_set & dst_set
    
    # Marquer les mots source
    src_marked = []
    for word in src_words:
        escaped_word = word.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        if word in common_words:
            src_marked.append(f"<span class='word-light'>{escaped_word}</span>")
        else:
            src_marked.append(f"<span class='word-dark-green'>{escaped_word}</span>")
    
    # Marquer les mots destination
    dst_marked = []
    for word in dst_words:
        escaped_word = word.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        if word in common_words:
            dst_marked.append(f"<span class='word-light'>{escaped_word}</span>")
        else:
            dst_marked.append(f"<span class='word-dark-red'>{escaped_word}</span>")
    
    src_html = f"<span class='light-green'>{' '.join(src_marked)}</span>"
    dst_html = f"<span class='light-red'>{' '.join(dst_marked)}</span>"
    
    return src_html, dst_html



    """
    Regroupe les correspondances en séquences.
    
    Chaque séquence contient des phrases voisines de source et destination.
    tolerance: nombre maximal de phrases manquantes/ajoutées avant un nouveau groupe
    """
    if not matches:
        return []
    
    runs = []
    current_run = {
        'dest_start': matches[0]['dest_idx'],
        'dest_end': matches[0]['dest_idx'],
        'source_indices': {matches[0]['dest_idx']: matches[0]['source_idx']},
        'matches': [matches[0]],
        'min_source': matches[0]['source_idx'],
        'max_source': matches[0]['source_idx'],
    }
    
    for match in matches[1:]:
        dest_idx = match['dest_idx']
        src_idx = match['source_idx']
        
        # Vérifier si ce match continue la séquence
        dest_gap = dest_idx - current_run['dest_end']
        src_gap = src_idx - current_run['max_source']
        
        # Si les gaps sont trop grands ou non proportionnels, démarrer un nouveau run
        if (dest_gap > tolerance or src_gap > tolerance or 
            (dest_gap > 0 and src_gap > 0 and abs(dest_gap - src_gap) > tolerance)):
            # Sauvegarder le run actuel
            runs.append(current_run)
            
            # Démarrer un nouveau run
            current_run = {
                'dest_start': dest_idx,
                'dest_end': dest_idx,
                'source_indices': {dest_idx: src_idx},
                'matches': [match],
                'min_source': src_idx,
                'max_source': src_idx,
            }
        else:
            # Ajouter au run actuel
            current_run['dest_end'] = dest_idx
            current_run['source_indices'][dest_idx] = src_idx
            current_run['matches'].append(match)
            current_run['min_source'] = min(current_run['min_source'], src_idx)
            current_run['max_source'] = max(current_run['max_source'], src_idx)
    
    # Ajouter le dernier run
    runs.append(current_run)
    
    return runs


def load_custom_lexicon(filepath: str) -> Dict:
    """Charge le lexique personnalisé depuis un fichier TSV."""
    custom_lexicon = {}
    
    if not Path(filepath).exists():
        return custom_lexicon
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                ortho = row.get('ortho', '').strip()
                if ortho:
                    custom_lexicon[ortho.lower()] = row
        
        print(f"Lexique personnalisé chargé: {len(custom_lexicon)} entrées")
    except Exception as e:
        print(f"Erreur lors du chargement du custom_lexicon: {e}")
    
    return custom_lexicon


def generate_html_report(finder: SourceExtractFinder, output_file: str = None):
    """Génère un rapport HTML affichant les séquences appariées avec diff par mots."""
    if output_file is None:
        output_file = "source_extracts_report.html"
    
    print("  Génération du rapport...")
    result = finder.find_matches()
    matches = result['matches']
    total_matches = result['total_matches']
    
    # Regrouper les correspondances en runs
    runs = group_matches_into_runs(matches)
    
    html_parts = [
        "<!DOCTYPE html>",
        "<html lang='fr'>",
        "<head>",
        "  <meta charset='UTF-8'>",
        "  <title>Rapport: Extraits d'Ours.txt dans DNF.txt</title>",
        "  <style>",
        "    * { margin: 0; padding: 0; box-sizing: border-box; }",
        "    body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f5f5f5; padding: 15px; }",
        "    .header { background-color: #333; color: white; padding: 20px; text-align: center; margin-bottom: 20px; border-radius: 5px; }",
        "    .summary { background-color: #e3f2fd; padding: 15px; margin: 20px 0; border-left: 4px solid #2196F3; border-radius: 3px; }",
        "    .run { background-color: white; margin: 20px 0; border: 1px solid #ddd; border-radius: 5px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
        "    .run-header { background-color: #f0f0f0; padding: 12px 15px; font-weight: bold; border-bottom: 2px solid #999; border-radius: 5px 5px 0 0; }",
        "    .run-content { display: flex; }",
        "    .run-column { flex: 1; padding: 15px; max-height: 600px; overflow-y: auto; }",
        "    .run-column:first-child { border-right: 2px solid #ddd; }",
        "    .run-column-label { background-color: #e8e8e8; padding: 8px 12px; margin-bottom: 12px; font-weight: bold; font-size: 0.9em; border-radius: 3px; }",
        "    .phrase-item { line-height: 1.6; font-size: 0.95em; }",
        "    /* Phrases non modifiées - pas de couleur de fond */",
        "    .phrase-item.exact { padding: 0; }",
        "    /* Phrases modifiées - surbrillance par couleur */",
        "    .phrase-item.light-green { background-color: #c8e6c9; padding: 4px 6px; margin: 0 0 0 0; }",
        "    .phrase-item.light-red { background-color: #ffcdd2; padding: 4px 6px; margin: 0 0 0 0; }",
        "    /* Mots dans phrases surbrillancées */",
        "    .word-light { color: #555; }",
        "    .word-dark-green { color: #1b5e20; font-weight: bold; }",
        "    .word-dark-red { color: #b71c1c; font-weight: bold; }",
        "    .similarity-badge { display: inline-block; background-color: #ff6f00; color: white; padding: 2px 6px; border-radius: 3px; font-size: 0.8em; margin: 0 0 0 6px; }",
        "  </style>",
        "</head>",
        "<body>",
        "  <div class='header'>",
        "    <h1>Rapport: Recherche d'extraits d'Ours.txt dans DNF.txt</h1>",
        "    <p>Affichage par séquences</p>",
        "    <p>Analyse effectuée le 25 mars 2026</p>",
        "  </div>",
        "  <div class='summary'>",
        f"    <h2>Résumé</h2>",
        f"    <p><strong>Correspondances trouvées:</strong> {total_matches}</p>",
        f"    <p><strong>Séquences identifiées:</strong> {len(runs)}</p>",
        f"    <p><strong>Taux de couverture:</strong> {(total_matches / len(finder.dest_sentences) * 100):.1f}%</p>",
        "  </div>",
    ]
    
    # Créer un dictionnaire des matchs pour accès rapide par dest_idx
    match_by_dest = {m['dest_idx']: m for m in matches}
    
    # Créer un dictionnaire des matchs pour accès rapide par source_idx
    match_by_src = {}
    for m in matches:
        if m['source_idx'] not in match_by_src:
            match_by_src[m['source_idx']] = []
        match_by_src[m['source_idx']].append(m)
    
    # Afficher chaque run
    for run_idx, run in enumerate(runs, 1):
        dest_range = f"{run['dest_start']}-{run['dest_end']}"
        src_range = f"{run['min_source']}-{run['max_source']}"
        num_matched_src = sum(1 for src_idx in range(run['min_source'], run['max_source'] + 1) 
                             if any(m['source_idx'] == src_idx for m in run['matches']))
        
        html_parts.extend([
            f"  <div class='run'>",
            f"    <div class='run-header'>",
            f"      Séquence #{run_idx}: DNF phrases #{dest_range} ← Ours phrases #{src_range}",
            f"      ({len(run['matches'])} correspondance(s) | {num_matched_src}/{run['max_source']-run['min_source']+1} phrases source matchées)",
            f"    </div>",
            f"    <div class='run-content'>",
            f"      <div class='run-column'>",
            f"        <div class='run-column-label'>← Ours.txt</div>",
        ])
        
        # Afficher les phrases source du run
        # Créer un mapping source -> destination pour ce run
        src_to_dest = {}
        for match in run['matches']:
            src_to_dest[match['source_idx']] = match
        
        for src_idx in range(run['min_source'], run['max_source'] + 1):
            if src_idx < len(finder.source_sentences):
                src_text = finder.source_sentences[src_idx]
                
                if src_idx in src_to_dest:
                    # Phrase source matchée
                    match = src_to_dest[src_idx]
                    dest_idx = match['dest_idx']
                    dest_text = finder.dest_sentences[dest_idx]
                    similarity_pct = int(match['similarity'] * 100)
                    
                    # Tronquer les textes
                    if len(src_text) > 300:
                        src_text = src_text[:300] + "..."
                    if len(dest_text) > 300:
                        dest_text = dest_text[:300] + "..."
                    
                    # Vérifier si c'est exact
                    if src_text.strip() == dest_text.strip():
                        # Exact match - pas de surbrillance
                        src_escaped = src_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                        html_parts.append(f"        <div class='phrase-item exact'>✓ {src_escaped}</div>")
                    else:
                        # Différent - appliquer highlight_diff_words  
                        html_src, html_dest = highlight_diff_words(src_text, dest_text, 'conserved')
                        html_parts.append(f"        <div class='phrase-item light-green'>✓ {html_src}</div>")
                else:
                    # Phrase source non matchée
                    if len(src_text) > 300:
                        src_text = src_text[:300] + "..."
                    src_escaped = src_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                    html_parts.append(f"        <div class='phrase-item exact'>○ {src_escaped}</div>")
        
        html_parts.extend([
            f"      </div>",
            f"      <div class='run-column'>",
            f"        <div class='run-column-label'>DNF.txt →</div>",
        ])
        
        # Afficher les phrases destination du run
        for dest_idx in range(run['dest_start'], run['dest_end'] + 1):
            if dest_idx < len(finder.dest_sentences):
                dest_text = finder.dest_sentences[dest_idx]
                
                if dest_idx in match_by_dest:
                    # Phrase matchée - comparer les mots
                    match = match_by_dest[dest_idx]
                    src_idx = match['source_idx']
                    similarity_pct = int(match['similarity'] * 100)
                    
                    src_text = finder.source_sentences[src_idx]
                    
                    # Tronquer les textes
                    if len(src_text) > 300:
                        src_text = src_text[:300] + "..."
                    if len(dest_text) > 300:
                        dest_text = dest_text[:300] + "..."
                    
                    # Déterminer le type de match
                    if src_text.strip() == dest_text.strip():
                        match_type = 'exact'
                        html_src, html_dest = highlight_diff_words(src_text, dest_text, match_type)
                        dest_html = dest_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                        badge = f"<span class='similarity-badge'>{similarity_pct}%</span>"
                        html_parts.append(
                            f"        <div class='phrase-item exact'>✓ {dest_html}{badge}</div>"
                        )
                    else:
                        match_type = 'conserved'
                        html_src, html_dest = highlight_diff_words(src_text, dest_text, match_type)
                        badge = f"<span class='similarity-badge'>{similarity_pct}%</span>"
                        html_parts.append(
                            f"        <div class='phrase-item light-red'>✓ {html_dest}{badge}</div>"
                        )
                else:
                    # Phrase non-matchée - vérifier si elle existe en source non-matchée
                    found_identical = False
                    for src_idx in range(run['min_source'], run['max_source'] + 1):
                        if src_idx < len(finder.source_sentences):
                            if (src_idx not in match_by_src and 
                                finder.source_sentences[src_idx].strip() == dest_text.strip()):
                                found_identical = True
                                break
                    
                    if len(dest_text) > 300:
                        dest_text = dest_text[:300] + "..."
                    dest_text = dest_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                    
                    if found_identical:
                        # Phrase conservée (identique)
                        html_parts.append(
                            f"        <div class='phrase-item exact'>= {dest_text}</div>"
                        )
                    else:
                        # Phrase ajoutée (nouvelle)
                        html_parts.append(
                            f"        <div class='phrase-item light-red'>○ {dest_text}</div>"
                        )
        
        html_parts.extend([
            f"      </div>",
            f"    </div>",
            f"  </div>",
        ])
    
    html_parts.extend(["</body>", "</html>"])
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html_parts))
    
    print(f"Rapport généré: {output_file}")


def main():
    """Fonction principale."""
    source_path = Path("../../Joan Roch - Ultra-ordinaire/Livre 3/Ours.txt")
    dest_path = Path("../../Joan Roch - Ultra-ordinaire/Livre 3/DNF.txt")
    custom_lexicon_path = Path("custom_lexicon.tsv")
    
    if not source_path.exists():
        print(f"Erreur: Fichier source non trouvé: {source_path}")
        return
    
    if not dest_path.exists():
        print(f"Erreur: Fichier destination non trouvé: {dest_path}")
        return
    
    print("Lecture des fichiers texte...")
    with open(source_path, 'r', encoding='utf-8') as f:
        source_text = f.read()
    
    with open(dest_path, 'r', encoding='utf-8') as f:
        dest_text = f.read()
    
    print(f"Source: {len(source_text)} caractères")
    print(f"Destination: {len(dest_text)} caractères")
    
    print("\nChargement du lexique...")
    lexicon = Lexicon('data/OpenLexicon.tsv')
    
    custom_lexicon = {}
    if custom_lexicon_path.exists():
        custom_lexicon = load_custom_lexicon(str(custom_lexicon_path))
    
    print("\nAnalyse des textes...")
    simplifier = TextSimplifier(lexicon, custom_lexicon)
    finder = SourceExtractFinder(source_text, dest_text, simplifier)
    
    print("\nGénération du rapport HTML...")
    generate_html_report(finder, "source_extracts_report.html")
    print("Terminé!")


if __name__ == "__main__":
    main()
