"""Build a paired Korean news authorship dataset from LEDE and AI-Hub.

Run from the project directory with the bundled Python runtime. The input
archives are read in place. The source files are never modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LEDE_DIR = ROOT / "LEDE_Kor" / "LEDE_Kor"
TRAIN_JSON = ROOT / "문서요약 텍스트" / "Training" / "신문기사_train_original" / "train_original.json"
VALID_ZIP = ROOT / "문서요약 텍스트" / "Validation" / "신문기사_valid_original.zip"
OUT_DIR = ROOT / "data_processed"
SEED = 20261006
TARGET_PAIRS = 5000


def iter_documents(lines):
    """Read the pretty-printed AI-Hub documents array without loading 1.1 GB."""
    in_documents = False
    collecting = False
    buffer = []
    for raw in lines:
        line = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
        if not in_documents:
            if '"documents"' in line and "[" in line:
                in_documents = True
            continue
        if not collecting:
            if line.startswith("\t\t{"):
                collecting = True
                buffer = [line]
            elif line.startswith("\t]"):
                break
            continue
        buffer.append(line)
        if line.startswith("\t\t}"):
            value = "".join(buffer).rstrip().rstrip(",")
            yield json.loads(value)
            collecting = False
            buffer = []


def flatten_sentences(value):
    parts = []
    for paragraph in value or []:
        for item in paragraph if isinstance(paragraph, list) else [paragraph]:
            if isinstance(item, dict):
                sentence = item.get("sentence", "").strip()
                if sentence:
                    parts.append(sentence)
    return "\n".join(parts)


def norm_text(value):
    return re.sub(r"\s+", "", value).casefold()


EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
BROKEN_EMAIL = re.compile(r"\b[\w.+-]+@(?=\s|$)")
BYLINE_PREFIX = re.compile(r"^\s*(?:\[\s*)?[가-힣A-Za-z·]{2,12}\s*기자\s*(?:\]\s*)?")


def clean_article(text):
    cleaned = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        if ((EMAIL.search(line) or BROKEN_EMAIL.search(line)) and len(line) < 100) or (
            re.search(r"무단전재|저작권자|Copyright", line, re.I) and len(line) < 160
        ):
            continue
        line = EMAIL.sub("", line)
        line = BROKEN_EMAIL.sub("", line)
        line = BYLINE_PREFIX.sub("", line).strip()
        if line:
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def clean_ai_article(text):
    text = text.strip()
    first, separator, rest = text.partition("\n\n")
    # Most LEDE outputs prepend a generated headline, whereas the AI-Hub
    # originals' text field contains only body sentences.
    if separator and len(first.strip()) <= 120:
        text = rest
    return clean_article(text)


def load_ai_rows():
    rows_by_source = defaultdict(list)
    stats = Counter()
    for path in sorted(LEDE_DIR.glob("*_Kor.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                stats["lede_total_rows"] += 1
                source_id = (row.get("human_rid") or "").strip()
                text = clean_ai_article(row.get("ai_article") or "")
                if not source_id or not text:
                    stats["lede_missing_id_or_text"] += 1
                    continue
                row["source_id"] = source_id
                row["ai_article"] = text
                row["source_file"] = path.name
                rows_by_source[source_id].append(row)
    stats["lede_unique_source_ids"] = len(rows_by_source)
    stats["lede_files"] = len(list(LEDE_DIR.glob("*_Kor.csv")))
    return rows_by_source, stats


def load_sources(wanted):
    sources = {}
    counts = Counter()
    with TRAIN_JSON.open(encoding="utf-8-sig") as stream:
        for doc in iter_documents(stream):
            counts["aihub_train_documents"] += 1
            source_id = str(doc.get("id", ""))
            if source_id in wanted:
                sources[source_id] = {
                    "source_id": source_id,
                    "source_split": "train",
                    "source_title": (doc.get("title") or "").strip(),
                    "source_category": (doc.get("category") or "").strip(),
                    "source_publish_date": doc.get("publish_date") or "",
                    "human_text": clean_article(flatten_sentences(doc.get("text"))),
                }
                counts["aihub_train_matched_ids"] += 1
    with zipfile.ZipFile(VALID_ZIP) as archive:
        with archive.open("valid_original.json") as stream:
            for doc in iter_documents(stream):
                counts["aihub_valid_documents"] += 1
                source_id = str(doc.get("id", ""))
                if source_id in wanted:
                    if source_id in sources:
                        counts["aihub_cross_file_duplicate_id"] += 1
                    else:
                        sources[source_id] = {
                            "source_id": source_id,
                            "source_split": "valid",
                            "source_title": (doc.get("title") or "").strip(),
                            "source_category": (doc.get("category") or "").strip(),
                            "source_publish_date": doc.get("publish_date") or "",
                            "human_text": clean_article(flatten_sentences(doc.get("text"))),
                        }
                        counts["aihub_valid_matched_ids"] += 1
    counts["aihub_unique_matched_ids"] = len(sources)
    return sources, counts


def make_candidates(rows_by_source, sources):
    candidates = []
    counts = Counter()
    for source_id, human in sources.items():
        human_text = human["human_text"]
        human_norm = norm_text(human_text)
        if len(human_norm) < 300:
            counts["source_too_short_or_empty"] += 1
            continue
        seen_ai = set()
        for ai in rows_by_source[source_id]:
            ai_text = ai["ai_article"]
            ai_norm = norm_text(ai_text)
            if len(ai_norm) < 300:
                counts["ai_too_short"] += 1
                continue
            if ai_norm == human_norm:
                counts["ai_identical_to_human"] += 1
                continue
            ai_hash = hashlib.sha256(ai_norm.encode("utf-8")).hexdigest()
            if ai_hash in seen_ai:
                counts["duplicate_ai_within_source"] += 1
                continue
            seen_ai.add(ai_hash)
            ratio = len(ai_norm) / len(human_norm)
            if not 0.5 <= ratio <= 2.0:
                counts["length_ratio_outside_0_5_to_2"] += 1
                continue
            candidates.append((human, ai, ratio))
    counts["eligible_ai_rows"] = len(candidates)
    counts["eligible_source_ids"] = len({h["source_id"] for h, _, _ in candidates})
    return candidates, counts


def choose_strategy_panel(candidates):
    """Reserve source/model groups with all four strategies for evaluation."""
    grouped = defaultdict(lambda: defaultdict(list))
    for candidate in candidates:
        human, ai, ratio = candidate
        grouped[(human["source_id"], ai.get("model", ""))][ai.get("strategy", "")].append(candidate)
    panel = []
    seen_human_hashes = set()
    seen_titles = set()
    for key in sorted(grouped):
        options = grouped[key]
        if not {"ib", "ng", "we", "sc"}.issubset(options):
            continue
        human = options["ib"][0][0]
        human_hash = hashlib.sha256(norm_text(human["human_text"]).encode("utf-8")).hexdigest()
        title = norm_text(human["source_title"])
        if human_hash in seen_human_hashes or (title and title in seen_titles):
            continue
        quartet = [min(options[strategy], key=lambda item: abs(1 - item[2])) for strategy in ("ib", "ng", "we", "sc")]
        if len({norm_text(item[1]["ai_article"]) for item in quartet}) != 4:
            continue
        panel.append((human, quartet))
        seen_human_hashes.add(human_hash)
        if title:
            seen_titles.add(title)
    reserved_ids = {human["source_id"] for human, _ in panel}
    return panel, reserved_ids, seen_human_hashes, seen_titles


def choose_pairs(candidates, reserved_ids, reserved_human_hashes, reserved_titles):
    """Choose distinct source articles while spreading models and strategies."""
    by_source = defaultdict(list)
    for candidate in candidates:
        by_source[candidate[0]["source_id"]].append(candidate)
    rng = random.Random(SEED)
    source_ids = list(by_source)
    rng.shuffle(source_ids)
    # Prefer a diverse model/strategy mix, then a closer length match.
    model_counts = Counter()
    strategy_counts = Counter()
    category_counts = Counter()
    chosen = []
    seen_human_hashes = set(reserved_human_hashes)
    seen_titles = set(reserved_titles)
    seen_ai_hashes = set()
    for source_id in source_ids:
        if len(chosen) >= TARGET_PAIRS:
            break
        if source_id in reserved_ids:
            continue
        options = by_source[source_id]
        human = options[0][0]
        human_hash = hashlib.sha256(norm_text(human["human_text"]).encode("utf-8")).hexdigest()
        title = norm_text(human["source_title"])
        if human_hash in seen_human_hashes or (title and title in seen_titles):
            continue
        options = sorted(
            options,
            key=lambda item: (
                model_counts[item[1].get("model", "")],
                strategy_counts[item[1].get("strategy", "")],
                category_counts[item[0]["source_category"]],
                abs(1 - item[2]),
            ),
        )
        pick = None
        for option in options:
            ai_hash = hashlib.sha256(norm_text(option[1]["ai_article"]).encode("utf-8")).hexdigest()
            if ai_hash not in seen_ai_hashes:
                pick = option
                seen_ai_hashes.add(ai_hash)
                break
        if pick is None:
            continue
        chosen.append(pick)
        seen_human_hashes.add(human_hash)
        if title:
            seen_titles.add(title)
        model_counts[pick[1].get("model", "")] += 1
        strategy_counts[pick[1].get("strategy", "")] += 1
        category_counts[human["source_category"]] += 1
    if len(chosen) < TARGET_PAIRS:
        raise RuntimeError(f"Only {len(chosen)} distinct eligible pairs; need {TARGET_PAIRS}")
    rng.shuffle(chosen)
    return chosen


def write_strategy_panel(panel):
    output = OUT_DIR / "strategy_panel.csv"
    fields = [
        "source_id", "label", "text", "source_title", "source_category",
        "source_publish_date", "model", "strategy", "lede_category", "length_ratio",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for human, quartet in panel:
            common = {
                "source_id": human["source_id"],
                "source_title": human["source_title"],
                "source_category": human["source_category"],
                "source_publish_date": human["source_publish_date"],
                "model": quartet[0][1].get("model", ""),
            }
            writer.writerow({**common, "label": 0, "text": human["human_text"], "strategy": "human", "lede_category": "", "length_ratio": 1.0})
            for _, ai, ratio in quartet:
                writer.writerow({**common, "label": 1, "text": ai["ai_article"], "strategy": ai.get("strategy", ""), "lede_category": ai.get("category", ""), "length_ratio": round(ratio, 4)})
    return output


def choose_common_strategy_sets(candidates):
    """Choose the same AI-Hub originals for each of the four strategies."""
    grouped = defaultdict(lambda: defaultdict(list))
    for candidate in candidates:
        human, ai, _ = candidate
        grouped[human["source_id"]][ai.get("strategy", "")].append(candidate)
    chosen = []
    seen_human_hashes = set()
    seen_titles = set()
    for source_id in sorted(grouped):
        options = grouped[source_id]
        if not {"ib", "ng", "we", "sc"}.issubset(options):
            continue
        human = options["ib"][0][0]
        human_hash = hashlib.sha256(norm_text(human["human_text"]).encode("utf-8")).hexdigest()
        title = norm_text(human["source_title"])
        if human_hash in seen_human_hashes or (title and title in seen_titles):
            continue
        model_coverage = Counter()
        for strategy in ("ib", "ng", "we", "sc"):
            model_coverage.update({item[1].get("model", "") for item in options[strategy]})
        preferred_model = min(model_coverage, key=lambda model: (-model_coverage[model], model))
        selected = {}
        used_texts = set()
        for strategy in ("ib", "ng", "we", "sc"):
            ranked = sorted(
                options[strategy],
                key=lambda item: (
                    item[1].get("model", "") != preferred_model,
                    -model_coverage[item[1].get("model", "")],
                    abs(1 - item[2]),
                ),
            )
            pick = next((item for item in ranked if norm_text(item[1]["ai_article"]) not in used_texts), None)
            if pick is None:
                break
            selected[strategy] = pick
            used_texts.add(norm_text(pick[1]["ai_article"]))
        if len(selected) != 4:
            continue
        chosen.append((human, selected))
        seen_human_hashes.add(human_hash)
        if title:
            seen_titles.add(title)
    rng = random.Random(SEED)
    rng.shuffle(chosen)
    return chosen


def write_common_strategy_csvs(chosen):
    folder = OUT_DIR / "strategies"
    folder.mkdir(exist_ok=True)
    n = len(chosen)
    train_end = round(n * 0.7)
    validation_end = round(n * 0.85)
    fields = [
        "pair_id", "split", "label", "text", "source_id", "strategy",
        "ai_model", "same_model_across_strategies", "source_title",
        "source_category", "source_publish_date", "lede_category", "length_ratio",
    ]
    outputs = {}
    for strategy in ("ib", "ng", "we", "sc"):
        path = folder / f"{strategy}_mapped.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, (human, selected) in enumerate(chosen):
                _, ai, ratio = selected[strategy]
                split = "train" if index < train_end else "validation" if index < validation_end else "test"
                models = {item[1].get("model", "") for item in selected.values()}
                common = {
                    "pair_id": human["source_id"],
                    "source_id": human["source_id"],
                    "split": split,
                    "strategy": strategy,
                    "ai_model": ai.get("model", ""),
                    "same_model_across_strategies": len(models) == 1,
                    "source_title": human["source_title"],
                    "source_category": human["source_category"],
                    "source_publish_date": human["source_publish_date"],
                    "lede_category": ai.get("category", ""),
                    "length_ratio": round(ratio, 4),
                }
                writer.writerow({**common, "label": 0, "text": human["human_text"]})
                writer.writerow({**common, "label": 1, "text": ai["ai_article"]})
        outputs[strategy] = str(path)
    return outputs, {"train": train_end, "validation": validation_end - train_end, "test": n - validation_end}


def choose_disjoint_strategy_sets(candidates, reserved_ids, reserved_human_hashes, reserved_titles):
    """Use as many distinct originals as possible, assigning each to one strategy."""
    by_source = defaultdict(lambda: defaultdict(list))
    for candidate in candidates:
        human, ai, _ = candidate
        by_source[human["source_id"]][ai.get("strategy", "")].append(candidate)
    rng = random.Random(SEED)
    source_ids = list(by_source)
    rng.shuffle(source_ids)
    selected = {strategy: [] for strategy in ("ib", "ng", "we", "sc")}
    seen_human_hashes = set(reserved_human_hashes)
    seen_titles = set(reserved_titles)
    seen_ai_hashes = set()
    model_counts = Counter()
    for source_id in source_ids:
        if source_id in reserved_ids:
            continue
        choices = by_source[source_id]
        human = next(iter(choices.values()))[0][0]
        human_hash = hashlib.sha256(norm_text(human["human_text"]).encode("utf-8")).hexdigest()
        title = norm_text(human["source_title"])
        if human_hash in seen_human_hashes or (title and title in seen_titles):
            continue
        for strategy in sorted(choices, key=lambda value: (len(selected[value]), value)):
            ranked = sorted(
                choices[strategy],
                key=lambda item: (model_counts[(strategy, item[1].get("model", ""))], abs(1 - item[2])),
            )
            pick = None
            for item in ranked:
                ai_hash = hashlib.sha256(norm_text(item[1]["ai_article"]).encode("utf-8")).hexdigest()
                if ai_hash not in seen_ai_hashes:
                    pick = item
                    seen_ai_hashes.add(ai_hash)
                    break
            if pick is not None:
                selected[strategy].append(pick)
                model_counts[(strategy, pick[1].get("model", ""))] += 1
                seen_human_hashes.add(human_hash)
                if title:
                    seen_titles.add(title)
                break
    return selected


def write_disjoint_strategy_csvs(selected):
    folder = OUT_DIR / "strategies_disjoint"
    folder.mkdir(exist_ok=True)
    fields = [
        "pair_id", "split", "label", "text", "source_id", "strategy",
        "ai_model", "source_title", "source_category", "source_publish_date",
        "lede_category", "length_ratio",
    ]
    outputs = {}
    split_counts = {}
    for strategy in ("ib", "ng", "we", "sc"):
        records = selected[strategy]
        n = len(records)
        train_end = round(n * 0.7)
        validation_end = round(n * 0.85)
        path = folder / f"{strategy}_mapped.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, (human, ai, ratio) in enumerate(records):
                split = "train" if index < train_end else "validation" if index < validation_end else "test"
                common = {
                    "pair_id": human["source_id"],
                    "source_id": human["source_id"],
                    "split": split,
                    "strategy": strategy,
                    "ai_model": ai.get("model", ""),
                    "source_title": human["source_title"],
                    "source_category": human["source_category"],
                    "source_publish_date": human["source_publish_date"],
                    "lede_category": ai.get("category", ""),
                    "length_ratio": round(ratio, 4),
                }
                writer.writerow({**common, "label": 0, "text": human["human_text"]})
                writer.writerow({**common, "label": 1, "text": ai["ai_article"]})
        outputs[strategy] = str(path)
        split_counts[strategy] = {"train": train_end, "validation": validation_end - train_end, "test": n - validation_end}
    return outputs, split_counts


def write_outputs(chosen, stats):
    stats = dict(stats)
    OUT_DIR.mkdir(exist_ok=True)
    output = OUT_DIR / "paired_5000_v2.csv"
    fields = [
        "pair_id", "split", "label", "text", "source_id", "source_split",
        "source_title", "source_category", "source_publish_date", "lede_category",
        "model", "strategy", "human_chars", "ai_chars", "length_ratio",
    ]
    split_counts = Counter()
    model_counts = Counter()
    strategy_counts = Counter()
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (human, ai, ratio) in enumerate(chosen):
            split = "train" if index < 3500 else "validation" if index < 4250 else "test"
            split_counts[split] += 1
            model_counts[ai.get("model", "")] += 1
            strategy_counts[ai.get("strategy", "")] += 1
            common = {
                "pair_id": human["source_id"],
                "split": split,
                "source_id": human["source_id"],
                "source_split": human["source_split"],
                "source_title": human["source_title"],
                "source_category": human["source_category"],
                "source_publish_date": human["source_publish_date"],
                "lede_category": ai.get("category", ""),
                "human_chars": len(norm_text(human["human_text"])),
                "ai_chars": len(norm_text(ai["ai_article"])),
                "length_ratio": round(ratio, 4),
            }
            writer.writerow({**common, "label": 0, "text": human["human_text"], "model": "", "strategy": ""})
            writer.writerow({**common, "label": 1, "text": ai["ai_article"], "model": ai.get("model", ""), "strategy": ai.get("strategy", "")})
    stats.update({
        "sample_pairs": len(chosen),
        "sample_rows": len(chosen) * 2,
        "sample_split_pairs": dict(split_counts),
        "sample_model_counts": dict(sorted(model_counts.items())),
        "sample_strategy_counts": dict(sorted(strategy_counts.items())),
        "selection": "One AI article per unique AI-Hub source ID; original human article retained in full; normalized character length ratio 0.5-2.0; exact article/title duplicates removed.",
        "preprocessing": "AI headline removed when separated from body by a blank line; short email/byline/copyright lines removed in both classes; email addresses and leading reporter bylines removed in both classes.",
        "split_method": "Seeded source-pair split, 70/15/15; each human original and its selected AI derivative share a split.",
        "seed": SEED,
    })
    report = OUT_DIR / "processing_report.json"
    report.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return output, report


def main():
    rows_by_source, stats = load_ai_rows()
    sources, source_stats = load_sources(set(rows_by_source))
    stats.update(source_stats)
    candidates, candidate_stats = make_candidates(rows_by_source, sources)
    stats.update(candidate_stats)
    panel, reserved_ids, reserved_human_hashes, reserved_titles = choose_strategy_panel(candidates)
    chosen = choose_pairs(candidates, reserved_ids, reserved_human_hashes, reserved_titles)
    output, report = write_outputs(chosen, stats)
    panel_output = write_strategy_panel(panel)
    disjoint_strategy_sets = choose_disjoint_strategy_sets(candidates, reserved_ids, reserved_human_hashes, reserved_titles)
    strategy_outputs, strategy_splits = write_disjoint_strategy_csvs(disjoint_strategy_sets)
    stats = json.loads(report.read_text(encoding="utf-8"))
    stats["strategy_panel_sources"] = len(panel)
    stats["strategy_panel_rows"] = len(panel) * 5
    stats["strategy_panel_model_counts"] = dict(Counter(quartet[0][1].get("model", "") for _, quartet in panel))
    stats["disjoint_strategy_pairs"] = {strategy: len(records) for strategy, records in disjoint_strategy_sets.items()}
    stats["disjoint_strategy_split_pairs"] = strategy_splits
    report.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output}")
    print(f"Wrote {panel_output}")
    for path in strategy_outputs.values():
        print(f"Wrote {path}")
    print(f"Wrote {report}")
    print(json.dumps({key: value for key, value in stats.items() if not key.startswith('sample_model')}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
