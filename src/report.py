"""Write the results into README.md and reports/summary.md, so no number is typed by hand."""
import json
from pathlib import Path

import pandas as pd

START, END = "<!-- results:start -->", "<!-- results:end -->"
TARGET = 0.9
N_LABELS = 400
TENDERS_PER_YEAR = 12052 / 5
NAMES = {"majority": "Always the largest category", "keyword": "GeBIZ keyword rules", "tfidf": "TF-IDF + logistic regression",
         "emb": "Sentence embeddings + logistic regression", "setfit": "SetFit", "llm": "Qwen3-4B, no training"}


def name(model):
    return NAMES[model.split("_")[0]]


def pct(v):
    return f"{v:.0%}"


def span(low_high):
    return f"{pct(low_high[0])} to {pct(low_high[1])}"


def headline(results, frozen):
    q = results["queue"]
    if not q["n_auto"]:
        return f"None of the {results['n_test']} test tenders reached the confidence threshold, so every one still needs a person."
    text = (f"On {results['n_test']} test tenders, the model categorised {pct(q['coverage'])} on its own (95% interval "
            f"{span(q['coverage_interval'])}) and {pct(q['accuracy'])} of those answers agreed with the label ({span(q['accuracy_interval'])}, "
            f"{q['n_auto']} of {results['n_test']} tenders). ")
    if q["accuracy"] < TARGET:
        return text + "That missed the 90% target."
    if not frozen["threshold"]["reached"]:
        return text + "The threshold did not reach the 90% target in cross-validation, so this may be luck."
    return text + ("That met the 90% target." if q["accuracy_interval"][0] >= TARGET
                   else "That met the 90% target, but the interval still reaches below it.")


def gain(results, frozen):
    g, main, rival = results["gain_over_rival"], name(frozen["main"]), name(frozen["rival"])
    size = f"{g['gain']:+.2f} macro-F1, 95% interval {g['low']:+.2f} to {g['high']:+.2f}"
    if g["low"] > 0:
        return f"{main} scored higher than {rival} on the same tenders ({size})."
    return f"{main} is not shown to be better than {rival} ({size})."


def table(results, frozen):
    lines = ["| Model | Macro-F1 (95% interval) | Accuracy |", "| --- | --- | --- |"]
    for m, s in results["models"].items():
        lines.append(f"| {name(m)}{' (chosen)' if m == frozen['main'] else ''} | {s['macro_f1']:.2f} ({s['low']:.2f} to {s['high']:.2f}) | {pct(s['accuracy'])} |")
    return "\n".join(lines)


def curve(results):
    d = pd.DataFrame(results["learning_curve"]).groupby(["model", "size"]).macro_f1.mean().unstack()
    parts = [f"{name(m)} went from {r.iloc[-2]:.2f} with {r.index[-2]} labelled tenders to {r.iloc[-1]:.2f} with {r.index[-1]}" for m, r in d.iterrows()]
    return "; ".join(parts) + " (macro-F1, mean of three seeds)."


def extra(path, line):
    return line(json.loads(Path(path).read_text())) if Path(path).exists() else ""


def audit(a):
    return (f"After the freeze, {a['audit']['n']} more automatic answers were labelled: {pct(a['audit']['accuracy'])} agreed "
            f"({span((a['audit']['low'], a['audit']['high']))}). Together with the test set that is {pct(a['pooled']['accuracy'])} "
            f"({span((a['pooled']['low'], a['pooled']['high']))}, {a['pooled']['n']} tenders).")


def labels(times=Path("data/labels/tenders_times.csv")):
    """Who made the labels is only stated when the labelling tool recorded an answer for every tender."""
    parts = [extra("reports/agreement.json", agreement)]
    if times.exists() and (t := pd.read_csv(times).drop_duplicates("tender_no", keep="last")).tender_no.nunique() >= N_LABELS:
        parts.insert(0, f"One person labelled the {N_LABELS} tenders by hand, following a written guide, at {t.seconds.median():.0f} seconds each (median).")
    return " ".join(x for x in parts if x)


def agreement(a):
    return (f"{a['n']} of the test tenders were labelled a second time without seeing the first label: {pct(a['agreement'])} came out "
            f"the same, kappa {a['kappa']:.2f} (95% interval {a['low']:.2f} to {a['high']:.2f}).")


def hours(results, times=Path("data/labels/tenders_times.csv")):
    if not times.exists():
        return ""
    seconds = pd.read_csv(times).drop_duplicates("tender_no", keep="last").seconds.median()
    saved = TENDERS_PER_YEAR * results["queue"]["coverage"] * seconds / 3600
    return (f"At that speed and about {TENDERS_PER_YEAR:,.0f} tenders a year, the automatic share saves roughly {saved:.0f} hours of "
            f"sorting a year. The gain is a consistent view of all tenders more than the time.")


def blocks(results, frozen):
    facts = [extra("reports/audit.json", audit), gain(results, frozen), curve(results)]
    readme = [headline(results, frozen), labels(), "![Accuracy of the automatic answers against the share that is automatic](reports/figures/coverage_accuracy.png)",
              table(results, frozen), *facts, hours(results), "[One-page summary](reports/summary.md) | [Cross-validation](reports/cv.md) | [Tenders per category](reports/spend_summary.md)"]
    summary = ["# Can Singapore's government tenders be categorised automatically?", headline(results, frozen), labels(), extra("reports/audit.json", audit), hours(results),
               "## What was built", "A model trained on labelled tenders reads a tender description and picks one of the GeBIZ categories. When it is not sure enough, "
               "the tender goes to a review queue instead. The app sorts a CSV of tenders this way.",
               "## What it compares with", gain(results, frozen), table(results, frozen),
               "## What to keep in mind", f"- There are 400 labels in total, and {results['n_unclear']} of the {results['n_test']} test tenders were too unclear to categorise.\n"
               "- The test set is small, so the intervals are wide.\n- The data ends in March 2026 and is published once a year.\n"
               "- Dollar totals are estimates, because many award amounts are unit prices."]
    return ["\n\n".join(x for x in part if x) for part in (readme, summary)]


def fill(text, block):
    if START not in text or END not in text:
        raise SystemExit("README.md has lost a results marker.")
    return text[:text.index(START) + len(START)] + f"\n{block}\n" + text[text.index(END):]


if __name__ == "__main__":
    results, frozen = (json.loads(Path(f"reports/{f}.json").read_text()) for f in ("test_results", "frozen"))
    readme, summary = blocks(results, frozen)
    Path("README.md").write_text(fill(Path("README.md").read_text(), readme))
    Path("reports/summary.md").write_text(summary + "\n")
