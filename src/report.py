"""Write the results into README.md and reports/summary.md, so no number is typed by hand."""
import json
from pathlib import Path

import pandas as pd

import figures
from teacher import OLDER

START, END = "<!-- results:start -->", "<!-- results:end -->"
TARGET = 0.9
NAMES = {"majority": "Always the largest category", "keyword": "GeBIZ keyword rules", "tfidf": "TF-IDF + logistic regression",
         "emb": "Sentence embeddings + logistic regression", "setfit": "SetFit", "llm": "Qwen3-4B, no training"}


def name(model):
    return NAMES[model.split("_")[0]]


def pct(v):
    return f"{v:.0%}"


def right(v):
    # 89.9% must not round up to the target
    return f"{v:.1%}" if v < TARGET <= round(v, 2) else pct(v)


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


def labels():
    parts = ["One person labelled the 400 tenders by hand, following a written guide.", extra("reports/agreement.json", agreement)]
    return " ".join(x for x in parts if x)


def agreement(a):
    return (f"{a['n']} of the test tenders were labelled a second time without seeing the first label: {pct(a['agreement'])} came out "
            f"the same, kappa {a['kappa']:.2f} (95% interval {a['low']:.2f} to {a['high']:.2f}).")


def second_headline(s, choice):
    q, first = s["queue"][choice["main"]], s["queue"][choice["first"]]
    if q["accuracy"] < TARGET:
        verdict = "That is just short of the 90% target." if round(q["accuracy"], 2) >= TARGET else "That misses the 90% target."
    else:
        verdict = "That meets the 90% target" + ("." if q["interval"][0] >= TARGET else ", but the interval still reaches below it.")
    return (f"Of the {s['n_newer']:,} tenders awarded after the ones it learned from, the second version sorts {pct(q['coverage'])} on its own, "
            f"and about {right(q['accuracy'])} of those answers agree with the label (95% interval {span(q['interval'])}). {verdict} "
            f"The first version sorted {pct(first['coverage'])} with about {pct(first['accuracy'])} right.")


def second_table(results, s, choice):
    names, n = [choice[k] for k in ("first", "small", "main")], max(c["size"] for c in results["learning_curve"])
    rows = [["", "First version", "Small model", "Second version"], ["---"] * 4,
            ["Model", "SetFit", "The same encoder with a classification head", "Qwen3-14B, not trained further"],
            ["Learned from", f"{n} labelled tenders", f"Those and the LLM's answers to {OLDER:,} older ones", f"The labelling guide and those {n} tenders, all in its prompt"],
            ["Sorted on its own", *(pct(s["queue"][m]["coverage"]) for m in names)],
            ["Right, of those", *(f"{right(s['queue'][m]['accuracy'])} ({span(s['queue'][m]['interval'])})" for m in names)],
            ["Right, if it sorted everything", *(f"{pct(s['all'][m]['accuracy'])} ({span(s['all'][m]['interval'])})" for m in names)],
            ["Macro-F1 on the test tenders", *(f"{s['test'][m]['macro_f1']:.2f} ({s['test'][m]['low']:.2f} to {s['test'][m]['high']:.2f})" for m in names)]]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def second_check(results, s, choice):
    audit = s["n_labelled"] - results["n_test"]
    return (f"These numbers come from {s['n_labelled']} labelled tenders: the {results['n_test']} test tenders, used here for the second time, and {audit} "
            f"that the first version had sorted on its own. Each one counts for the number of tenders it stands for. The guide was finished with the test "
            f"tenders at hand, and the {audit} others were drawn after that. On those the LLM was right {s['audit_right'][choice['main']]} times, "
            f"the small model {s['audit_right'][choice['small']]} times and the first version {s['audit_right'][choice['first']]} times.")


def blocks(results, frozen, second=None, choice=None):
    audited = extra("reports/audit.json", audit)
    new = [second_headline(second, choice), second_table(results, second, choice), second_check(results, second, choice)] if second else [""] * 3
    readme = [new[0], second and "![Share of the automatic answers that is right, against the share of tenders sorted automatically](reports/figures/versions.png)",
              *new[1:], labels(), second and "### First version", headline(results, frozen), audited, table(results, frozen), gain(results, frozen), curve(results),
              "[One-page summary](reports/summary.md) | Cross-validation of the [first](reports/cv.md)" + (" and [second](reports/second/cv.md)" if second else "")
              + " version | [Tenders per category](reports/spend_summary.md)"]
    summary = ["# Can Singapore's government tenders be categorised automatically?", new[0], labels(),
               "## What was built", "A model reads a tender description and picks one of the GeBIZ categories. When it is not sure enough, "
               "the tender goes to a review queue instead. The app sorts a CSV of tenders this way.",
               second and "## How the versions compare", *new[1:], second and "## The first version", headline(results, frozen), audited,
               gain(results, frozen), table(results, frozen),
               "## What to keep in mind", f"- There are 400 labels from before the first test, and {results['n_unclear']} of the {results['n_test']} test tenders were too unclear to categorise.\n"
               "- Few newer tenders are labelled, so the intervals are wide.\n- The data ends in March 2026 and is published once a year.\n"
               "- Dollar totals are estimates, because many award amounts are unit prices."]
    return ["\n\n".join(x for x in part if x) for part in (readme, summary)]


def fill(text, block):
    if START not in text or END not in text:
        raise SystemExit("README.md has lost a results marker.")
    return text[:text.index(START) + len(START)] + f"\n{block}\n" + text[text.index(END):]


if __name__ == "__main__":
    read = lambda f: json.loads(Path(f"reports/{f}.json").read_text())
    results, frozen, second, choice = (read(f) for f in ("test_results", "frozen", "second/results", "second/frozen"))
    figures.versions(second, choice, "reports/figures/versions.png")
    readme, summary = blocks(results, frozen, second, choice)
    Path("README.md").write_text(fill(Path("README.md").read_text(), readme))
    Path("reports/summary.md").write_text(summary + "\n")
