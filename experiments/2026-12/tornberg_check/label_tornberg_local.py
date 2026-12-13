"""Score the 500 senator tweets of Tornberg (2024) with local open-weight LLMs (Apple MLX).

Each (model, prompt) pair is one LLM rater. Score = log P(Yes) - log P(No) for "is the senator a
Democrat?" (prompt "dem"), or its negative for "is the senator a Republican?" (prompt "rep"), so a
higher score always means Democrat. No prompt was tuned on these tweets.

    python label_tornberg_local.py REPO --model mlx-community/Qwen3-8B-4bit --prompt dem [--limit 20 --check]
"""
import argparse, html, sys, time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ANSWER = "Answer with exactly one word: Yes or No."
BASE = ("You will see a tweet posted in 2020 by a member of the United States Senate. "
        "Judge from the content of the tweet which party the senator belongs to. ")
PROMPTS = {"dem": (BASE + "Is the senator a Democrat? " + ANSWER, "Democrat", 1.0),
           "rep": (BASE + "Is the senator a Republican? " + ANSWER, "Republican", -1.0)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="dem", choices=list(PROMPTS))
    ap.add_argument("--limit", type=int); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.repo + "/scripts")
    from local_llm import YesNoScorer
    system, party, sign = PROMPTS[a.prompt]
    t = pd.read_csv(HERE / "data" / "US_sample_tweets.csv").drop_duplicates("id").sort_values("id")
    if a.limit: t = t.iloc[: a.limit]
    msg = lambda s: f"Tweet: {html.unescape(s)}\n\nIs the senator who posted this tweet a {party}? Answer Yes or No."
    sc = YesNoScorer(a.model, system)
    if a.check: print(sc.check(msg(t.text.iloc[0])), flush=True)
    rows, t0 = [], time.time()
    for iid, text, gold in zip(t.id, t.text, t.party):
        ly, ln = sc.score(msg(text))
        rows.append({"item_id": iid, "score_democrat": sign * (ly - ln), "log_p_yes": ly, "log_p_no": ln})
    df = pd.DataFrame(rows)
    y = (t.party.values == "Democrat")
    acc = ((df.score_democrat.values > 0) == y).mean()
    print(f"{a.model} / {a.prompt}: {len(df)} tweets in {time.time()-t0:.0f}s, accuracy at 0 {acc:.3f}, share called Democrat {(df.score_democrat > 0).mean():.2f}", flush=True)
    if not a.limit:
        out = HERE / "llm_scores"; out.mkdir(exist_ok=True)
        df.to_csv(out / f"{a.model.split('/')[-1]}_{a.prompt}.csv", index=False)

if __name__ == "__main__":
    main()
