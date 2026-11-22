# Shared Claude instructions — FUSE on Human Annotators

Shared by everyone on the project (Yaniv & Ohad). Put project-wide guidelines here;
keep personal preferences in your own `~/.claude/CLAUDE.md` or `CLAUDE.local.md`.

## 1. Keep the rolling progress document up to date

The project's living record is the Google Doc
**"FUSE on Human Annotators: Progress Update"**:
https://docs.google.com/document/d/1Zsr_Y5Iax8SfreIJF5TE5SUnH0ADE3DeWreIkypeWz0/edit

It is what the mentor reads, and it is the canonical version. A Markdown mirror lives in
the repo at [docs/progress/progress_update.md](docs/progress/progress_update.md).

**Every meaningful piece of progress or valuable insight goes into this document**, in the
same session it happens. That includes:

- a new experiment result (with the numbers and where the results file is),
- a finding that changes the story (a method wins/loses, a hypothesis is refuted),
- a bug or pitfall that explains earlier numbers,
- a change of scope, plan or next steps,
- a new question for the mentor.

Routine work with nothing new to report (refactors, reruns that match) does not need an entry.

### The document is append-only

The mentor opens the doc, scrolls to the bottom and reads what is new. So:

- **Never delete or rewrite what is already in the doc.** That includes the Summary, earlier
  sections, numbers that turned out wrong, and earlier "Next steps" or "Questions" lists.
- **Every edit is a new dated entry added at the end of the doc.** Its heading starts
  with the date, e.g. `## 22 November 2026: FUSE vs Dawid–Skene at a shared cut-off`. If you
  add several things on the same day, put them under one entry for that day.
- **Each entry stands on its own.** Say what is new, give the numbers and the results files,
  and say what it changes in the overall picture. If the next steps or the questions for the
  mentor change, list them inside the entry rather than editing the old lists.
- **Refer back with internal links.** When an entry builds on, revises or contradicts
  something earlier, link to that earlier section. In the Google Doc, use a link to the
  heading; in the mirror, use a Markdown anchor such as
  `[First experiment: DICES](#first-experiment-dices)`.
- **A correction is a new entry too.** Link to the old text, state the old number and the
  corrected one, and explain why it changed. Leave the old text as it is.

### How to update

1. Read the current Google Doc first, especially the last few entries, so the new entry
   follows on from them and links to whatever it refers to.
2. Match the doc's style: plain, precise prose; every number traceable to a results file in
   the repo; confidence intervals where we have them; say plainly when a result is negative
   or not significant.
3. Append the entry to the Google Doc (Google Docs connector). Then refresh the repo mirror
   with [scripts/gdoc_to_md.py](scripts/gdoc_to_md.py), update the "Last synced" date in the
   mirror's header, and commit the mirror together with the code/results it describes.
4. If you cannot reach the Google Doc in a session, append the same dated entry to the end
   of the repo mirror, and say clearly in your reply that the Google Doc still needs it.
