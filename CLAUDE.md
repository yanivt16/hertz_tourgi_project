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

### How the doc is organised

The mentor asked (29 November 2026) for a running doc where each new update appears **at the
top**, with its date, so he can see what was added and comment on it, and for separate tabs for
the details. The doc now has these tabs:

- **Updates**: dated updates, newest first. This is what the mentor reads.
- **Detector**: how the shared-error detector works and how it compares with Jaffe et al. 2016.
- **Experiments**: one short section per experiment, each with the same four fields: *Data*,
  *What we did*, *Result*, *What went wrong*.
- **Older updates**: earlier updates, moved there unchanged.
- **24 Nov report (old format)**: kept as it is, because the mentor's comments are anchored to it.

### Never rewrite what is already there

- **Never delete or rewrite earlier text**, in any tab. That includes numbers that turned out
  wrong and earlier "next steps" or "questions" lists. Moving an old update to *Older updates*
  without changing it is fine.
- **A correction is new text too.** Put it in a new update: link to the old text, give the old
  number and the corrected one, and explain why it changed.

### Adding an update

- **Each update is a new dated section at the top of the Updates tab**, just below the intro
  lines and above the previous update. Its heading is the date, e.g. `9 December 2026`. If you
  add several things on the same day, put them under that day's update.
- **Each update stands on its own.** Start with a short "In short" list. Then say what is new,
  give the numbers, and say what it changes in the overall picture. If the next steps or the
  questions for the mentor change, list them inside the update rather than editing old lists.
- **Each new experiment also gets its own section at the end of the Experiments tab**, with the
  four fields and the results file in the repo. The update in *Updates* summarises it and links to
  that section.
- **Refer back with internal links.** When an update builds on, revises or contradicts something
  earlier, link to that heading (Insert > Link > Headings; in the API, a link to the heading id
  and tab id). In the mirror, use a Markdown anchor.
- **Write plainly.** The mentor asked for text he can follow on the first read: short
  paragraphs, one point each, no unexplained jargon. Every number must be traceable to a results
  file in the repo. Give confidence intervals where we have them, and say plainly when a result
  is negative or not significant.

### How to update

1. Read the current Google Doc first, every tab. Look especially at the top update and the end of
   the Experiments tab, so the new text follows on from them and links to what it refers to.
2. Push the code and results behind the numbers to GitHub, so they can be traced.
3. Add the update and the Experiments section to the Google Doc (Google Docs connector). Then
   refresh the repo mirror with [scripts/gdoc_to_md.py](scripts/gdoc_to_md.py), which writes every
   tab. Update the "Last synced" date in the mirror's header, and commit the mirror together with
   the code and results it describes.
4. If you cannot edit the Google Doc in a session, write the update in a dated file under
   `docs/progress/` and say clearly in your reply that the Google Doc still needs it. Don't
   regenerate the mirror over text that is only in the mirror.
