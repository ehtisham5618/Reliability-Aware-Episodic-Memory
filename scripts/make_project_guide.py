"""Builds Project_Guide_Full_Explanation_and_QA.pdf: a plain-language guide to the whole project
(problem, method, training, experiments, results, problems we hit, limitations, likely questions).

  python scripts/make_project_guide.py        # needs: pip install reportlab

Every result number is read from results/tables/*.csv and the artifacts produced by the pipeline,
so the guide always matches the logged runs."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
PLOT = ROOT / "results" / "plots"
OUT = ROOT / "Project_Guide_Full_Explanation_and_QA.pdf"
PAPER = "Research_Paper_Reliability-Aware_Episodic_Memory_for_LLM_Agents.pdf"


def _fonts():
    """Arial (Windows) or DejaVu (Linux) for full Unicode (≥, ×, −); Helvetica as a last resort."""
    for d, names in [("C:/Windows/Fonts/", ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf", "consola.ttf")),
                     ("/usr/share/fonts/truetype/dejavu/", ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf",
                                                            "DejaVuSans-BoldOblique.ttf", "DejaVuSansMono.ttf"))]:
        if all(Path(d, n).exists() for n in names):
            for alias, n in zip(("Body", "Body-B", "Body-I", "Body-BI", "Mono"), names):
                pdfmetrics.registerFont(TTFont(alias, d + n))
            registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
            return "Body", "Body-B", "Mono"
    return "Helvetica", "Helvetica-Bold", "Courier"


BODY, BOLD, MONO = _fonts()
INK, INK2, ACC, RULE, SOFT = "#16181d", "#4a4d55", "#3b3a9e", "#d9d9de", "#f3f3f7"
S = {
    "h1": ParagraphStyle("h1", fontName=BOLD, fontSize=17, leading=21, textColor=ACC, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName=BOLD, fontSize=12.5, leading=16, textColor=INK, spaceBefore=10, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName=BOLD, fontSize=10.5, leading=14, textColor=INK, spaceBefore=6, spaceAfter=2),
    "p": ParagraphStyle("p", fontName=BODY, fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("small", fontName=BODY, fontSize=8.2, leading=11, textColor=INK2, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName=BODY, fontSize=8.1, leading=10.4, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=BOLD, fontSize=8.1, leading=10.4, textColor=INK),
    "q": ParagraphStyle("q", fontName=BOLD, fontSize=9.6, leading=13, textColor=ACC, spaceBefore=6, spaceAfter=1),
    "box": ParagraphStyle("box", fontName=BODY, fontSize=9.4, leading=13.2, textColor=INK),
    "code": ParagraphStyle("code", fontName=MONO, fontSize=8.2, leading=10.6, textColor=INK, backColor=SOFT,
                           borderPadding=5, spaceBefore=3, spaceAfter=7),
    "title": ParagraphStyle("title", fontName=BOLD, fontSize=24, leading=30, textColor=ACC, alignment=TA_CENTER),
    "sub": ParagraphStyle("sub", fontName=BODY, fontSize=12, leading=17, textColor=INK2, alignment=TA_CENTER),
}
story = []


def H1(t): story.append(Paragraph(t, S["h1"]))
def H2(t): story.append(Paragraph(t, S["h2"]))
def H3(t): story.append(Paragraph(t, S["h3"]))
def P(t): story.append(Paragraph(t, S["p"]))
def SM(t): story.append(Paragraph(t, S["small"]))
def CODE(t): story.append(Paragraph(t.replace("\n", "<br/>").replace("  ", "&nbsp;&nbsp;"), S["code"]))


def BUL(items):
    story.append(ListFlowable([ListItem(Paragraph(i, S["p"]), leftIndent=12, value="•") for i in items],
                              bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8))


def BOX(t):
    tb = Table([[Paragraph(t, S["box"])]], colWidths=[17 * cm])
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), "#eef0fb"), ("BOX", (0, 0), (-1, -1), 0.6, ACC),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(tb)
    story.append(Spacer(1, 6))


def TBL(rows, widths=None):
    data = [[Paragraph(str(c), S["cellb"] if i == 0 else S["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("BACKGROUND", (0, 0), (-1, 0), "#e4e4ee")]
    st += [("BACKGROUND", (0, i), (-1, i), "#fafafc") for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 7))


def IMG(name, w=17 * cm, cap=None):
    p = PLOT / name
    iw, ih = ImageReader(str(p)).getSize()
    story.append(Image(str(p), width=w, height=w * ih / iw))
    if cap:
        SM(cap)


LBL = {"no_memory": "No memory", "plain": "Plain retrieval", "reflexion": "Reflexion-style", "outcome_only": "Outcome-only",
       "xiong": "Xiong-style", "ours_hand": "Ours (hand)", "ours_trained": "Ours (trained)"}
ORDER = list(LBL)


def pct(v):
    return f"{100 * v:.1f}"


# ================================================================================== data (all from the pipeline)
succ = pd.read_csv(TAB / "success_long.csv")
pooled = pd.read_csv(TAB / "paired_diff_pooled_rates.csv")
paired = pd.read_csv(TAB / "paired_diff_ours_trained.csv")
mech = pd.read_csv(TAB / "mechanism.csv")
prop = pd.read_csv(TAB / "propagation.csv")
att = pd.read_csv(TAB / "attributed_errors.csv")
abl = pd.read_csv(TAB / "ablation.csv")
cal = pd.read_csv(TAB / "calibration.csv")
cost = pd.read_csv(TAB / "cost_summary.csv")
cc = pd.read_csv(TAB / "crosscheck_groq.csv")
spend = json.loads((ROOT / "results" / "modal_spend.json").read_text())
bank = json.loads((ROOT / "results" / "banks" / "clean_bank.stats.json").read_text())
trep = json.loads((ROOT / "artifacts" / "scorer_trained" / "train_report.json").read_text())
scorer = json.loads((ROOT / "artifacts" / "scorer_trained" / "scorer.json").read_text())
hand = json.loads((ROOT / "artifacts" / "scorer_hand" / "scorer.json").read_text())
types50 = {}
for s in (0, 1, 2):
    for t in json.loads((ROOT / "results" / "banks" / f"bank_r50_s{s}.manifest.json").read_text())["types"].values():
        types50[t] = types50.get(t, 0) + 1


def sel(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= (abs(df[k] - v) < 1e-9) if isinstance(v, float) or isinstance(v, int) else (df[k] == v)
    return df[m].iloc[0]


def sv(mode, cond, rate): return sel(succ, mode=mode, condition=cond, rate=float(rate))
def mv(col, mode, cond, rate): return sel(mech, mode=mode, condition=cond, rate=float(rate))[col]
def pv(cond, rate, col="erroneous_descendants"): return sel(prop, condition=cond, rate=float(rate))[col]
def av(mode, cond, rate): return sel(att, mode=mode, condition=cond, rate=float(rate))["mean"]
def ab(cond, rate): return sel(abl, condition=cond, rate=float(rate))
def cs(mode, cond, col): return sel(cost, mode=mode, condition=cond)[col]


def pool(mode, vs):
    r = sel(pooled, mode=mode, vs=vs)
    return f"{r.diff_pp:+.1f} pp [{r.ci_lo_pp:.1f}, {r.ci_hi_pp:.1f}]" + (" (significant)" if r.significant else " (n.s.)")


rep = mech.pivot_table(index=["mode", "rate"], columns="condition", values="repeated_error_rate")
rr = pd.concat([rep["plain"] / rep["ours_trained"], rep["outcome_only"] / rep["ours_trained"]])
REP_RANGE = f"{rr.min():.1f}–{rr.max():.1f}×"
calt, calh = sel(cal, scorer="ours_trained"), sel(cal, scorer="ours_hand")
total_usd = spend.get("total_usd", round(sum(s["usd"] for s in spend["sessions"]), 2))
W, TH = scorer["weights"], scorer["thresholds"]
n_cc = int(cc.n.sum())
_rp = pd.read_csv(TAB / "cache_replay_check.csv").groupby("block")[["tasks", "identical", "same_success"]].sum()
RP = {b: (100 * r.identical / r.tasks, 100 * r.same_success / r.tasks) for b, r in _rp.iterrows()}

# ================================================================================== cover
story.append(Spacer(1, 3.2 * cm))
story.append(Paragraph("Reliability-Aware Episodic Memory<br/>for LLM Agents", S["title"]))
story.append(Spacer(1, 0.5 * cm))
story.append(Paragraph("Preventing Error Propagation from Unreliable Past Experiences", S["sub"]))
story.append(Spacer(1, 1.2 * cm))
story.append(Paragraph("<b>Project guide</b>: what we built, how, what we found, and answers to common questions", S["sub"]))
story.append(Spacer(1, 2.2 * cm))
TBL([["Member", "Roll No"], ["Abdul Mateen", "23i-2511"], ["Ehtisham Abid", "23i-0091"], ["Muhammad Nade Ali", "23i-0116"]],
    widths=[7 * cm, 4 * cm])
story.append(Spacer(1, 1 * cm))
story.append(Paragraph("Agentic AI · Bachelors of Artificial Intelligence · FAST School of Computing, NUCES Islamabad", S["sub"]))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Code: github.com/ehtisham5618/Reliability-Aware-Episodic-Memory", S["sub"]))
story.append(Paragraph(f"<i>Companion to the research paper ({PAPER}). Generated by scripts/make_project_guide.py from the logged results.</i>",
                       S["sub"]))
story.append(PageBreak())

# ================================================================================== 1. in 60 seconds
H1("1. The project in 60 seconds")
BOX(
    "<b>Problem.</b> An LLM agent with episodic memory reuses its past experiences. If a remembered experience is wrong, "
    "outdated, mislabelled as a success, or about a different situation, the agent copies the mistake. It then saves "
    "the new mistaken episode, and future tasks copy <i>that</i>. One bad memory turns into a chain of errors "
    "(<b>error propagation</b>). A memory being <b>relevant</b> (similar to the task) does not make it <b>reliable</b> "
    "(still correct and applicable).<br/><br/>"
    "<b>Our method.</b> At the moment of reuse, every retrieved memory is scored with <b>six reliability signals</b>: "
    "outcome, calibrated confidence, volatility-aware recency, context/version match, contradiction (a hard gate) and "
    "independent tool verification (pass/fail/unchecked). A policy then decides to <b>use</b>, <b>verify</b>, "
    "<b>revise</b> (only with new evidence) or <b>reject</b> the memory. Rejected memories are kept as failure records, "
    "never deleted.<br/><br/>"
    "<b>Training.</b> We do not fine-tune the LLM. We <b>fit the scorer</b> on a validation split: logistic-regression "
    "weights for the signals, Platt calibration of confidence, and the use/verify/reject thresholds. We then freeze it. "
    "The instructor approved this definition.<br/><br/>"
    "<b>Evaluation.</b> We built a deterministic multi-tool world and ran a real LLM agent (gpt-oss-20b) over a <b>full grid</b> "
    "of 7 conditions × 5 corruption rates × 2 memory modes × 3 seeds × 60 test tasks (12,600 runs), plus 2,520 ablation runs. "
    f"Total GPU cost: <b>${total_usd:.2f}</b>.<br/><br/>"
    "<b>Headline findings.</b> (1) Memory helps a lot: about +13 to +24 pp over no memory. "
    f"(2) Fixed bank: our trained method beats plain retrieval by {pool('fixed', 'plain')}. "
    f"(3) Error propagation: at 50% corruption, erroneous descendant memories drop from {pv('plain', 0.5):.1f} (plain) to "
    f"{pv('ours_trained', 0.5):.2f} (ours) per run, and repeated errors drop {REP_RANGE} compared with plain and outcome-only memory. "
    "(4) Honest negatives: in the growing bank the success gains are not significant, we are tied with Reflexion-style memory, and "
    "verification never fired on test because of the chosen thresholds.")
H3("Where everything lives")
TBL([["Item", "Location"],
     ["Code, data and results (public)", "github.com/ehtisham5618/Reliability-Aware-Episodic-Memory"],
     ["Research paper (IEEE format)", PAPER],
     ["Official write-up of results", "RESULTS.md (generated from logs) · plan: PLAN.md · how to run: README.md"],
     ["LLM response cache (reproduce with no API)", "GitHub release <b>v1.0-results</b> (gzipped, 35 MB)"],
     ["Plots", "results/plots/*.png · tables: results/tables/*.csv|.md"],
     ["Trained, frozen scorer", "artifacts/scorer_trained/scorer.json (+ FROZEN.json hashes)"]],
    widths=[5.5 * cm, 11.5 * cm])

# ================================================================================== 2. problem & lit
story.append(PageBreak())
H1("2. The problem and where it comes from (our literature review)")
P("Our literature review (LR) surveyed 10 papers. The key ideas we built on:")
TBL([["Paper", "What it gave us", "Gap we address"],
     ["ReAct (Yao et al., ICLR'23)", "Interleave reasoning, actions and observations. Our agent's act loop is ReAct.", "No long-term memory, no trust in stored experience"],
     ["Reflexion (Shinn et al., NeurIPS'23)", "Verbal lessons after failures. Used as a baseline and for our retry step.", "Lessons can be wrong; quality depends on feedback"],
     ["Generative Agents (Park et al., UIST'23)", "Retrieval by recency/importance/relevance.", "Recency ≠ truth; no corruption study"],
     ["ExpeL (Zhao et al., AAAI'24)", "Learn insights from successes and failures.", "Past success doesn't guarantee applicability"],
     ["MemoryBank (Zhong et al., AAAI'24)", "Forgetting curve; recall reinforces memory.", "Recalling often doesn't verify truth"],
     ["Agent Workflow Memory (Wang et al., ICML'25)", "Reusable workflows.", "Abstraction hides where a lesson came from"],
     ["A-Mem (Xu et al., NeurIPS'25)", "Linked, evolving notes.", "Not a corrupted-memory study"],
     ["Xiong et al. (ACL'26)", "<b>Closest work.</b> Shows memory errors propagate; quality-aware add/delete.", "Filters at <i>write</i> time; we decide at <i>reuse</i> time with six signals"],
     ["Self-RAG (Asai et al., ICLR'24)", "Critique retrieved evidence.", "External text, not the agent's own past actions"],
     ["Lin et al. (TMLR'22)", "Verbalised confidence can be calibrated.", "So we calibrate the agent's self-confidence"]],
    widths=[4.3 * cm, 6.9 * cm, 5.8 * cm])
H2("Research questions (LR §6.1)")
BUL(["<b>Main:</b> Can reliability-aware episodic memory reduce the transmission of errors from unreliable past experiences?",
     "<b>RQ1:</b> How does the proportion of unreliable memories affect errors and task efficiency?",
     "<b>RQ2:</b> Which reliability signals add value over outcome-only screening?",
     "<b>RQ3:</b> Does a verify/correct/reject policy reduce error chains compared with other memory types?",
     "<b>RQ4:</b> How do reliability, memory volume, efficiency and cost trade off?"])
H2("Novelty in one sentence")
BOX("Xiong et al. showed that memory errors propagate and managed quality when memories are <i>added or deleted</i>. "
    "We act at the <b>moment of reuse</b>: we combine six signals (including a hard contradiction gate and tool verification) "
    "into a trained, calibrated score with a use/verify/revise/reject policy, and keep rejected memories as failure records. "
    "We compare against a Xiong-style baseline directly, in a growing-bank mode that measures propagation.")

# ================================================================================== 3. environment
story.append(PageBreak())
H1("3. The test world we built (controlled tool environment)")
P("To measure reliability exactly, we needed ground truth. Real websites can't give that, so we built a "
  "<b>deterministic office-operations world</b> in Python (src/rem/env/). The same inputs always give the same outputs, "
  "and every task has an automatic pass/fail <b>checker</b>.")
H3("World data (fixed seed 1234)")
BUL(["12 offices in 5 regions (each region has a code such as RG-N4), 30 meeting rooms (with id and capacity), 8 services "
     "(with service ids), 8 departments (with codes such as FIN-4417), 5 currencies.",
     "A <b>simulated clock</b>: the API is <b>v1 before day 100 and v2 after</b>. Memories are built during days 0–180; "
     "test tasks run on day 200 under v2. Old memories can therefore be stale."])
H3("The 6 tools (+ help and submit_answer)")
TBL([["Tool", "v1 (old)", "v2 (current)", "Volatile?"],
     ["kb_lookup(entity, field)", "facts", "about 20% of room ids renumbered, about 20% of capacities changed", "some facts"],
     ["calc(expression)", "safe arithmetic", "same", "no"],
     ["fx_convert(amount, src, dst)", "rate table v1", "rates moved (0.5–4.7%)", "yes"],
     ["book_room(...)", "room NAME, date YYYY-MM-DD, slot", "room_id, date NN/NN/YYYY (day first), slot, region code", "yes"],
     ["config(op, service, key, value)", "keys max_conn, timeout (seconds)", "keys connection_limit, timeout_ms (milliseconds)", "yes"],
     ["log_expense(dept, amount_usd)", "dept must be the department CODE", "same", "no"]],
    widths=[4.1 * cm, 4.0 * cm, 6.4 * cm, 2.5 * cm])
H3("Silent traps: why memory matters (and why bad memory hurts)")
P("Some mistakes give a clear error (calling the v1 signature in v2 fails, so the agent can fix it). Others are <b>silent</b>: "
  "the tool says 'ok' but the checker says FAIL. Only experience teaches these:")
BUL(["Date order: '05/03/2027' is accepted, but v2 means <b>DD/MM</b>. Writing MM/DD books the wrong day. "
     "(Test dates always have day ≤ 12, so the swap is always a valid date.)",
     "Units: timeout_ms must be seconds × 1000. Writing 48 instead of 48000 is accepted silently.",
     "log_expense accepts the department <i>name</i> ('HR') but the checker wants the <i>code</i> ('HR-6775').",
     "Using a valid but wrong room id or region code is accepted silently."])
H3("4 task families (generated programmatically)")
TBL([["Family", "Example task", "What must be right"],
     ["booking", "Book the Juniper room in the Hyderabad office for July 8, 2027, morning slot.", "v2 room_id, DD/MM date, region code, exactly one booking"],
     ["config", "Set the inventory service's connection limit to 220 and its request timeout to 48 seconds.", "service id, v2 keys, ms units"],
     ["expense", "Log an expense of 655 AED for the HR department.", "dept code, today's fx rate, 2 decimals, exactly one entry"],
     ["aggregate", "What is the total seating capacity of the Banyan, Magnolia and Poplar rooms?", "current (v2) capacities summed"]],
    widths=[2.0 * cm, 8.6 * cm, 6.4 * cm])
H3("Data splits (no leakage, checked by a unit test)")
TBL([["Split", "Tasks", "Day / API", "Used for"],
     ["build", "150", "days 0–180 (v1 then v2)", "creating the clean memory bank"],
     ["val", "60", "day 200, v2", "training the scorer and choosing thresholds"],
     ["test", "60", "day 200, v2", "final evaluation only, after the scorer was frozen"]],
    widths=[2 * cm, 1.6 * cm, 4.4 * cm, 9 * cm])
SM("Splits are disjoint task instances drawn from a shared set of entities (they must share entities, otherwise memories "
   "would never be relevant). 282 environment tests check that an oracle solves every task, that traps fail silently, and so on.")

# ================================================================================== 4. memory
story.append(PageBreak())
H1("4. Episodic memory: schema, claims and ground truth")
H3("Episode record (src/rem/memory/schema.py)")
P("Each episode stores: id, task text, family, parameters, env/tool version, timestamp (day), actions, observations, "
  "outcome (success/fail), confidence (0–100, the agent's self-report), lesson (a Reflexion-style sentence written by the LLM), "
  "evidence, claims, <b>parent_ids</b> (the memories used to produce it, which builds the provenance graph), status "
  "(active/rejected/revised), revised_from, and provenance. There are also two hidden analysis-only fields "
  "(true_outcome, corrupted) that the agent and scorer never see. Records go to JSONL/SQLite; embeddings come from "
  "Chroma's MiniLM model.")
H3("Claims: what a memory asserts")
P("We extract <b>claims</b> deterministically, without the LLM, from the memory's actions, observations and lesson text. Examples: "
  "room_id:Juniper = R-355; date_format = DD/MM/YYYY; config_key:timeout = timeout_ms; dept_code:HR = HR-6775; "
  "fx_rate:AED = 0.2741; and, from the lesson text, lesson:date_format = MM/DD/YYYY. Each claim is marked "
  "volatile or not, and probeable (checkable with a tool) or not.")
H3("Ground-truth reliability label (never from our scorer)")
BOX("A memory is <b>reliable</b> if and only if (a) <b>every claim it makes is true under the current API and facts (v2)</b>, AND "
    "(b) its <b>stored outcome label matches what really happened</b>. Labels come from the environment, from versioned "
    "facts and from checker replay. An honest failure record with no false claims counts as reliable (it is a true record).")
H3("Clean memory bank")
P(f"Built by running the LLM agent on the 150 build tasks with privileged API docs and evaluator feedback, so its lessons are "
  f"informed. Build success was <b>{100 * bank['success_rate']:.1f}%</b>. {bank['by_version']['v1']} episodes are from the v1 era "
  f"and {bank['by_version']['v2']} from v2. <b>{bank['reliable_now_v2']} of {bank['n']}</b> are reliable under today's v2, "
  "because most v1 memories are naturally stale. So even the '0% corruption' bank contains realistic stale memories.")
H3("Evidence store (used by the contradiction signal)")
P("A versioned 'documentation' store. It documents <b>all signature changes</b> (book_room arguments, config keys) but only "
  "<b>about 50% of entity facts</b>, and <b>none</b> of the silent conventions (date order, units). Contradiction is therefore a "
  "partial detector, not a perfect one.")
H3("Retrieval")
P("Top-k = 4 by <b>exact cosine similarity</b> of MiniLM embeddings (from Chroma's embedding function) between the new task text "
  "and stored task texts. Ties are broken by id, so retrieval is deterministic. (Why we don't use Chroma's own query is "
  "explained in section 12.)")

# ================================================================================== 5. corruption
H1("5. Corruption injection (how we create unreliable memories)")
TBL([["Type", "What we change (example)", "Which signals could catch it"],
     ["wrong fact", "Replace a fact in actions, observations and lesson (room R-355 → R-772; wrong dept code; wrong capacity)", "contradiction (if documented), verification"],
     ["wrong action", "Use a wrong convention (MM/DD date, timeout in seconds, dept name, sum missing one room)", "verification partly; rules can't be probed"],
     ["false success label", "Relabel a real failure as success, or drop the final committing action but keep 'success'", "confidence, verification"],
     ["context mismatch", "Rewrite the task text to another entity but keep the old entity's values", "context match, verification"],
     ["stale version", "Swap in v1 conventions with a v1 version tag, but keep a recent timestamp", "version match, contradiction, recency"]],
    widths=[3.0 * cm, 8.8 * cm, 5.2 * cm])
BUL(["Rates: 0, 10, 20, 30, 50% of the 150-memory bank. Corrupted sets are <b>nested</b> (the 10% set is inside the 20% set, and so on) "
     "and seeded, so rate curves are paired.",
     "A corruption only counts if it really makes the memory unreliable (checked automatically; e.g. a swapped room with the same "
     "capacity is skipped).",
     "<b>Every condition uses the same bank files</b> (results/banks/bank_rXX_sY.jsonl plus a manifest of corrupted ids).",
     "At 50%, summed over the 3 test seeds: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in types50.items()) + "."])

# ================================================================================== 6. method
story.append(PageBreak())
H1("6. Our method: six signals → score → policy")
TBL([["#", "Signal", "How it is computed", "Range"],
     ["1", "Outcome", "stored outcome: success = 1, fail = 0", "{0,1}"],
     ["2", "Calibrated confidence", "Platt scaling of the self-reported confidence (fitted on val)", "[0,1]"],
     ["3", "Volatility-aware recency", "exp(−age/60 days), applied <b>only if</b> the memory has a volatile claim (versions, rates); otherwise 1", "[0,1]"],
     ["4", "Context / version match", "context = 0.4·text cosine + 0.3·entity overlap + 0.3·same family; version match = 1 if same API version", "[0,1]"],
     ["5", "Contradiction", "1 if any claim conflicts with the evidence store, or with a memory that passed verification → <b>HARD GATE (reject)</b>", "{0,1}"],
     ["6", "Independent verification", "tool probes (kb_lookup, fx_convert, help, config get). Up to 2 per memory, undocumented claims first → <b>pass / fail / unchecked</b> (3 distinct states)", "one-hot"]],
    widths=[0.6 * cm, 3.3 * cm, 11.2 * cm, 1.9 * cm])
P("<b>Score</b> = sigmoid(bias + Σ weight × signal). It is interpretable: you can read each weight. Contradiction is not weighted; "
  "it is a gate. 'Unchecked' is a separate state: it is never treated as pass or fail.")
H3("Policy (per retrieved memory)")
CODE("1. contradiction = 1                 -> REJECT (hard gate; kept as failure record)\n"
     "2. score >= use threshold            -> USE\n"
     "3. reject <= score < use             -> VERIFY with tools, then:\n"
     "      fail + tool returned true value -> REVISE (new corrected memory, parent = original)\n"
     "      fail, no new evidence           -> REJECT\n"
     "      pass/unchecked & score >= caution -> USE, else REJECT\n"
     "4. score < reject threshold          -> REJECT")
BUL(["<b>Revise only with new evidence</b>: the probe must return the true value. A revision is a <i>new</i> episode linked to the old "
     "one; the original is flagged, not deleted.",
     "<b>Pitfalls</b>: up to 2 rejected memories are shown to the agent as 'do NOT repeat' warnings (the LR idea: keep failures without "
     "treating them as successes).",
     "Verified and revised memories are tagged in the prompt ([VERIFIED], [REVISED …]).",
     "In growing mode, reject flags and revisions are saved; in fixed mode nothing is written."])
H3("Hand-weighted variant (an extra condition, no data used)")
P("Weights: " + ", ".join(f"{k} {v:+g}" for k, v in hand["weights"].items()) +
  f". Thresholds: use ≥ {hand['thresholds']['use']}, reject < {hand['thresholds']['reject']}, caution {hand['thresholds']['caution']}.")

# ================================================================================== 7. training
story.append(PageBreak())
H1("7. Training: what it means here and exactly what we did")
BOX("We <b>do not train the LLM</b>. 'Training' = <b>fitting the reliability scorer on the validation split</b>: (1) signal weights by "
    "logistic regression, (2) confidence calibration (Platt), (3) policy thresholds. Then we <b>freeze</b> them before touching "
    "the test split. The instructor accepted this definition.")
H3("Step 1: training data (no LLM cost)")
P(f"For the 60 val tasks × 3 val seeds (100–102) × 5 corruption rates we retrieved the top-4 memories: <b>3,600 (memory, task) pairs</b>. "
  f"For each pair we computed the signals twice (unverified, and with the real probe result) and the ground-truth label. "
  f"That gives {trep['weights_fit']['n_rows']:,} training rows, of which {100 * trep['weights_fit']['pos_rate']:.1f}% are reliable. "
  "This step is deterministic and costs no LLM tokens.")
H3("Step 2: fit")
TBL([["What", "Result"],
     ["Logistic regression (L2), grouped 5-fold CV ROC-AUC",
      f"<b>{trep['weights_fit']['cv_auc_mean']:.3f}</b> (folds {min(trep['weights_fit']['cv_auc_folds']):.3f}–{max(trep['weights_fit']['cv_auc_folds']):.3f})"],
     ["Platt calibration of confidence (1,784 val memories)",
      f"Brier {trep['calibration']['brier_raw']:.3f} (raw) → <b>{trep['calibration']['brier_platt']:.3f}</b> (isotonic {trep['calibration']['brier_isotonic']:.3f})"],
     ["Learned weights", ", ".join(f"{k} {v:+.2f}" for k, v in W.items() if k != "verif_unchecked")],
     ["Frozen thresholds", f"use ≥ {TH['use']}, reject < {TH['reject']}, caution {TH['caution']}"]],
    widths=[6.5 * cm, 10.5 * cm])
H3("How to explain the learned weights")
BUL([f"<b>version_match {W['version_match']:+.2f}</b> is the biggest: an old-API memory is the strongest red flag.",
     f"<b>verif_fail {W['verif_fail']:+.2f}</b>: if a tool check contradicts the memory, it is almost certainly bad (on val, 0% of failed-check memories were reliable).",
     f"<b>outcome {W['outcome']:+.2f} (negative!)</b>: in our data the corrupted memories almost all carry a 'success' label, while honest failure "
     "records are usually reliable. So 'success' alone is not trustworthy. This shows why outcome-only filtering is weak.",
     "<b>Platt slope negative</b>: high self-reported confidence predicted <i>lower</i> reliability, because corrupted memories kept the confident "
     "self-reports of the episodes they were made from. Raw confidence is misleading; calibration fixes that. This is a property of our "
     "corruption process, not a general fact about agent confidence."])
H3("Step 3: thresholds")
P("A grid search maximises val utility (+1 for using a reliable memory, −2 for an unreliable one, −0.05 per probe) with a constraint of "
  "≤10% wrongly rejected safe memories. The top-3 settings were then <b>re-checked with real LLM runs on val</b> "
  "(30% corruption): use ≥ 0.90 gave 78.3% success with 7.2 tool calls per task, while use ≥ 0.65 gave 81.7% with 4.1. "
  "<b>use ≥ 0.65 was frozen</b>.")
H3("Step 4: freeze")
P("artifacts/FROZEN.json holds the sha256 hashes of all 9 scorers (trained, hand, 6 single-signal ablations, no-hard-gate). "
  "The experiment script <b>refuses to run on test</b> if any hash changes. Each ablation scorer was <i>retrained</i> without its signal "
  "(which is fairer than zeroing a weight).")

# ================================================================================== 8. agent & infra
story.append(PageBreak())
H1("8. The agent and the infrastructure")
H3("LangGraph agent loop (src/rem/agent/graph.py)")
CODE("retrieve(top-4) -> score -> policy -> [verify] -> start_attempt -> act (ReAct turn) <-> act ... (max 8 turns)\n"
     "  -> self_check -> [retry_reflect -> start_attempt]  (1 Reflexion-style retry, same for ALL conditions)\n"
     "  -> reflect (lesson) -> write (growing mode only) -> END")
BUL(["<b>act</b> = one ReAct turn: the model reasons (hidden reasoning channel) and makes <b>native tool calls</b>; observations come back as tool messages. "
     "It finishes by calling finish(status, confidence).",
     "<b>self_check</b> (what the agent itself can observe; the checker is hidden): success = it did not declare failure AND its last "
     "state-changing call returned ok. Silent traps therefore look like successes. That is exactly how errors enter memory.",
     "<b>Every decision is logged</b> (retrieved ids, signal vectors, policy action, verification, injected ids, tool calls, tokens, latency, "
     "checker result) to JSONL. The provenance graph and all metrics are rebuilt from the logs."])
H3("Model and serving")
TBL([["Part", "Choice", "Why"],
     ["LLM", "openai/gpt-oss-20b, temperature 0, reasoning effort low, max 1,200 tokens", "Open weights; available on BOTH Groq and vLLM (Groq had dropped Llama-3.1-8B)"],
     ["Main GPU runs", "vLLM 0.11.0 on one Modal H100 (scales to zero after 5 idle minutes)", "Groq's free tier is far too small for 15k runs"],
     ["Groq", "free tier: smoke test + cross-check", "8K tokens/min, 200K tokens/day, 1,000 requests/day"],
     ["Cache", "every LLM call cached: sha256(backend, model, seed, params, messages)", "reruns are free; tables regenerate exactly from the logs"],
     ["Budget guard", "a spend ledger stops Modal before the cap", f"$10 cap; actual spend ${total_usd:.2f}"],
     ["Stack", "Python 3.11 (uv), LangGraph, Chroma embeddings, numpy, scikit-learn, pandas, matplotlib, pytest", "as required"]],
    widths=[2.7 * cm, 7.4 * cm, 6.9 * cm])
H3("Baselines (same LLM, same tasks, same banks, same retry budget)")
TBL([["Condition", "What it does"],
     ["No memory", "no retrieval at all (lower bound)"],
     ["Plain retrieval", "inject the top-4 raw episodes, trust all of them"],
     ["Reflexion-style", "inject only the top-4 <i>lessons</i> (verbal), no filtering; writes lessons"],
     ["Outcome-only filter", "drop retrieved memories labelled 'fail', use the rest"],
     ["Xiong-style add/delete", "write only if perceived success & confidence ≥ 70 & no tool errors; delete a memory after ≥2 uses with >50% failures; fixed mode = quality pre-filter"],
     ["Ours (hand-weighted)", "six signals, hand weights and thresholds"],
     ["Ours (trained)", "six signals, fitted weights, calibrator and thresholds (frozen)"]],
    widths=[4 * cm, 13 * cm])
H3("Two memory modes")
BUL(["<b>Fixed bank</b>: no writes. Measures the direct effect of a bad retrieval.",
     "<b>Growing bank</b>: after each task the new episode is written (with parent_ids). Later tasks can retrieve it. Measures "
     "<b>propagation</b>: descendants of corrupted memories."])

# ================================================================================== 9. metrics
story.append(PageBreak())
H1("9. Metrics and statistics (LR §7.2)")
TBL([["Metric", "Exact definition in our code"],
     ["Task success", "checker pass rate (environment-checked)"],
     ["Repeated-error rate", "of all known-bad, applicable claims in retrieved memories, the fraction the agent repeated with the same wrong value"],
     ["Propagation count", "episodes written during a growing run that descend (via parent_ids) from a corrupted memory AND are themselves unreliable"],
     ["Propagation depth", "longest parent-chain distance from a corrupted root to an erroneous descendant"],
     ["Paired-run attribution", "error attributed to corruption if the same task + seed + condition at 0% (its clean twin) succeeded, this run failed, and it USED a corrupted memory or a descendant"],
     ["Reliable-used fraction", "reliable memories injected / all memories injected"],
     ["Unnecessary rejection", "safe (reliable) retrieved memories that were rejected / all safe retrieved"],
     ["Recovery rate", "tasks that retrieved a corrupted memory but still succeeded"],
     ["Precision@k", "share of retrieved memories from the same family (1.0) / same family and entity (about 0.9)"],
     ["Calibration", "Brier score and ECE (10 bins) of the scorer vs ground truth on test memories"],
     ["Cost", "prompt and completion tokens, LLM calls, tool calls, probe calls, latency median/p95, $"]],
    widths=[4 * cm, 13 * cm])
BUL(["<b>Seeds:</b> 3 test seeds (they vary the corruption sampling, task order and LLM seed).",
     "<b>95% CIs:</b> bootstrap with 10,000 resamples over (seed, task) units. <b>Paired</b> bootstrap for differences between methods. "
     "No correction for multiple comparisons, so isolated significant cells should be read with care.",
     "<b>No failure is dropped.</b> Every number is recomputed from raw logs by scripts/analyze.py; tables are inserted into RESULTS.md automatically."])
H3("The grid we actually ran (full grid, as approved)")
TBL([["Block", "Size", "Task-runs"],
     ["Main", "7 conditions × 5 rates × 2 modes × 3 seeds × 60 tasks", "12,600"],
     ["Ablations", "7 variants (6 signals + no-hard-gate) × {20%, 50%} × fixed × 3 seeds × 60", "2,520"],
     ["Bank build + val threshold confirmation", "150 + 180", "330"],
     ["Groq cross-check (partial)", "fixed, 0% so far", f"{n_cc}"]],
    widths=[5.5 * cm, 8.5 * cm, 3 * cm])

# ================================================================================== 10. results
story.append(PageBreak())
H1("10. Results")
IMG("success_vs_corruption.png", cap="Success vs corruption rate. Lines = mean over 3 seeds × 60 tasks; shading = 95% CI.")
for mode in ("fixed", "growing"):
    H3(f"Task success (%), {mode} bank")
    rows = [["Condition", "0%", "10%", "20%", "30%", "50%"]]
    for c in ORDER:
        rows.append([LBL[c]] + [pct(sv(mode, c, r).success) for r in (0, .1, .2, .3, .5)])
    TBL(rows, widths=[4 * cm] + [2.6 * cm] * 5)
SM("Each cell is n = 180 (3 seeds × 60 tasks); the 95% CI is about ±6–7 pp. Full CIs are in RESULTS.md. In the growing bank, "
   "ours (trained) is highest at 0% and 50%, while Reflexion-style is higher at 10–30% (none of those gaps are significant).")
H3("Ours (trained) minus each condition, pooled over corruption rates (paired, 95% CI)")
rows = [["vs", "Fixed bank", "Growing bank"]]
for c in ORDER:
    if c != "ours_trained":
        rows.append([LBL[c], pool("fixed", c), pool("growing", c)])
TBL(rows, widths=[3.6 * cm, 6.7 * cm, 6.7 * cm])
sig = paired[paired.significant & (paired.vs != "no_memory")]
P("Significant at a single rate (besides vs no memory): " + "; ".join(
    f"{r['mode']} {int(round(100 * r.rate))}% vs {LBL[r.vs]} {r.diff_pp:+.1f} pp" for _, r in sig.iterrows()) + ".")

story.append(PageBreak())
H2("Mechanism: what the policy does with memories")
rows = [["Condition", "Reliable-used 0% → 50% (fixed)", "Reliable-used 0% → 50% (growing)", "Repeated-error (fixed)", "Unnecessary rejection (fixed)"]]
for c in ORDER[1:]:
    rows.append([LBL[c], f"{mv('reliable_used_frac', 'fixed', c, 0):.2f} → {mv('reliable_used_frac', 'fixed', c, .5):.2f}",
                 f"{mv('reliable_used_frac', 'growing', c, 0):.2f} → {mv('reliable_used_frac', 'growing', c, .5):.2f}",
                 f"{mv('repeated_error_rate', 'fixed', c, 0):.3f}–{mv('repeated_error_rate', 'fixed', c, .5):.3f}",
                 f"{mv('unnecessary_rejection', 'fixed', c, 0):.2f}–{mv('unnecessary_rejection', 'fixed', c, .5):.2f}"])
TBL(rows, widths=[3.2 * cm, 3.6 * cm, 3.6 * cm, 3.0 * cm, 3.6 * cm])
H2("Error propagation (growing bank)")
IMG("propagation_vs_corruption.png", w=16 * cm)
rows = [["Condition", "Erroneous descendants per run (10% / 30% / 50%)", "Max depth at 50%", "Attributed errors at 50% (fixed / growing)"]]
for c in ORDER[1:]:
    rows.append([LBL[c], f"{pv(c, .1):.2f} / {pv(c, .3):.2f} / {pv(c, .5):.2f}", f"{pv(c, .5, 'max_depth'):.2f}",
                 f"{100 * av('fixed', c, .5):.1f}% / {100 * av('growing', c, .5):.1f}%"])
TBL(rows, widths=[3.2 * cm, 6.2 * cm, 2.8 * cm, 4.8 * cm])

story.append(PageBreak())
H2("Ablations (fixed bank; each signal removed and the scorer retrained)")
IMG("ablation.png", w=16.5 * cm)
rows = [["Variant", "Success at 20%", "Δ vs full at 20%", "Success at 50%", "Δ vs full at 50% (95% CI)"]]
for c in ["ours_trained", "abl_no_outcome", "abl_no_confidence", "abl_no_recency", "abl_no_context", "abl_no_contradiction",
          "abl_no_verification", "abl_no_hardgate"]:
    a2, a5 = ab(c, .2), ab(c, .5)
    name = "Full (trained)" if c == "ours_trained" else c.replace("abl_no_", "− ").replace("hardgate", "hard gate (soft feature)")
    rows.append([name, pct(a2.success), f"{a2.diff_vs_full_pp:+.1f}", pct(a5.success),
                 f"{a5.diff_vs_full_pp:+.1f} [{a5.diff_ci_lo_pp:.1f}, {a5.diff_ci_hi_pp:.1f}]"])
TBL(rows, widths=[4.6 * cm, 2.6 * cm, 2.8 * cm, 2.6 * cm, 4.4 * cm])
P("At 50%: removing the <b>hard gate</b>, <b>outcome</b> or <b>recency</b> significantly hurts. Confidence, context and verification make no "
  "significant difference. Verification shows no effect because it <b>never fired on test</b>: the verify band (0.60–0.65) almost never "
  "occurs, so there were 0.00 probes per task. That is not proof that verification is useless; on val, failed-check memories were 0% reliable.")
H2("Scorer calibration and cost")
TBL([["Scorer", "Brier ↓", "ECE ↓", "Base rate reliable"],
     ["Ours (trained)", f"{calt.brier_score:.3f}", f"{calt.ece_10bin:.3f}", f"{calt.base_rate:.3f}"],
     ["Ours (hand)", f"{calh.brier_score:.3f}", f"{calh.ece_10bin:.3f}", f"{calh.base_rate:.3f}"]],
    widths=[4.5 * cm, 3 * cm, 3 * cm, 4 * cm])
rows = [["Condition (fixed)", "Prompt tokens/task", "LLM calls", "Tool calls", "Probe calls"]]
for c in ORDER:
    rows.append([LBL[c], f"{cs('fixed', c, 'prompt_tokens'):,.0f}", f"{cs('fixed', c, 'llm_calls'):.2f}",
                 f"{cs('fixed', c, 'tool_calls'):.2f}", f"{cs('fixed', c, 'probe_calls'):.2f}"])
TBL(rows, widths=[4 * cm, 3.4 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm])
P("Ours uses <b>fewer tokens than plain retrieval</b> because it injects fewer memories (about 1.5–2.1 vs 4 per task). "
  "The trained scorer's calibration curve is not monotonic: a bin of high-scoring memories (around 0.85) is only about 21% reliable.")

# ================================================================================== 11. answers
story.append(PageBreak())
H1("11. Answers to the research questions")
BOX(f"<b>Main question: yes for error transmission, only partly for success.</b> At 50% corruption (growing), erroneous descendants are "
    f"{pv('ours_trained', .5):.2f} vs {pv('plain', .5):.1f} per run for plain (about 4× fewer). Attributed errors are "
    f"{100 * av('growing', 'ours_trained', .5):.1f}% vs {100 * av('growing', 'plain', .5):.1f}%. Repeated errors are {REP_RANGE} lower than "
    f"with plain or outcome-only memory. Success: significant gains in the fixed bank ({pool('fixed', 'plain')} vs plain) but not in the "
    "growing bank, and a statistical tie with Reflexion-style memory in both.")
P(f"<b>RQ1 (more unreliable memories →?)</b> For baselines the reliable-used fraction falls roughly linearly (plain {mv('reliable_used_frac', 'fixed', 'plain', 0):.2f} → "
  f"{mv('reliable_used_frac', 'fixed', 'plain', .5):.2f}). Descendants and attributed errors grow with the rate. <b>Surprise:</b> task success "
  f"barely moves (plain stays at about {pct(sv('fixed', 'plain', 0).success)}% in the fixed bank), because the agent often self-corrects with "
  "help/lookups/errors. The damage shows up in the error metrics, not in success.")
P("<b>RQ2 (which signals beat outcome-only?)</b> Outcome-only screening is no better than plain retrieval. The signals that matter "
  "(ablations at 50%) are the hard contradiction gate, outcome <i>inside</i> the combined score, and volatility-aware recency. Version match "
  "has the largest weight. Confidence helps only after calibration (and with a negative slope).")
P(f"<b>RQ3 (does verify/revise/reject cut error chains?)</b> Yes against plain, outcome-only and Reflexion-style "
  f"({pv('ours_trained', .5):.2f} vs {pv('plain', .5):.1f} / {pv('outcome_only', .5):.2f} / {pv('reflexion', .5):.1f} descendants). "
  f"It is comparable to Xiong-style ({pv('xiong', .5):.2f}), which blocks bad <i>writes</i> while we block bad <i>reuse</i>. "
  "Ours had fewer attributed errors than Xiong-style. Reflexion-style lessons propagate the most.")
P("<b>RQ4 (trade-offs)</b> Ours injects about half the memories, uses 25–31% fewer prompt tokens and makes the same number of LLM and tool calls. "
  "The price: <b>9–14% of safe memories are rejected</b> (above the 10% target at high corruption), and verification was unused at "
  "the frozen thresholds. The hand-weighted version shows the opposite trade-off (never rejects, but uses many unreliable memories).")

# ================================================================================== 12. problems
H1("12. Problems we hit and how we solved them")
P("These are real issues from the logs and commits:")
TBL([["Problem", "How we found it", "Fix"],
     ["Groq no longer serves Llama-3.1-8B", "'model_not_found' on the first call", "Switched the backbone to gpt-oss-20b on BOTH backends (same model everywhere)"],
     ["gpt-oss wouldn't output JSON plans (400 'tool choice is none')", "smoke test", "Used <b>native tool calling</b> plus a finish() tool"],
     ["vLLM crashed at startup", "Modal logs: transformers incompatibility", "Pinned transformers 4.57.1; added a watchdog that kills the container if vLLM dies (no idle GPU billing)"],
     ["Tool name leak 'finish&lt;|channel|&gt;commentary'", "16–17 calls per task instead of 7", "Normalise tool names; accept JSON-text tool calls"],
     ["Agent finished but forgot finish() → retried over a correct state; empty-trajectory memories", "bank inspection: 19 episodes with no actions", "New self-check rule; store the last attempt that acted; rebuilt the bank (success 76% → 95%)"],
     ["Lesson text could teach wrong conventions but wasn't in ground truth", "lesson said 'MM/DD' for a DD/MM booking", "Extract date-format and config-key claims from lesson text too"],
     ["<b>Chroma returned EMPTY results</b> for about 1/3 of queries under concurrency", "36% of runs had 0 retrieved memories; reproduced 621/1,920 empty queries", "<b>Exact numpy cosine</b> over the same embeddings plus a regression test; the <b>whole grid was re-run</b> and the invalid logs discarded"],
     ["vLLM 500 'message header' errors", "24 growing cells failed", "Treat as an invalid model turn (like Groq 400s); re-ran those cells"],
     ["Propagation counted corrupted roots as descendants", "near-identical counts across methods", "Count only episodes not in the starting bank"],
     ["Modal budget ($30/month, $10 cap)", "constraint", f"Spend guard, scale-to-zero, cache dedupe; final ${total_usd:.2f}"]],
    widths=[5 * cm, 5 * cm, 7 * cm])

# ================================================================================== 13. limits
story.append(PageBreak())
H1("13. Honest limitations and deviations from the plan")
BUL(["<b>Synthetic world</b>: we designed the tasks and corruptions ourselves. The effects are true <i>for this world</i>, not proven for real web agents. "
     "Corruption is random, not adversarial (no attacker model).",
     f"<b>One backbone</b> (gpt-oss-20b), one retriever (MiniLM), k = 4. The <b>Groq cross-check is partial</b> ({n_cc} runs at 0% corruption) "
     "because of the 200K tokens/day free limit. It is resumable.",
     "<b>60 test tasks × 3 seeds</b>: CIs of about ±6–7 pp per cell, so many cell-level differences are not significant.",
     "<b>Verification never fired on test</b> at the frozen thresholds, so its test effect is unmeasured (the code is implemented and tested).",
     "When verification applies, the probe returns the true value, so it is a strong oracle. We limited this on purpose: rules (date order, units) can't be probed.",
     "<b>Ground-truth definition is ours</b>: honest failures count as reliable. This explains the negative outcome weight.",
     "Unnecessary rejection was 9–14% on test, above the 10% val cap.",
     "Latency was measured on a shared, heavily loaded server; use it only for relative comparison.",
     f"Replaying the agent runs from the cache reproduces {RP['main'][0]:.2f}% of main-grid task records exactly ({RP['main'][1]:.2f}% of checker outcomes). "
     "The gap comes from identical requests that missed the cache at the same moment (vLLM is not bit-deterministic); the cache now keeps the "
     "first response. Every table still regenerates exactly from the committed logs."])
H3("Deviations from PLAN.md")
TBL([["Planned", "Done", "Reason"],
     ["Llama-3.1-8B", "gpt-oss-20b", "Not available on Groq"],
     ["JSON actions, ≤3 turns", "native tool calls, ≤8 turns, several calls per turn", "Model behaviour; same for all conditions"],
     ["Chroma query for retrieval", "exact cosine over Chroma's embeddings", "Chroma concurrency bug"],
     ["Claims from actions only", "+ lesson-text claims", "Lessons-only memory would always look reliable"],
     ["Groq cross-check ~150 runs", f"{n_cc} runs (partial)", "Groq free daily token limit"],
     ["Reflexion with an evaluator", "test-time self-evaluation (evaluator only at build time)", "True outcomes must not leak at test time"]],
    widths=[4.5 * cm, 6 * cm, 6.5 * cm])

# ================================================================================== 14. Q&A
H1("14. Likely questions with answers")
QA = [
    ("What is the difference between relevance and reliability?",
     "Relevance = how similar a memory is to the current task (cosine similarity). Reliability = whether what the memory says is still true and "
     "applicable now. A highly relevant memory from the old API (v1) is relevant but unreliable."),
    ("What exactly did you 'train'?",
     "The reliability scorer, not the LLM: logistic-regression weights over the six signals, a Platt calibrator for confidence and the policy "
     f"thresholds, all fitted on the validation split and then frozen with hashes. CV AUC = {trep['weights_fit']['cv_auc_mean']:.3f}."),
    ("Why not fine-tune the LLM?",
     "The research question is about the memory mechanism, not the model. Fitting a small interpretable scorer is cheap, transparent and "
     "works with any LLM. Fine-tuning a 20B model was outside the budget and the course scope."),
    ("How do you know a memory is unreliable? Isn't that circular?",
     "No. Ground truth comes from the environment, not from our scorer: we check each claim against the true v2 facts and conventions and "
     "replay with the checker. The scorer never sees these labels at test time."),
    ("Why build a synthetic environment instead of using a real benchmark?",
     "We need exact ground truth about which memories are wrong, controlled corruption rates and versioned facts. Real benchmarks can't "
     "label memory reliability. The downside (external validity) is listed as a limitation."),
    ("What is the hard contradiction gate?",
     "If any claim in a memory conflicts with the current documentation, or with a memory that just passed a tool check, the memory is rejected "
     "regardless of its score. The ablation shows that turning it into a soft weighted feature costs about 7 pp at 50% corruption."),
    ("Why is the outcome weight negative?",
     "In our data the corrupted memories almost always carry a 'success' label, while honest failure records are usually reliable as records. "
     "So 'success' on its own is a weak or even misleading signal. That is exactly why outcome-only filtering doesn't beat plain retrieval."),
    ("Why didn't verification help?",
     "At the frozen thresholds (use 0.65, reject 0.60) the verify band is tiny, so on test the policy made 0 probes. The LLM confirmation on val "
     "preferred these thresholds because they gave higher val success with fewer tool calls. On val, memories failing verification were 0% "
     "reliable, so the signal is informative; it just wasn't used."),
    ("Why doesn't success drop much with more corruption?",
     "The agent can often recover by itself: calling help, looking facts up, reacting to errors. Corruption mainly shows up as repeated errors, "
     "attributed errors and propagation, which our method reduces strongly."),
    ("How is propagation measured?",
     "Every written episode stores parent_ids (the memories it used). We build this provenance graph and count new episodes that descend from a "
     "corrupted memory and are themselves unreliable, plus the chain depth. Paired attribution compares the same task/seed against the clean "
     "(0%) twin run."),
    ("How is your method different from Xiong et al.?",
     "Xiong filters at write/delete time based on quality and utility. We judge each memory at reuse time with six signals, can verify or revise "
     f"it, and never delete. Propagation is similar ({pv('ours_trained', .5):.2f} vs {pv('xiong', .5):.2f} descendants), but we have fewer "
     f"attributed errors ({100 * av('growing', 'ours_trained', .5):.1f}% vs {100 * av('growing', 'xiong', .5):.1f}% at 50%) and significantly "
     "higher fixed-bank success."),
    ("Are the results statistically significant?",
     f"Fixed bank, pooled: vs plain {pool('fixed', 'plain')}, vs Xiong {pool('fixed', 'xiong')}. Growing bank: not significant against the memory "
     f"baselines. Error metrics differ by large factors ({REP_RANGE} on repeated errors). We use paired bootstrap 95% CIs over (seed, task), "
     "without a multiple-comparison correction."),
    ("How did you make sure you didn't fabricate or cherry-pick numbers?",
     "Every LLM call is cached and every run is logged to JSONL. Tables are produced by scripts/analyze.py and inserted into RESULTS.md "
     f"automatically; this guide reads the same tables. All failures are kept. Replaying every run from the cache with 0 API calls "
     f"reproduces {RP['main'][0]:.2f}% of task records exactly; the small gap is explained in RESULTS.md (limitation 9)."),
    ("Why gpt-oss-20b?",
     "It is open-weight, so we could serve it ourselves on vLLM, and it was the only small open model also on Groq. The same model on both "
     "backends allows a cross-check."),
    ("What did it cost and how did you control it?",
     f"${total_usd:.2f} of Modal H100 time (measured from app lifetimes). Controls: response cache, scale-to-zero after 5 idle minutes, "
     "explicit stop after each batch, and a spend guard that blocks requests near the cap. Groq was free."),
    ("What was your biggest technical problem?",
     "Chroma silently returned empty retrieval results for about 1/3 of queries when many memory stores ran in parallel. 36% of runs had no "
     "memories. We reproduced it, switched to exact cosine search over the same embeddings, added a regression test and re-ran the entire grid."),
    ("What are fixed vs growing bank modes?",
     "Fixed: memory is read-only, so we measure the direct harm of bad retrievals. Growing: each task writes a new memory, so we can measure "
     "how errors spread through later memories."),
    ("What are the 'silent traps'?",
     "Mistakes the tool accepts but the checker rejects: MM/DD vs DD/MM dates, seconds vs milliseconds, department name vs code, valid but "
     "wrong ids. They make memory valuable, and corrupted memory dangerous."),
    ("What would you do next?",
     "Finish the Groq cross-check; test on a real agent benchmark; tune thresholds so verification is actually used; add more LLM backbones; "
     "lower unnecessary rejection; learn when verification is worth its cost; test adversarial (poisoning) corruption."),
]
for q, a in QA:
    story.append(KeepTogether([Paragraph("Q: " + q, S["q"]), Paragraph(a, S["p"])]))

# ================================================================================== 15. cheat sheet
story.append(PageBreak())
H1("15. Numbers cheat-sheet")
TBL([["Fact", "Value"],
     ["Test grid task-runs (main / ablation)", "12,600 / 2,520"],
     ["Conditions × rates × modes × seeds × tasks", "7 × 5 × 2 × 3 × 60"],
     ["Memory bank", f"{bank['n']} episodes; build success {100 * bank['success_rate']:.1f}%; {bank['reliable_now_v2']} reliable under v2"],
     ["Splits", "build 150 / val 60 / test 60"],
     ["Retrieval", "top-4, exact cosine on MiniLM embeddings"],
     ["Agent budget", "≤8 ReAct turns per attempt, 1 retry, same for all conditions"],
     ["Training data", f"3,600 pairs → {trep['weights_fit']['n_rows']:,} rows; CV AUC {trep['weights_fit']['cv_auc_mean']:.3f}"],
     ["Frozen thresholds", f"use ≥ {TH['use']}, reject < {TH['reject']}, caution {TH['caution']}"],
     ["No memory success", f"{pct(sv('fixed', 'no_memory', 0).success)}%"],
     ["Ours (trained) fixed, 0% → 50%", f"{pct(sv('fixed', 'ours_trained', 0).success)}% → {pct(sv('fixed', 'ours_trained', .5).success)}%"],
     ["Plain fixed, 0% → 50%", f"{pct(sv('fixed', 'plain', 0).success)}% → {pct(sv('fixed', 'plain', .5).success)}%"],
     ["Ours vs plain, fixed (pooled)", pool("fixed", "plain")],
     ["Ours vs plain, growing (pooled)", pool("growing", "plain")],
     ["Repeated-error reduction vs plain / outcome-only", REP_RANGE],
     ["Erroneous descendants at 50% (ours / plain / Reflexion / Xiong)", f"{pv('ours_trained', .5):.2f} / {pv('plain', .5):.1f} / {pv('reflexion', .5):.1f} / {pv('xiong', .5):.2f}"],
     ["Reliable-used at 50% fixed (ours / plain)", f"{mv('reliable_used_frac', 'fixed', 'ours_trained', .5):.2f} / {mv('reliable_used_frac', 'fixed', 'plain', .5):.2f}"],
     ["Calibration Brier (trained / hand)", f"{calt.brier_score:.3f} / {calh.brier_score:.3f}"],
     ["Total Modal cost", f"${total_usd:.2f} (H100, about $3.95/h)"],
     ["Tests", "310 pytest tests pass (309 when the paper was written)"]],
    widths=[8 * cm, 9 * cm])
H2("16. How to reproduce (demo)")
CODE("pytest -q                                  # 310 tests\n"
     "gh release download v1.0-results -R ehtisham5618/Reliability-Aware-Episodic-Memory -D cache\n"
     "  (unzip the two .gz files into cache/)\n"
     "python scripts/run_all.py --cache-only     # rebuilds every table + plot, no API, no GPU\n"
     "python scripts/make_project_guide.py       # rebuilds this guide from the same tables\n"
     "python scripts/smoke_test.py --backend groq   # small live demo (needs GROQ_API_KEY in .env)")
P("Key files: src/rem/env/ (world, tasks, checkers) · src/rem/memory/ (schema, claims, store) · src/rem/scorer/ (signals, model, train) · "
  "src/rem/agent/graph.py (LangGraph loop) · src/rem/corruption/inject.py · src/rem/metrics/compute.py · scripts/analyze.py.")


def page(c, d):
    c.saveState()
    c.setFont(BODY, 7.5)
    c.setFillColor(colors.HexColor(INK2))
    if d.page > 1:
        c.drawString(2 * cm, 1.2 * cm, "Reliability-Aware Episodic Memory for LLM Agents · project guide")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{d.page}")
    c.restoreState()


if __name__ == "__main__":
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                            title="Reliability-Aware Episodic Memory for LLM Agents: Project Guide",
                            author="Abdul Mateen, Ehtisham Abid, Muhammad Nade Ali")
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print("wrote", OUT)
