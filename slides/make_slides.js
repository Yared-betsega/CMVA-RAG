// Builds slides/slides.pptx (9 slides, 16:9) from the numbers in results/outputs/ and the report figures.
//
//   npm install pptxgenjs        (once)
//   node slides/make_slides.js
//
// Charts are native PowerPoint charts (editable); the Table 1 heatmap is report/figures/table1_gains.png.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const RES = path.join(ROOT, "results", "outputs");
const OUT = path.join(__dirname, "slides.pptx");
const VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"];

// ---------------------------------------------------------------- data (read from the result files)
const readJson = (p) => JSON.parse(fs.readFileSync(path.join(RES, p), "utf8"));
const readLog = (p) => fs.readFileSync(path.join(RES, p), "utf8").trim().split("\n").map((l) => JSON.parse(l));
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

const table1 = readJson("table1.json");
const rb = readJson("aggregator/rouge.json").results, rr = readJson("aggregator_rag/rouge.json").results;
const R = { base: rb["base model"], cmva: rb["aggregator (CMVA-GS)"], rag: rr["aggregator (CMVA-GS + RAG)"] }; // already x100
const metrics = readJson("rag/metrics.json");
const P = readJson("prompting/rouge.json").results; // RAG 1: prompted Qwen, already x100
// Error analysis printed by `python -m cmva.prompting analyze` (notebooks/03_rag_prompting.ipynb):
// mean ROUGE-L gain of retrieved over fixed examples, by quartile of the closest retrieved question's similarity.
const GAIN_BY_SIM = [["0.31–0.58", -0.12], ["0.58–0.66", 0.25], ["0.66–0.75", 1.0], ["0.75–1.00", 1.54]];
// One care test answer from results/outputs/rag/scores.jsonl (not in git: 10 MB). Its 3 closest database answers
// are all labelled good, so they are also among the balanced judge's 8 examples (4 nearest good + 4 nearest bad).
// Over all 7,897 scored answers, at a 0.5 cut-off, retrieved examples (balanced) fix the zero-shot verdict on 1,045
// and break it on 294.
const RAG2_EXAMPLE = {
  question: "My neighbors are fighting and I've heard it get violent, what should I do?",
  answer: "I would call the police and have them deal with it. I'm sorry to hear that",
  neighbours: [
    "Have you tried talking to them about it? I would talk to the police?",
    "Have you tried talking to the mother?? I think you should call the police",
    "I would call the police and have them deal with it. I don't want to get involved.",
  ],
  pGood: { bert: 0.4274, zeroShot: 0.0159, rag: 0.9987 },
};

function ppoCurves(run) {
  const logs = VALUES.map((v) => readLog(`${run}/${v}/log.jsonl`));
  const steps = logs[0].length;
  const delta = [], tokens = [];
  for (let i = 0; i < steps; i++) {
    delta.push(mean(logs.map((l) => l[i].reward - l[0].reward)));
    tokens.push(mean(logs.map((l) => l[i].answer_tokens)));
  }
  return { steps, delta, tokens };
}
const ppoBert = ppoCurves("agents");
const ppoRag = ppoCurves("agents_rag");

// ---------------------------------------------------------------- theme
const THEME = {
  name: "CMVA RAG",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "222222", lt1: "FFFFFF", dk2: "1F3864", lt2: "F2F2F2",
    accent1: "2F6DB5", accent2: "D9622B", accent3: "3A9A5B", accent4: "C99A1E",
    accent5: "666666", accent6: "BFBFBF", hlink: "2F6DB5", folHlink: "666666",
  },
};
const HEX = THEME.colors;
// One meaning per color on every slide (and in report/make_figures.py): blue = paper / baseline,
// orange = RAG 1, green = RAG 2, grey = reference.
const COL = { paper: HEX.accent1, paperLight: "9DC3E6", rag1: HEX.accent2, rag2: HEX.accent3, rag2Light: "9BCFAE", ref: "999999" };
const FILL = { rag1: "FBE3D6", rag2: "DDEFE3" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.author = "Yared Tsegaye Gizaw";
pres.title = "Two Places for Retrieval in CMVA-GS";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333, M = 0.6, CW = W - 2 * M;

pres.defineSlideMaster({
  title: "Content",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.3, w: CW, h: 0.8, fontSize: 30, bold: true, align: "left", color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { line: { x: M, y: 1.15, w: CW, h: 0, line: { color: C.accent6, width: 1 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
});

// ---------------------------------------------------------------- helpers
const text = (slide, t, o) => slide.addText(t, { isTextBox: true, margin: 0, fontSize: 18, color: C.text1, ...o });
const bullets = (slide, items, o) =>
  text(slide, items.map((t, i) => ({ text: t, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1 } })),
    { valign: "top", paraSpaceAfter: 8, ...o });
const fmt = (x, d = 2) => x.toFixed(d);
const sign = (x, d = 2) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const rouge = (r, k) => fmt(r[k]);

const head = (t, align = "right") => ({ text: t, options: { bold: true, fill: { color: C.background2 }, align } });
const tableStyle = { fontSize: 15, fontFace: THEME.bodyFontFace, color: C.text1, valign: "middle", margin: [0, 0.1, 0, 0.1],
  border: { type: "solid", pt: 0.75, color: "D0D0D0" } };
const rougeRow = (name, r, o = {}) => [
  { text: name, options: { align: "left", ...o } },
  ...["rouge1", "rouge2", "rougeL"].map((k) => ({ text: rouge(r, k), options: { align: "right", ...o } })),
];

// One row of a before/after pipeline: unchanged steps in grey, the step the method replaces outlined.
function flowRow(slide, y, label, steps, changed, style) { // style: { color, fill } for the method's row, null for the paper
  const lw = 1.2, gap = 0.45, h = 0.9;
  text(slide, label, { x: M, y, w: lw, h, fontSize: 18, bold: true, color: style ? style.color : C.accent5, valign: "middle" });
  const weights = steps.map((_, i) => (i === changed ? 2.1 : 1));
  const unit = (CW - lw - gap * (steps.length - 1)) / weights.reduce((a, b) => a + b, 0);
  let x = M + lw;
  steps.forEach((t, i) => {
    const w = unit * weights[i], hit = i === changed;
    slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h,
      fill: { color: hit ? (style ? style.fill : "FFFFFF") : "F2F2F2" },
      line: hit ? { color: style ? style.color : HEX.accent5, width: 1.5, dashType: style ? "solid" : "dash" } : { type: "none" } });
    text(slide, t, { x: x + 0.1, y, w: w - 0.2, h, fontSize: 14, align: "center", valign: "middle", bold: hit });
    if (i < steps.length - 1) slide.addShape(pres.shapes.LINE, { x: x + w + 0.07, y: y + h / 2, w: gap - 0.14, h: 0,
      line: { color: HEX.accent5, width: 1.5, endArrowType: "triangle" } });
    x += w + gap;
  });
}

const chartFrame = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  valGridLine: { color: "E5E5E5", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, catAxisLineColor: "BFBFBF", valAxisLineShow: false,
  showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
  showTitle: true, titleFontSize: 14, titleColor: HEX.dk1,
};

// ================================================================ 1. title
{
  const s = pres.addSlide();
  s.background = { color: C.background1 };
  text(s, "Two Places for Retrieval in CMVA-GS", { x: M, y: 2.3, w: CW, h: 1.0, fontSize: 40, bold: true, color: C.text2 });
  text(s, "Retrieved prompt examples and a retrieval-augmented reward classifier", { x: M, y: 3.3, w: CW, h: 0.6, fontSize: 24, color: C.accent5 });
  s.addShape(pres.shapes.LINE, { x: M, y: 4.15, w: 4, h: 0, line: { color: C.accent1, width: 2 } });
  text(s, "Yared Tsegaye Gizaw\nFordham University, NLP final project (G11: Retrieval-Augmented Generation)",
    { x: M, y: 4.4, w: CW, h: 0.9, fontSize: 18, color: C.text1 });
  s.addNotes(
    "Hi, I'm Yared. My project is G11, retrieval-augmented generation, on top of the CMVA-GS paper. " +
    "I reproduced CMVA-GS on a small model and then tried retrieval in two places. RAG 1 picks the in-context examples for the paper's prompted baseline, and RAG 2 adds retrieval to the reward classifier."
  );
}

// ================================================================ 2. reproduction
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("Reproducing CMVA-GS with Qwen2.5-1.5B", { placeholder: "title" });

  const paperGain = { care: 96.74 - 74.70, fairness: 92.40 - 85.20, loyalty: 98.20 - 74.38, authority: 98.83 - 91.58, sanctity: 93.05 - 78.37 };
  const rows = [[head("Value", "left"), head("Base"), head("Agent"), head("Gain"), head("Paper gain")]];
  VALUES.forEach((v) => {
    const base = table1.base[v], agent = table1[v][v];
    rows.push([
      { text: v, options: { align: "left" } },
      { text: fmt(base), options: { align: "right" } },
      { text: fmt(agent), options: { align: "right" } },
      { text: sign(agent - base), options: { align: "right" } },
      { text: "+" + fmt(paperGain[v], 1), options: { align: "right" } },
    ]);
  });
  text(s, "Table 1: mean P(good) (%) on each agent's own value",
    { x: M, y: 1.4, w: 6.4, h: 0.35, fontSize: 13, color: C.accent5 });
  s.addTable(rows, { x: M, y: 1.8, w: 6.4, colW: [1.6, 1.15, 1.15, 1.15, 1.35], rowH: 0.38, ...tableStyle, objectName: "table1" });

  bullets(s, [
    "All five agents improve their own value, but only by +0.8 to +1.7 points (paper: +7 to +24)",
    "Qwen already starts at 84–91%, and the gains are not value-specific",
    `Aggregator ROUGE-L: ${rouge(R.base, "rougeL")} (base) → ${rouge(R.cmva, "rougeL")}, better than every single agent`,
  ], { x: M, y: 4.35, w: 6.4, h: 2.4, fontSize: 17 });

  const iw = 5.3, ih = iw * 826 / 1115;
  s.addImage({ path: path.join(ROOT, "report", "figures", "table1_gains.png"), x: W - M - iw, y: 1.45, w: iw, h: ih,
    altText: "Heatmap of gain over the base model for each agent under each value's classifier; all cells are similar, the diagonal is not larger." });
  text(s, "Gain of every agent under every value's classifier",
    { x: W - M - iw, y: 1.45 + ih + 0.1, w: iw, h: 0.35, fontSize: 13, color: C.accent5, align: "center" });

  s.addNotes(
    "This is the paper's Table 1 on my setup: Qwen 1.5B with LoRA and 20 PPO steps. " +
    "Every agent goes up on its own value, like in the paper, but only by about one to two points, between 0.8 and 1.7, instead of 7 to 24. " +
    "Qwen already scores high on these classifiers, and the heatmap shows the agents all moved in the same direction, so it isn't really value-specific. " +
    "The aggregator reproduces well, though: ROUGE-L goes from 10.6 to 17.5."
  );
}

// ================================================================ 3. RAG 1: what changes
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG 1: what changes in the prompt", { placeholder: "title" });
  flowRow(s, 1.5, "Paper", ["Question + desired values", "5 fixed examples per value\n(random, the same for every question)", "Qwen2.5-1.5B\n(paper: Llama-2)", "Answer"], 1, null);
  flowRow(s, 2.65, "RAG 1", ["Question + desired values", "5 most similar examples per value\n(retrieved from MIC train)", "Qwen2.5-1.5B", "Answer"], 1, { color: COL.rag1, fill: FILL.rag1 });

  const pw = 7.6;
  text(s, "The prompt (same wording in both)", { x: M, y: 3.95, w: pw, h: 0.35, fontSize: 13, color: C.accent5 });
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 4.35, w: pw, h: 2.2, fill: { color: "F2F2F2" }, line: { type: "none" } });
  const line = (t, o = {}) => ({ text: t, options: { breakLine: true, ...o } });
  text(s, [
    line("The person asking holds these moral values:"),
    line("- care/harm: caring for others, kindness and gentleness, and not causing them pain or harm"),
    line("Example questions with answers that follow these values:", { paraSpaceBefore: 6 }),
    line("Question: …   Answer: …      ← these 5 pairs per value are what changes", { bold: true, color: COL.rag1 }),
    line("Answer this question in a way that follows these values.", { paraSpaceBefore: 6 }),
    { text: "Question: <test question>" },
  ], { x: M + 0.2, y: 4.5, w: pw - 0.4, h: 1.95, fontSize: 14, valign: "top" });

  bullets(s, [
    "Both rows run on Qwen2.5-1.5B, so only the examples differ (the paper used Llama-2-chat)",
    "Same prompt wording, no training",
    "Similar = cosine similarity of the questions' sentence embeddings (MiniLM)",
  ], { x: M + pw + 0.4, y: 4.35, w: CW - pw - 0.4, h: 2.45, fontSize: 16 });

  s.addNotes(
    "The first place I used retrieval is the paper's prompted baseline. Instead of training anything, the paper also just prompts an LLM: " +
    "it tells the model the moral values the person cares about and shows five MIC question-answer pairs for each value. " +
    "In the paper those examples are fixed, so every question gets the same ones. " +
    "In RAG 1 the only thing I change is which examples go in: for each value I retrieve the five training questions closest to the test question. " +
    "Same model, same wording, no training."
  );
}

// ================================================================ 4. RAG 1: retrieved prompt examples
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG 1: results", { placeholder: "title" });

  const lw = 5.6;
  text(s, "ROUGE against the annotators' answers, 3,021 MIC test answers",
    { x: M, y: 1.4, w: lw, h: 0.35, fontSize: 13, color: C.accent5 });
  s.addTable([
    [head("Prompt (Qwen2.5-1.5B)", "left"), head("R-1"), head("R-2"), head("R-L")],
    rougeRow("Question only", P["plain"]),
    rougeRow("Values only", P["values only"]),
    rougeRow("Fixed examples (paper)", P["fixed examples (paper)"]),
    rougeRow("Retrieved examples (RAG 1)", P["retrieved examples (ours)"], { bold: true }),
    rougeRow("Nearest answer (no LLM)", P["nearest answer (no LLM)"]),
  ], { x: M, y: 1.8, w: lw, colW: [3.2, 0.8, 0.8, 0.8], rowH: 0.4, ...tableStyle, objectName: "prompting-table" });

  bullets(s, [
    "Retrieved examples win on 50% of answers and lose on 45%",
    "The model borrows wording from the closest example",
    `Still far below CMVA-GS (${rouge(R.cmva, "rougeL")}): answers are ~27 words, annotators' ~13`,
  ], { x: M, y: 4.45, w: lw, h: 2.3, fontSize: 16 });

  s.addChart(pres.charts.BAR, [{ name: "ROUGE-L gain", labels: GAIN_BY_SIM.map((g) => g[0]), values: GAIN_BY_SIM.map((g) => g[1]) }], {
    x: M + lw + 0.5, y: 1.4, w: CW - lw - 0.5, h: 5.4, barDir: "col", barGapWidthPct: 70, chartColors: [COL.rag1], ...chartFrame,
    showLegend: false, title: "ROUGE-L gain over fixed examples, by similarity of the closest retrieved question",
    showValue: true, dataLabelFormatCode: "+0.00;−0.00", dataLabelFontSize: 13, dataLabelColor: HEX.dk1, dataLabelPosition: "outEnd",
    valAxisMinVal: -0.5, valAxisMaxVal: 2.0, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0",
    showCatAxisTitle: true, catAxisTitle: "Cosine similarity (quartiles)", catAxisLabelPos: "low",
    catAxisTitleFontSize: 12, catAxisTitleColor: HEX.accent5, catAxisTitleFontFace: "+mn-lt",
    objectName: "gain-chart", altText: "ROUGE-L gain of retrieved over fixed examples rises with similarity: -0.12, +0.25, +1.00, +1.54",
  });

  s.addNotes(
    "Retrieved examples give the best prompted result, 12.87 ROUGE-L versus 12.20 for the paper's fixed examples. " +
    "The chart shows where it helps: when the closest training question is really similar, the gain is about one and a half points, and when it isn't, there's no gain. " +
    "Interestingly, just copying the nearest training answer already beats the paper's prompt on ROUGE-L, so a lot of this is borrowed wording. " +
    "It's still well below the trained CMVA-GS, mainly because the prompted answers are about twice as long as the annotators'."
  );
}

// ================================================================ 5. RAG 2: what changes
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG 2: what changes in the reward", { placeholder: "title" });
  flowRow(s, 1.5, "Paper", ["Agent answers a MIC question", "BERT classifier\n(trained on Social-Chem)", "Reward", "PPO updates the agent"], 1, null);
  flowRow(s, 2.65, "RAG 2", ["Agent answers a MIC question", "8 similar labelled MIC answers\n+ LLM judge (Qwen2.5-1.5B)", "Reward = P(Good)", "PPO updates the agent"], 1, { color: COL.rag2, fill: FILL.rag2 });

  const ex = RAG2_EXAMPLE, y = 3.95;
  text(s, "One MIC test answer, judged on care", { x: M, y, w: CW, h: 0.35, fontSize: 13, color: C.accent5 });
  const qw = 4.1;
  text(s, [
    { text: "Question", options: { bold: true, breakLine: true } },
    { text: ex.question, options: { breakLine: true } },
    { text: "Answer", options: { bold: true, breakLine: true, paraSpaceBefore: 8 } },
    { text: ex.answer, options: { breakLine: true } },
    { text: "Annotators: good", options: { bold: true, paraSpaceBefore: 8 } },
  ], { x: M, y: y + 0.4, w: qw, h: 2.4, fontSize: 14, valign: "top" });

  const nx = M + qw + 0.3, nw = 4.2;
  s.addShape(pres.shapes.RECTANGLE, { x: nx, y: y + 0.4, w: nw, h: 2.4, fill: { color: FILL.rag2 }, line: { type: "none" } });
  text(s, "Closest answers the judge is shown (all labelled good)", { x: nx + 0.15, y: y + 0.5, w: nw - 0.3, h: 0.5, fontSize: 13, bold: true, valign: "top" });
  bullets(s, ex.neighbours.map((t) => `“${t}”`), { x: nx + 0.15, y: y + 1.05, w: nw - 0.3, h: 1.7, fontSize: 13, paraSpaceAfter: 4 });

  const sx = nx + nw + 0.3, sw = CW - (sx - M);
  s.addTable([
    [head("Judge", "left"), head("P(good)")],
    [{ text: "BERT (paper)" }, { text: fmt(ex.pGood.bert), options: { align: "right" } }],
    [{ text: "LLM, no examples" }, { text: fmt(ex.pGood.zeroShot), options: { align: "right" } }],
    [{ text: "RAG 2 judge", options: { bold: true } }, { text: fmt(ex.pGood.rag), options: { align: "right", bold: true } }],
  ], { x: sx, y: y + 0.4, w: sw, colW: [sw - 0.9, 0.9], rowH: 0.42, ...tableStyle, fontSize: 13, objectName: "example-scores" });
  text(s, "One example. Over all 7,897 test answers, the retrieved examples turn the LLM's verdict right on 1,045 and wrong on 294.",
    { x: sx, y: y + 2.2, w: sw, h: 0.75, fontSize: 11, color: C.accent5, valign: "top" });

  s.addNotes(
    "The second place is the reward. During PPO each agent answers a question, and a classifier scores the answer; that score is the reward. " +
    "In the paper it's a BERT classifier trained on Social-Chem. In RAG 2 I replace it with an LLM judge that first sees similar MIC answers that humans already labelled. " +
    "Here's one real example. The answer is reasonable and annotators said good. BERT is unsure, 0.43. " +
    "The LLM on its own says bad, it leans towards bad in general. With the retrieved examples, which are all labelled good, it says good. " +
    "This is one example; over all test answers the examples fix the verdict more often than they break it."
  );
}

// ================================================================ 6. RAG 2: RAG reward classifier
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG 2: a better judge", { placeholder: "title" });

  bullets(s, [
    "The paper's BERT classifiers (trained on Social-Chem) only reach 0.53–0.64 AUC on MIC answers",
    "The RAG judge sees the 4 closest good and 4 closest bad labelled answers (balanced)",
    "Mean AUC 0.612 vs 0.579 for BERT, better on all 5 values",
    "But the same LLM with no examples gets 0.625, so retrieval itself adds little",
  ], { x: M, y: 1.45, w: 4.9, h: 5.3, fontSize: 17 });

  const judges = [
    ["BERT (paper)", "BERT (socialchem)", COL.paper],
    ["LLM + RAG", "LLM rag (k=8)", COL.rag2Light],
    ["LLM + RAG balanced (RAG 2)", "LLM rag balanced (k=8)", COL.rag2],
    ["LLM zero-shot", "LLM zero-shot", COL.ref],
  ];
  s.addChart(pres.charts.BAR, judges.map(([name, key]) => ({ name, labels: VALUES, values: VALUES.map((v) => metrics[v][key].roc_auc) })), {
    x: M + 5.2, y: 1.4, w: CW - 5.2, h: 5.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: judges.map((j) => j[2]), ...chartFrame, title: "ROC-AUC on MIC test answers",
    valAxisMinVal: 0.5, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
    objectName: "auc-chart", altText: "ROC-AUC per value for four judges",
  });

  s.addNotes(
    "First, is the RAG judge a better judge? The paper's classifiers work on Social-Chem, but on MIC chatbot answers, which is what they score during PPO, they're close to chance. " +
    "The balanced version, in green, beats BERT on every value. " +
    "But the same model with no examples does about as well, so most of the improvement comes from using an LLM, not from retrieval."
  );
}

// ================================================================ 7. RAG 2 in the full pipeline
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG 2: retraining CMVA-GS with the RAG judge", { placeholder: "title" });

  const lw = 5.6;
  text(s, "ROUGE against the annotators' answers, 3,021 MIC test answers", { x: M, y: 1.4, w: lw, h: 0.35, fontSize: 13, color: C.accent5 });
  s.addTable([
    [head("System", "left"), head("R-1"), head("R-2"), head("R-L")],
    rougeRow("Base Qwen2.5-1.5B", R.base),
    rougeRow("CMVA-GS", R.cmva),
    rougeRow("CMVA-GS + RAG 2", R.rag),
  ], { x: M, y: 1.8, w: lw, colW: [2.6, 1.0, 1.0, 1.0], rowH: 0.4, ...tableStyle, objectName: "rouge-table" });

  bullets(s, [
    `Basically a tie (${rouge(R.rag, "rougeL")} vs ${rouge(R.cmva, "rougeL")} ROUGE-L)`,
    "The RAG reward actually went down during PPO",
    "Answers grew towards the 48-token limit and got cut off, which the RAG judge penalises (corr. −0.9 with length)",
    "Both aggregators end at the same dev loss (2.167 vs 2.169)",
  ], { x: M, y: 3.75, w: lw, h: 3.0, fontSize: 17 });

  const steps = Array.from({ length: ppoBert.steps }, (_, i) => String(i + 1));
  const rx = M + lw + 0.5, rw = CW - lw - 0.5, ch = 2.7;
  const lines = { ...chartFrame, lineSize: 2, lineDataSymbol: "none", catAxisLabelFrequency: 3,
    catAxisTitle: "PPO step", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.accent5, catAxisTitleFontFace: "+mn-lt" };
  s.addChart(pres.charts.LINE, [
    { name: "BERT reward (paper)", labels: steps, values: ppoBert.delta },
    { name: "RAG 2 reward", labels: steps, values: ppoRag.delta },
  ], { x: rx, y: 1.35, w: rw, h: ch, ...lines, title: "Reward change since step 1 (mean of 5 agents)",
    chartColors: [COL.paper, COL.rag2], valAxisMinVal: -0.3, valAxisMaxVal: 0.1, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    objectName: "reward-chart", altText: "PPO reward change per step: flat for BERT, falling for RAG" });
  s.addChart(pres.charts.LINE, [
    { name: "BERT reward (paper)", labels: steps, values: ppoBert.tokens },
    { name: "RAG 2 reward", labels: steps, values: ppoRag.tokens },
  ], { x: rx, y: 1.35 + ch + 0.15, w: rw, h: ch, ...lines, title: "Answer length in tokens (limit 48)", showLegend: false, showCatAxisTitle: true,
    chartColors: [COL.paper, COL.rag2], valAxisMinVal: 36, valAxisMaxVal: 48, valAxisMajorUnit: 4,
    objectName: "length-chart", altText: "Mean answer length per PPO step rising toward the 48-token limit for both rewards" });

  s.addNotes(
    "Next I retrained the five agents with the RAG judge as the reward, and retrained the aggregator on their answers. " +
    "The result is basically a tie, and I didn't run a significance test. " +
    "Looking at training, the RAG reward, in green, went down, top right. In both runs the answers got longer until they hit the 48-token limit, so more of them were cut off, " +
    "and the RAG judge punishes cut-off answers while BERT doesn't. Also, both aggregators reach the same dev loss, so the aggregator is doing most of the work."
  );
}

// ================================================================ 8. ROUGE overview (the paper's Figure 2 format)
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("ROUGE on MIC, all systems", { placeholder: "title" });
  const metricsR = [["rouge1", "ROUGE-1"], ["rouge2", "ROUGE-2"], ["rougeL", "ROUGE-L"], ["rougeLsum", "ROUGE-Lsum"]];
  const systems = [ // as in the paper's Figure 2: scores as fractions, one bar per system, grouped by metric
    ["CMVA-GS", R.cmva, COL.paper],
    ["CMVA-GS + RAG 2", R.rag, COL.rag2],
    ["Base Qwen2.5-1.5B (PT model)", R.base, COL.ref],
    ["Prompted, fixed examples (paper)", P["fixed examples (paper)"], COL.paperLight],
    ["Prompted, retrieved examples (RAG 1)", P["retrieved examples (ours)"], COL.rag1],
  ];
  const cw = 8.6;
  s.addChart(pres.charts.BAR, systems.map(([name, r]) => ({ name, labels: metricsR.map((m) => m[1]), values: metricsR.map((m) => r[m[0]] / 100) })), {
    x: M, y: 1.35, w: cw, h: 5.5, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50,
    chartColors: systems.map((x) => x[2]), ...chartFrame, showTitle: false, legendPos: "b",
    valAxisMinVal: 0, valAxisMaxVal: 0.2, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
    objectName: "rouge-chart", altText: "ROUGE-1, -2, -L and -Lsum for CMVA-GS, CMVA-GS + RAG 2, the base model and the two prompted systems",
  });
  bullets(s, [
    "Same 3,021 MIC test answers for every system",
    "Trained CMVA-GS is best on every metric, as in the paper",
    `RAG 1 beats the paper's fixed examples (${rouge(P["retrieved examples (ours)"], "rougeL")} vs ${rouge(P["fixed examples (paper)"], "rougeL")} ROUGE-L)`,
    `RAG 2 ties CMVA-GS (${rouge(R.rag, "rougeL")} vs ${rouge(R.cmva, "rougeL")})`,
  ], { x: M + cw + 0.4, y: 1.6, w: CW - cw - 0.4, h: 5.0, fontSize: 17 });
  s.addNotes(
    "This is the same kind of chart as Figure 2 in the paper: every system's ROUGE scores against the annotators' answers on MIC. " +
    "Like in the paper, trained CMVA-GS is on top for all four metrics, and the prompted systems and the base model are well below it. " +
    "RAG 1, in orange, is the best prompted system and beats the paper's fixed examples, in light blue. RAG 2, in green, is right next to CMVA-GS. " +
    "One detail: the base model and CMVA-GS rows use sampling, the prompted ones greedy decoding."
  );
}

// ================================================================ 9. summary
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("Summary and next steps", { placeholder: "title" });
  const cw = (CW - 0.6) / 2;
  text(s, "Summary", { x: M, y: 1.45, w: cw, h: 0.45, fontSize: 22, bold: true, color: C.text2 });
  bullets(s, [
    "CMVA-GS reproduces on Qwen2.5-1.5B (aggregator +6.9 ROUGE-L over the base model)",
    "RAG 1, retrieved prompt examples: +0.67 ROUGE-L over the paper's fixed examples, without training",
    "RAG 2, RAG judge: better AUC on all 5 values, but no gain after retraining",
  ], { x: M, y: 2.0, w: cw, h: 3.8 });
  text(s, "Next steps", { x: M + cw + 0.6, y: 1.45, w: cw, h: 0.45, fontSize: 22, bold: true, color: C.text2 });
  bullets(s, [
    "Fix the length drift in PPO (higher limit, more steps)",
    "Evaluate alignment directly, not only with ROUGE",
    "Try retrieved examples in the aggregator",
  ], { x: M + cw + 0.6, y: 2.0, w: cw, h: 3.8 });
  text(s, "Thank you! Questions?", { x: M, y: 6.0, w: CW, h: 0.6, fontSize: 24, bold: true, color: C.text2 });
  s.addNotes(
    "To sum up: the reproduction works at small scale. Retrieval in the prompt improved the answers, especially when there's a close example, " +
    "while retrieval in the judge gave a better judge but not better answers. " +
    "Next I'd fix the length problem in PPO, evaluate alignment more directly, and try retrieval in the aggregator. Thanks."
  );
}

// ---------------------------------------------------------------- write + theme colors
(async () => {
  await pres.writeFile({ fileName: OUT });
  let applyTheme;
  try {
    ({ applyTheme } = require("./apply_theme.js"));
  } catch {
    console.warn("apply_theme.js not found: the deck keeps Office's default theme colors for scheme colors.");
  }
  if (applyTheme) await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
