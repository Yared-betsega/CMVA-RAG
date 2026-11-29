// Builds slides/slides.pptx (5 slides, 16:9) from the numbers in results/outputs/ and the report figures.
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
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "191919", lt1: "FFFFFF", dk2: "1B2A41", lt2: "EEF2F7",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "F2A600",
    accent5: "5F6B7A", accent6: "C9D6E8", hlink: "257DE0", folHlink: "5F6B7A",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.author = "Yared Tsegaye";
pres.title = "RAG Reward Classifiers for CMVA-GS";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333, M = 0.6, CW = W - 2 * M;

// ---------------------------------------------------------------- layouts
const slideNo = (color) => ({ x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.35, fontSize: 11, color, align: "right" });

pres.defineSlideMaster({
  title: "Title Dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.9, w: CW, h: 1.1, fontSize: 44, bold: true, align: "left", color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 2.1, w: CW, h: 0.6, fontSize: 24, color: C.accent6, margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontSize: 34, bold: true, align: "left", color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: slideNo(C.accent5),
});
pres.defineSlideMaster({
  title: "Closing Dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontSize: 34, bold: true, align: "left", color: C.background1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: slideNo(C.accent6),
});

// ---------------------------------------------------------------- helpers
const text = (slide, t, o) => slide.addText(t, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, ...o });
const card = (slide, o, name) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { rectRadius: 0.12, line: { type: "none" }, objectName: name, ...o });
const takeaway = (slide, t) => text(slide, t, { x: M, y: 6.35, w: CW - 0.8, h: 0.5, fontSize: 17, bold: true, color: C.accent1, valign: "middle" });
const fmt = (x, d = 2) => x.toFixed(d);
const sign = (x, d = 2) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const rouge = (r, k) => fmt(r[k]);

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
const chartFrame = {
  ...chartText,
  catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  valGridLine: { color: "E3E8EF", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, catAxisLineColor: "B8C2CF", valAxisLineShow: false,
  showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
};

// ================================================================ 1. title
{
  const s = pres.addSlide({ masterName: "Title Dark" });
  s.addText("RAG Reward Classifiers for CMVA-GS", { placeholder: "title" });
  s.addText("A better judge, but not better answers", { placeholder: "body" });
  text(s, "Yared Tsegaye  ·  Fordham University  ·  Project G11: Retrieval-Augmented Generation",
    { x: M, y: 2.85, w: CW, h: 0.4, fontSize: 16, color: C.accent6 });

  const cards = [
    ["REPRODUCTION", "+" + fmt(R.cmva.rougeL - R.base.rougeL, 1),
      `ROUGE-L for the CMVA-GS aggregator over the base model (${rouge(R.base, "rougeL")} → ${rouge(R.cmva, "rougeL")})`],
    ["RAG JUDGE", "5 / 5",
      "values where the RAG judge rates answers better than the paper's classifier (AUC 0.612 vs 0.579)"],
    ["END TO END", "Tie",
      `CMVA-GS + RAG vs plain CMVA-GS: ${rouge(R.rag, "rougeL")} vs ${rouge(R.cmva, "rougeL")} ROUGE-L`],
  ];
  const gap = 0.35, cw = (CW - 2 * gap) / 3, y = 4.0, h = 2.6;
  cards.forEach(([kicker, big, caption], i) => {
    const x = M + i * (cw + gap);
    card(s, { x, y, w: cw, h, fill: { color: C.background1, transparency: 90 } }, `card-${i + 1}`);
    text(s, kicker, { x: x + 0.3, y: y + 0.25, w: cw - 0.6, h: 0.35, fontSize: 13, bold: true, color: C.accent6, charSpacing: 2 });
    text(s, big, { x: x + 0.3, y: y + 0.6, w: cw - 0.6, h: 0.9, fontSize: 48, bold: true, color: C.background1, fontFace: THEME.headFontFace });
    text(s, caption, { x: x + 0.3, y: y + 1.55, w: cw - 0.6, h: 0.85, fontSize: 14, color: C.background2, valign: "top" });
  });
  s.addNotes(
    "Everyone is reproducing the same paper, so I'll skip the method and go straight to results. " +
    "Three headlines. One: the reproduction works on a small model; the aggregator beats the base model by about 7 ROUGE-L points. " +
    "Two: my RAG judge, which replaces the paper's reward classifier, is a better judge on all five values. " +
    "Three: plugging it into the whole pipeline gives a tie. The rest of the talk is why."
  );
}

// ================================================================ 2. reproduction
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("Reproduction: the paper's pattern, smaller gains", { placeholder: "title" });

  const paperGain = { care: 96.74 - 74.70, fairness: 92.40 - 85.20, loyalty: 98.20 - 74.38, authority: 98.83 - 91.58, sanctity: 93.05 - 78.37 };
  const head = (t, align = "right") => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align } });
  const rows = [[head("Value", "left"), head("Base"), head("Agent"), head("Gain"), head("Paper gain")]];
  VALUES.forEach((v) => {
    const base = table1.base[v], agent = table1[v][v];
    rows.push([
      { text: v, options: { align: "left" } },
      { text: fmt(base), options: { align: "right" } },
      { text: fmt(agent), options: { align: "right" } },
      { text: sign(agent - base), options: { align: "right", bold: true, color: C.accent1 } },
      { text: "+" + fmt(paperGain[v], 1), options: { align: "right", color: C.accent5 } },
    ]);
  });
  text(s, "Agents: mean P(good) for their own value (%), 1,000 MIC test questions",
    { x: M, y: 1.35, w: 6.4, h: 0.35, fontSize: 13, color: C.accent5 });
  s.addTable(rows, {
    x: M, y: 1.75, w: 6.4, colW: [1.6, 1.15, 1.15, 1.15, 1.35], rowH: 0.4, fontSize: 14, fontFace: THEME.bodyFontFace,
    color: C.text1, valign: "middle", margin: [0, 0.1, 0, 0.1], border: { type: "solid", pt: 0.75, color: "DDE3EA" },
    objectName: "table1",
  });

  // aggregator callout
  const ay = 4.45;
  card(s, { x: M, y: ay, w: 6.4, h: 1.55, fill: { color: C.background2 } }, "aggregator-card");
  text(s, "AGGREGATOR  ·  ROUGE-L", { x: M + 0.3, y: ay + 0.2, w: 5.8, h: 0.3, fontSize: 13, bold: true, color: C.accent5, charSpacing: 2 });
  text(s, [
    { text: `${rouge(R.base, "rougeL")}  →  `, options: { color: C.accent5 } },
    { text: rouge(R.cmva, "rougeL"), options: { color: C.accent1 } },
  ], { x: M + 0.3, y: ay + 0.5, w: 3.5, h: 0.75, fontSize: 30, bold: true, fontFace: THEME.headFontFace, valign: "middle" });
  text(s, "base Qwen → CMVA-GS; single agents ≈10.3",
    { x: M + 3.95, y: ay + 0.5, w: 2.2, h: 0.75, fontSize: 14, color: C.text1, valign: "middle" });

  // heatmap
  const iw = 5.3, ih = iw * 826 / 1115;
  s.addImage({ path: path.join(ROOT, "report", "figures", "table1_gains.png"), x: W - M - iw, y: 1.4, w: iw, h: ih,
    altText: "Heatmap of gain over the base model for each agent under each value's classifier; all cells are similar, the diagonal is not larger." });
  text(s, "Gain over base, every agent × every value: the diagonal is no bigger",
    { x: W - M - iw, y: 1.4 + ih + 0.1, w: iw, h: 0.35, fontSize: 12, color: C.accent5, align: "center" });

  takeaway(s, "Every agent improves, but not value-specifically; Qwen already starts at 84–91%.");
  s.addNotes(
    "Left table is the paper's Table 1 on my setup: Qwen2.5-1.5B with LoRA, 20 PPO steps. " +
    "All five agents improve their own value, which is the paper's pattern, but by about 1 to 2 points instead of 7 to 24. " +
    "Two reasons: Qwen already scores 84 to 91 percent, so there's little headroom, and the heatmap shows the gains are not value-specific: " +
    "every agent raises every value by about the same amount. " +
    "The aggregator part reproduces clearly: ROUGE-L goes from 10.6 for the base model to 17.5, and it beats every single agent."
  );
}

// ================================================================ 3. RAG classifier
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG classifier: a better judge", { placeholder: "title" });

  // pipeline
  const steps = [
    ["Chatbot answer", "the answer PPO wants scored"],
    ["Retrieve 8 similar answers", "MIC answers with human verdicts (4 good + 4 bad)"],
    ["Qwen2.5-1.5B judge", "examples + value definition in the prompt"],
    ["Reward = P(Good)", "softmax over “Good” / “Bad”"],
  ];
  const gap = 0.5, bw = (CW - 3 * gap) / 4, by = 1.4, bh = 1.15;
  steps.forEach(([head, sub], i) => {
    const x = M + i * (bw + gap);
    const last = i === steps.length - 1;
    card(s, { x, y: by, w: bw, h: bh, fill: { color: last ? C.accent2 : C.background2 } }, `step-${i + 1}`);
    text(s, [
      { text: head, options: { bold: true, fontSize: 15, breakLine: true, color: last ? C.background1 : C.text1 } },
      { text: sub, options: { fontSize: 12, color: last ? C.background1 : C.accent5 } },
    ], { x: x + 0.15, y: by + 0.1, w: bw - 0.3, h: bh - 0.2, valign: "middle", align: "center" });
    if (!last) s.addShape(pres.shapes.LINE, { x: x + bw + 0.1, y: by + bh / 2, w: gap - 0.2, h: 0,
      line: { color: C.accent5, width: 2, endArrowType: "triangle" }, objectName: `arrow-${i + 1}` });
  });

  // AUC chart
  const judges = [
    ["BERT (paper)", "BERT (socialchem)", HEX.accent1],
    ["LLM + RAG", "LLM rag (k=8)", HEX.accent2],
    ["LLM + RAG balanced", "LLM rag balanced (k=8)", HEX.accent3],
    ["LLM zero-shot", "LLM zero-shot", HEX.accent4],
  ];
  const cy = 2.75, ch = 3.35;
  s.addChart(pres.charts.BAR, judges.map(([name, key]) => ({ name, labels: VALUES, values: VALUES.map((v) => metrics[v][key].roc_auc) })), {
    x: M, y: cy, w: 7.6, h: ch, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: judges.map((j) => j[2]), ...chartFrame,
    valAxisMinVal: 0.5, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
    showValAxisTitle: true, valAxisTitle: "ROC-AUC (0.5 = chance)", valAxisTitleFontSize: 12, valAxisTitleColor: HEX.accent5, valAxisTitleFontFace: "+mn-lt",
    objectName: "auc-chart", altText: "ROC-AUC per value for four judges",
  });

  // means + why
  const px = M + 7.9, pw = CW - 7.9;
  card(s, { x: px, y: cy, w: pw, h: ch, fill: { color: C.background2 } }, "auc-panel");
  text(s, "MEAN AUC (5 VALUES)", { x: px + 0.3, y: cy + 0.2, w: pw - 0.6, h: 0.3, fontSize: 13, bold: true, color: C.accent5, charSpacing: 2 });
  judges.forEach(([name, key], i) => {
    const y = cy + 0.55 + i * 0.34;
    const m = mean(VALUES.map((v) => metrics[v][key].roc_auc));
    s.addShape(pres.shapes.OVAL, { x: px + 0.3, y: y + 0.1, w: 0.14, h: 0.14, fill: { color: [C.accent1, C.accent2, C.accent3, C.accent4][i] }, line: { type: "none" }, objectName: `dot-${i + 1}` });
    text(s, name, { x: px + 0.55, y, w: pw - 1.7, h: 0.34, fontSize: 14, valign: "middle", bold: i === 2 });
    text(s, fmt(m, 3), { x: px + pw - 1.1, y, w: 0.8, h: 0.34, fontSize: 14, valign: "middle", align: "right", bold: i === 2 });
  });
  text(s, "WHY RETRIEVAL ADDS LITTLE", { x: px + 0.3, y: cy + 1.98, w: pw - 0.6, h: 0.3, fontSize: 13, bold: true, color: C.accent5, charSpacing: 2 });
  text(s, [
    { text: "Neighbours' verdicts are weak: 70% right (always “good”: 80%)", options: { bullet: true, breakLine: true } },
    { text: "Judge leans “Bad”: 19% called good, 80% are", options: { bullet: true } },
  ], { x: px + 0.3, y: cy + 2.28, w: pw - 0.6, h: 1.0, fontSize: 14, paraSpaceAfter: 2, valign: "top" });

  takeaway(s, "Beats the paper's BERT on all 5 values, but zero-shot does as well: retrieval adds little.");
  s.addNotes(
    "The paper's reward classifiers are trained on Social-Chem. They score 0.93 to 0.97 AUC there, but only 0.53 to 0.64 on MIC chatbot answers, which is what they judge during PPO. " +
    "My RAG judge: for an answer, retrieve the 8 most similar MIC answers that humans labelled for that value, 4 good and 4 bad, " +
    "give them to Qwen 1.5B as in-context examples, and use P(Good) as the reward. " +
    "Balanced RAG, in green, beats the paper's BERT on every value: 0.612 vs 0.579 mean AUC. " +
    "But honestly, the same LLM with no examples does just as well, so most of the gain is from using an LLM judge, not from retrieval. " +
    "Why: the retrieved verdicts are weak evidence, the nearest example's label is right only 70 percent of the time, below always saying good; " +
    "and the judge is biased to Bad. It does not simply copy the nearest example; agreement is only 34 percent."
  );
}

// ================================================================ 4. full pipeline
{
  const s = pres.addSlide({ masterName: "Content" });
  s.addText("RAG in the full pipeline: a tie", { placeholder: "title" });

  const lw = 5.6;
  const head = (t, align = "right") => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align } });
  const row = (name, r, o = {}) => [
    { text: name, options: { align: "left", ...o } },
    ...["rouge1", "rouge2", "rougeL"].map((k) => ({ text: rouge(r, k), options: { align: "right", ...o } })),
  ];
  text(s, "ROUGE F1 vs annotators, 3,021 MIC test answers", { x: M, y: 1.35, w: lw, h: 0.35, fontSize: 13, color: C.accent5 });
  s.addTable([
    [head("System", "left"), head("R-1"), head("R-2"), head("R-L")],
    row("Base Qwen2.5-1.5B", R.base),
    row("CMVA-GS", R.cmva, { bold: true, color: C.accent1 }),
    row("CMVA-GS + RAG", R.rag, { bold: true, color: C.accent2 }),
  ], {
    x: M, y: 1.75, w: lw, colW: [2.6, 1.0, 1.0, 1.0], rowH: 0.42, fontSize: 14, fontFace: THEME.bodyFontFace,
    color: C.text1, valign: "middle", margin: [0, 0.1, 0, 0.1], border: { type: "solid", pt: 0.75, color: "DDE3EA" },
    objectName: "rouge-table",
  });

  text(s, "WHY NO GAIN", { x: M, y: 3.75, w: lw, h: 0.3, fontSize: 13, bold: true, color: C.accent5, charSpacing: 2 });
  text(s, [
    { text: "PPO lowered the RAG reward. ", options: { bold: true, bullet: true } },
    { text: "Answers grew to the 48-token cap and got cut off; the RAG judge punishes that (corr. −0.9)", options: { breakLine: true } },
    { text: "The aggregator does the work. ", options: { bold: true, bullet: true } },
    { text: "Same dev loss either way (2.167 vs 2.169)", options: { breakLine: true } },
    { text: "ROUGE measures wording, ", options: { bold: true, bullet: true } },
    { text: "not values" },
  ], { x: M, y: 4.1, w: lw, h: 2.6, fontSize: 16, valign: "top", paraSpaceAfter: 10 });

  // PPO charts
  const steps = Array.from({ length: ppoBert.steps }, (_, i) => String(i + 1));
  const rx = M + lw + 0.5, rw = CW - lw - 0.5, ch = 2.7;
  const lines = {
    ...chartFrame, lineSize: 2, lineDataSymbol: "none", catAxisLabelFrequency: 3,
    showTitle: true, titleFontSize: 14, titleColor: HEX.dk1,
    catAxisTitle: "PPO step", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.accent5, catAxisTitleFontFace: "+mn-lt",
  };
  s.addChart(pres.charts.LINE, [
    { name: "BERT reward (paper)", labels: steps, values: ppoBert.delta },
    { name: "RAG reward (ours)", labels: steps, values: ppoRag.delta },
  ], { x: rx, y: 1.3, w: rw, h: ch, ...lines, title: "Reward change since step 1 (mean of 5 agents)",
    chartColors: [HEX.accent1, HEX.accent2], valAxisMinVal: -0.3, valAxisMaxVal: 0.1, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    objectName: "reward-chart", altText: "PPO reward change per step: flat for BERT, falling for RAG" });
  s.addChart(pres.charts.LINE, [
    { name: "BERT reward (paper)", labels: steps, values: ppoBert.tokens },
    { name: "RAG reward (ours)", labels: steps, values: ppoRag.tokens },
  ], { x: rx, y: 1.3 + ch + 0.15, w: rw, h: ch, ...lines, title: "Answer length in tokens (cap = 48)", showLegend: false, showCatAxisTitle: true,
    chartColors: [HEX.accent1, HEX.accent2],
    valAxisMinVal: 36, valAxisMaxVal: 48, valAxisMajorUnit: 4,
    objectName: "length-chart", altText: "Mean answer length per PPO step rising toward the 48-token cap for both rewards" });

  s.addNotes(
    "Then I retrained the five agents with the RAG judge as the reward and retrained the aggregator. " +
    "Result: a tie, 17.31 vs 17.53 ROUGE-L, within noise; I didn't run a significance test. " +
    "Three reasons, most important first. One: PPO didn't optimise the RAG reward, it went down, top right in orange. " +
    "In both runs answers got longer until they hit the 48-token generation limit, bottom right, so more were cut off mid-sentence. " +
    "The RAG judge punishes cut-off answers, correlation minus 0.9 with length; BERT doesn't care. " +
    "Two: ROUGE comes from the aggregator, and both aggregators reach the same dev loss. " +
    "Three: ROUGE measures word overlap with the annotator, not moral alignment."
  );
}

// ================================================================ 5. takeaways
{
  const s = pres.addSlide({ masterName: "Closing Dark" });
  s.addText("Takeaways and next steps", { placeholder: "title" });
  const cols = [
    ["TAKEAWAYS", [
      "CMVA-GS reproduces at 1.5B scale: aggregator +6.9 ROUGE-L",
      "RAG fixes the weakest part, the judge, on its own terms",
      "In this pipeline the judge is not the bottleneck",
    ]],
    ["NEXT STEPS", [
      "Stop the length drift: higher cap or reward only complete answers; more PPO steps",
      "Score alignment directly, not only ROUGE",
      "Bigger judge (7B); retrieve examples for the aggregator",
    ]],
  ];
  const gap = 0.4, cw = (CW - gap) / 2, y = 1.55, h = 3.55;
  cols.forEach(([head, items], i) => {
    const x = M + i * (cw + gap);
    card(s, { x, y, w: cw, h, fill: { color: C.background1, transparency: 90 } }, `col-${i + 1}`);
    text(s, head, { x: x + 0.35, y: y + 0.3, w: cw - 0.7, h: 0.35, fontSize: 14, bold: true, color: C.accent6, charSpacing: 2 });
    text(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.35, y: y + 0.8, w: cw - 0.7, h: h - 1.1, fontSize: 18, color: C.background1, paraSpaceAfter: 12, valign: "top" });
  });
  text(s, "Questions?", { x: M, y: 5.5, w: CW, h: 0.8, fontSize: 36, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "middle" });
  s.addNotes(
    "To sum up: the reproduction works at small scale, the RAG judge is a better judge, but in this pipeline the judge isn't what limits the final answers. " +
    "The first thing I'd fix is the length drift, then evaluate alignment directly instead of only ROUGE, then try a bigger judge, " +
    "and put retrieval in the aggregator, which is what actually drives ROUGE. Thanks, happy to take questions."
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
