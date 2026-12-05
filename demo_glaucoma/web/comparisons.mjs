export const labels = {
  normal: "Sano",
  glaucoma: "Glaucoma",
  early: "Temprano",
  advanced: "Avanzado",
};

const binaryClasses = ["normal", "glaucoma"];
const ternaryClasses = ["normal", "early", "advanced"];
const groupedLabel = (label) => label === "normal" ? "normal" : "glaucoma";

export function forTask(result, task) {
  if (result?.status !== "ok") return null;
  const ternary = result.scores?.some(({ label }) => label === "early" || label === "advanced");
  if (task === "ternary") return ternary && ternaryClasses.includes(result.prediction) ? result : null;
  if (!ternary) return binaryClasses.includes(result.prediction) ? result : null;
  const projected = result.binary_projection;
  if (task !== "derived" || !binaryClasses.includes(projected?.label)) return null;
  return {
    ...result,
    prediction: projected.label,
    scores: [
      { label: "normal", score: 1 - projected.score },
      { label: "glaucoma", score: projected.score },
    ],
    decision_summary: { positive_score: projected.score, threshold: projected.threshold },
  };
}

export function compare(result, reference, task) {
  const prediction = forTask(result, task);
  if (!prediction || !reference) return null;
  const ternary = task === "ternary";
  const referenceClasses = reference.level === "ternary" ? ternaryClasses : binaryClasses;
  if (!referenceClasses.includes(reference.label) || (ternary && reference.level !== "ternary")) return null;
  const expected = ternary ? reference.label : groupedLabel(reference.label);
  const projected = task === "derived" ? result.binary_projection : null;
  return {
    level: projected ? "derived" : !ternary && reference.level === "ternary" ? "grouped" : "direct",
    match: prediction.prediction === expected,
    expected,
    predicted: prediction.prediction,
    score: prediction.decision_summary?.positive_score,
    projected,
  };
}

export function confusionMatrix(cases, task) {
  const classes = task === "ternary" ? ternaryClasses : binaryClasses;
  const counts = classes.map(() => classes.map(() => 0));
  let total = 0;
  for (const { result, reference } of cases) {
    const compared = compare(result, reference, task);
    if (!compared) continue;
    counts[classes.indexOf(compared.expected)][classes.indexOf(compared.predicted)]++;
    total++;
  }
  return { classes, counts, total };
}

function computeAuroc(pairs) {
  const ranked = pairs.filter(({ score }) => Number.isFinite(score)).sort((a, b) => a.score - b.score);
  let positives = 0;
  let negatives = 0;
  let wins = 0;
  for (let i = 0; i < ranked.length;) {
    const score = ranked[i].score;
    let tiedPositives = 0;
    let tiedNegatives = 0;
    while (i < ranked.length && ranked[i].score === score) {
      if (ranked[i].y === 1) tiedPositives++;
      else tiedNegatives++;
      i++;
    }
    wins += tiedPositives * (negatives + tiedNegatives / 2);
    positives += tiedPositives;
    negatives += tiedNegatives;
  }
  return positives && negatives ? wins / (positives * negatives) : null;
}

export function binaryMetrics(cases, task) {
  const { counts: [[tn, fp], [fn, tp]], total: n } = confusionMatrix(cases, task);
  const rocPairs = [];

  for (const { result, reference } of cases) {
    const compared = compare(result, reference, task);
    if (compared) rocPairs.push({ y: compared.expected === "glaucoma" ? 1 : 0, score: compared.score });
  }

  const pos = tp + fn;
  const neg = tn + fp;
  return {
    n, pos, neg,
    accuracy: n ? (tp + tn) / n : null,
    precision: (tp + fp) ? tp / (tp + fp) : null,
    sensitivity: pos ? tp / pos : null,
    specificity: neg ? tn / neg : null,
    fpr: neg ? fp / neg : null,
    fnr: pos ? fn / pos : null,
    f1Macro: pos && neg ? (tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)) : null,
    auroc: computeAuroc(rocPairs),
  };
}

export function ternaryMetrics(cases) {
  const { counts, total: n } = confusionMatrix(cases, "ternary");
  const support = counts.map((row) => row.reduce((sum, value) => sum + value, 0));
  const hits = counts.map((row, index) => row[index]);
  const f1 = support.every(Boolean)
    ? hits.map((tp, index) => {
      const predicted = counts.reduce((sum, row) => sum + row[index], 0);
      return (2 * tp) / (support[index] + predicted);
    })
    : null;
  return {
    n,
    support,
    accuracy: n ? hits.reduce((sum, value) => sum + value, 0) / n : null,
    f1Macro: f1 ? f1.reduce((sum, value) => sum + value, 0) / f1.length : null,
  };
}

export function withThresholdRule(result, modelSpec, rule = "cons") {
  if (!result || result.status !== "ok" || rule === "cons") return result;
  const tau = rule === "half"
    ? 0.5
    : (modelSpec?.youden_threshold ?? result.decision_summary?.threshold);
  if (tau == null) return result;
  const pos = result.decision_summary?.positive_score;
  if (!Number.isFinite(pos)) return result;
  const isTernary = result.scores?.some(({ label }) => label === "early" || label === "advanced");
  if (!isTernary) {
    const pred = pos >= tau ? "glaucoma" : "normal";
    return {
      ...result,
      prediction: pred,
      decision_summary: { ...result.decision_summary, threshold: tau, margin: pos - tau },
    };
  }
  const earlyScore = result.scores.find((s) => s.label === "early")?.score ?? 0;
  const advScore = result.scores.find((s) => s.label === "advanced")?.score ?? 0;
  const projLabel = pos >= tau ? "glaucoma" : "normal";
  const pred3 = pos >= tau ? (earlyScore >= advScore ? "early" : "advanced") : "normal";
  return {
    ...result,
    prediction: pred3,
    binary_projection: { label: projLabel, score: pos, threshold: tau },
    decision_summary: { ...result.decision_summary, threshold: tau, margin: pos - tau },
  };
}
