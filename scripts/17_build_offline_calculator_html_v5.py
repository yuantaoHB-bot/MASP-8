#!/usr/bin/env python3
"""Build the standalone v5 MASP-8 / M2 calculator for file or static HTTP use.

Only coefficients and the two order statistics per model enter the page. Run
with Python 3.10+ from any directory. No templates, web assets or packages
are needed besides the two frozen input tables and the standard library.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
OUTPUT = ROOT / "07_汇报与稿件/MASLD_MASP1_Triage_Calculator_v5_Offline.html"
BASE = {"Intercept", "ln_fib4", "BMI", "t2dm", "log2_MASP1"}
TERMS = {"M2_lite": BASE, "M2": BASE | {"age", "sex", "log2_NCAN"}}


def load_models() -> dict:
    """Match step 09, dual-cutoff triage ledger, before its four-place rounding."""
    coefficients = {name: {} for name in TERMS}
    with (DATA / "act2_dual_locked_equations_v3.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            name, term = row["model"], row["term"]
            if name not in TERMS:
                continue
            coef = float(row["coef_raw"])
            if term in coefficients[name] or term not in TERMS[name] or not math.isfinite(coef):
                raise ValueError(f"Invalid or duplicate coefficient for {name}: {term}")
            coefficients[name][term] = coef

    # This file contains only MH_PRO_OOF. Its header has center, not cohort.
    scores = {name: {0: [], 1: []} for name in TERMS}
    with (DATA / "act2_dual_mh_oof_predictions_v3.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            y = float(row["lsm_ge8"])
            if row["center"] != "MH" or y not in (0, 1):
                raise ValueError("Unexpected center or outcome in MH_PRO_OOF")
            for name in TERMS:
                p = float(row[name])
                if not 0 <= p <= 1:
                    raise ValueError(f"Invalid MH_PRO_OOF probability for {name}")
                scores[name][int(y)].append(p)

    models = {}
    for name, terms in TERMS.items():
        if coefficients[name].keys() != terms:
            raise ValueError(f"Missing coefficients for {name}")
        pos, neg = sorted(scores[name][1]), sorted(scores[name][0])
        if (len(pos), len(neg)) != (166, 407):
            raise ValueError("MH_PRO_OOF outcome counts differ from the frozen cohort")
        low = pos[math.floor(0.05 * len(pos))]
        high = neg[math.ceil(0.90 * len(neg)) - 1]
        if not 0 < low < high < 1:
            raise ValueError(f"Invalid order statistics for {name}")
        models[name] = {"coef": coefficients[name], "cut": {"low": low, "high": high}}
    return models


def csp_hash(block: str) -> str:
    digest = hashlib.sha256(block.encode("utf-8")).digest()
    return "sha256-" + base64.b64encode(digest).decode("ascii")


def render(models: dict) -> str:
    page = TEMPLATE.replace("__MODEL_DATA__", json.dumps(models, indent=2, allow_nan=False))
    for tag in ("style", "script"):
        [block] = re.findall(f"<{tag}>(.*?)</{tag}>", page, re.S)
        page = page.replace(f"__{tag.upper()}_HASH__", csp_hash(block))
    # No resource references, inline event handlers, storage or networking APIs.
    if re.search(r"https?:|\b(?:src|href|on\w+)\s*=|@import|url\s*\(|unsafe-inline|fetch\s*\("
                 r"|XMLHttpRequest|WebSocket|sendBeacon|localStorage|sessionStorage|indexedDB"
                 r"|document\.cookie|study_id|consent_date", page, re.I):
        raise ValueError("Unexpected network, storage or record-level content")
    return page


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="x-dns-prefetch-control" content="off">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src '__SCRIPT_HASH__'; style-src '__STYLE_HASH__'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>MASP-8 Liver Stiffness Triage Calculator</title>
<style>
  :root {
    --ink: #172e43; --muted: #485f73; --blue: #145b80; --line: #cbd9e3;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 16px; color: var(--ink); background: #f3f7fa;
    font: 15px/1.5 "Helvetica Neue", Arial, "Microsoft YaHei", "PingFang SC", sans-serif;
  }
  main { max-width: 760px; margin: 0 auto; }
  .card {
    background: #fff; border: 1px solid #dae4eb; border-radius: 14px;
    padding: 24px 28px; box-shadow: 0 3px 14px #13365308;
  }
  .topbar { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  h1, h2, p { margin: 0; }
  h1, .tab { text-wrap: balance; }
  p, li { text-wrap: pretty; }
  h1 { font-size: 23px; line-height: 1.25; letter-spacing: -.02em; }
  .sub { margin-top: 6px; color: var(--muted); font-size: 14px; }
  button, input, select { font: inherit; border-radius: 7px; }
  button {
    background: #fff; color: var(--blue); border: 1px solid var(--line);
    cursor: pointer; padding: 9px 12px; font-size: 14px; font-weight: 600;
  }
  button:hover { border-color: var(--blue); background: #eff6fa; }
  :focus-visible { outline: 3px solid #438abd; outline-offset: 3px; }
  .lang-btn { flex: none; border-color: var(--blue); padding: 8px 16px; font-size: 15px; }
  .tabs, .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tabs { gap: 8px; margin: 22px 0 18px; }
  .tab.active, .btn-calc { background: var(--blue); color: white; border-color: var(--blue); }
  .btn-calc { margin-top: 20px; width: 100%; padding: 11px; font-size: 16px; }
  .btn-calc:hover { background: #0d4868; }
  .grid { gap: 14px 20px; }
  .grid > div { align-self: end; }
  label { display: block; font-size: 14px; font-weight: 600; margin-bottom: 5px; }
  input, select {
    width: 100%; min-width: 0; border: 1px solid #afc3d2; background: #fff;
    color: var(--ink); font-size: 16px; height: 42px; padding: 7px 10px;
  }
  .result { margin-top: 18px; padding: 16px 20px; border-radius: 10px; border-left: 4px solid; }
  .res-low { background: #eaf6f2; border-color: #16705e; }
  .res-mid { background: #eef4f9; border-color: #487a9b; }
  .res-high { background: #fff0ed; border-color: #af3c2c; }
  #resLabel { font-size: 14px; font-weight: 600; }
  .summary { display: flex; gap: 6px 14px; align-items: center; flex-wrap: wrap; margin: 4px 0; }
  .prob { font-size: 34px; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; }
  .badge { font-size: 14px; font-weight: 600; }
  #resBoundary { margin-bottom: 4px; font-size: 14px; }
  #resAdvice { font-size: 14px; }
  .notice { margin-top: 16px; color: var(--muted); font-size: 14px; padding-block: 18px; }
  h2 { color: var(--ink); font-size: 16px; }
  ol { margin: 8px 0 0; padding-left: 1.4em; }
  li + li { margin-top: 6px; }
  footer { display: flex; justify-content: center; flex-wrap: wrap; gap: 6px 20px; margin-top: 16px; font-size: 13px; color: var(--muted); }
  @media (max-width: 570px) {
    body { padding: 12px 10px 20px; }
    .card, .result { padding: 16px; }
    h1 { font-size: 19px; }
    .lang-btn { padding: 8px 12px; }
    .tab { padding: 8px 5px; font-size: 13px; }
    .grid { grid-template-columns: minmax(0, 1fr); gap: 12px; }
  }
</style>
</head>
<body>
<main>
  <section class="card" aria-labelledby="t_title">
    <div class="topbar">
      <h1 id="t_title" data-zh="MASP-8 肝硬度风险分诊计算器">MASP-8 Liver Stiffness Triage Calculator</h1>
      <button class="lang-btn" id="langBtn" lang="zh-CN">中文</button>
    </div>
    <p class="sub" id="t_sub" data-zh="仅供科研。方程在闵行前瞻性队列开发锁定，并在兴化与昌宁前瞻性队列完成外部验证。">For research use only. Equations were derived and locked in Minhang and externally validated in Xinghua and Changning.</p>
    <div class="tabs">
      <button class="tab active" id="tab_M2_lite" aria-pressed="true" data-zh="MASP-8（4 项指标，推荐）">MASP-8 (4 inputs, recommended)</button>
      <button class="tab" id="tab_M2" aria-pressed="false" data-zh="M2（7 项指标，含 NCAN）">M2 (7 inputs, including NCAN)</button>
    </div>
    <div class="grid">
      <div id="f_age" hidden>
        <label id="l_age" for="age" data-zh="年龄（岁）">Age (years)</label>
        <input autocomplete="off" id="age" type="number" value="52" min="18" max="95">
      </div>
      <div id="f_sex" hidden>
        <label id="l_sex" for="sex" data-zh="性别">Sex</label>
        <select autocomplete="off" id="sex">
          <option value="1" data-zh="男（1）">Male (1)</option>
          <option value="0" data-zh="女（0）">Female (0)</option>
        </select>
      </div>
      <div>
        <label id="l_bmi" for="bmi" data-zh="体质指数 BMI（kg/m²）">Body mass index (BMI, kg/m²)</label>
        <input autocomplete="off" id="bmi" type="number" step="any" value="26.0" min="14" max="60">
      </div>
      <div>
        <label id="l_t2dm" for="t2dm" data-zh="2 型糖尿病">Type 2 diabetes</label>
        <select autocomplete="off" id="t2dm">
          <option value="0" data-zh="无（0）">No (0)</option>
          <option value="1" data-zh="有（1）">Yes (1)</option>
        </select>
      </div>
      <div>
        <label id="l_fib4" for="fib4" data-zh="FIB-4 指数">FIB-4 index</label>
        <input autocomplete="off" id="fib4" type="number" step="any" value="1.70" min="0.05" max="30">
      </div>
      <div>
        <label id="l_masp1" for="masp1" data-zh="EDTA 血浆 MASP1（ng/mL）">EDTA plasma MASP1 (ng/mL)</label>
        <input autocomplete="off" id="masp1" type="number" step="any" value="15.0" min="0.1" max="500">
      </div>
      <div id="f_ncan" hidden>
        <label id="l_ncan" for="ncan" data-zh="EDTA 血浆 NCAN（ng/mL）">EDTA plasma NCAN (ng/mL)</label>
        <input autocomplete="off" id="ncan" type="number" step="any" value="2.5" min="0.05" max="200">
      </div>
    </div>
    <button class="btn-calc" id="btnCalc" data-zh="计算 LSM ≥ 8.0 kPa 的风险">Calculate risk of LSM ≥ 8.0 kPa</button>
    <div id="resBox" class="result res-mid" role="status" aria-atomic="true">
      <p id="resLabel" data-zh="肝硬度测量值（LSM）≥ 8.0 kPa 的预测概率">Predicted probability of liver stiffness measurement (LSM) ≥ 8.0 kPa</p>
      <div class="summary">
        <span class="prob" id="resProb">--</span>
        <span id="resZone" class="badge">--</span>
      </div>
      <p id="resBoundary" hidden></p>
      <p id="resAdvice">--</p>
    </div>
  </section>
  <section class="card notice" id="t_notice" aria-labelledby="noticeTitle">
    <h2 id="noticeTitle" data-zh="重要说明">Notice</h2>
    <ol>
      <li data-zh="隐私保护。页面加载后，计算完全在本地浏览器内完成。计算器不发起网络请求，不上传输入值或结果，也不使用 Cookie 或本地存储。">Privacy. Once the page loads, all calculations run in your browser. The calculator makes no network requests, uploads no inputs or results and uses no cookies or local storage.</li>
      <li data-zh="检测校准。MASP1 和 NCAN 的系数分别基于 SAB ELISA 试剂盒 EK15351 和 EK17490。更换检测平台后须重新校准。">Calibration. The MASP1 and NCAN coefficients are based on SAB ELISA kits EK15351 and EK17490, respectively. A change in assay platform requires recalibration.</li>
      <li data-zh="仅供临床科研与方法学演示。本工具不能替代振动控制瞬时弹性成像（VCTE）或肝穿刺活检，也不能单独作为临床诊疗决策依据。">Research and demonstration only. This calculator cannot replace vibration-controlled transient elastography (VCTE) or liver biopsy. Do not use it alone to make clinical decisions.</li>
    </ol>
  </section>
  <footer>
    <span data-zh="临床试验注册号 ChiCTR2600130457">Trial registration ChiCTR2600130457</span>
    <span>v5</span>
  </footer>
</main>

<script>
const MODEL_DATA = __MODEL_DATA__;
let curModel = "M2_lite";
let lang = "en";
const translations = Array.from(document.querySelectorAll("[data-zh]"), el => ({
  el, en: el.textContent, zh: el.dataset.zh
}));

function toggleLang() {
  lang = (lang === "en") ? "zh" : "en";
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  const button = document.getElementById("langBtn");
  button.textContent = lang === "zh" ? "English" : "中文";
  button.lang = lang === "zh" ? "en" : "zh-CN";
  for (const item of translations) item.el.textContent = item[lang];
  document.title = document.getElementById("t_title").textContent;
  compute();
}

function setModel(m) {
  curModel = m;
  for (const model of Object.keys(MODEL_DATA)) {
    const button = document.getElementById("tab_" + model);
    button.classList.toggle("active", m === model);
    button.setAttribute("aria-pressed", String(m === model));
  }
  for (const id of ["f_age", "f_sex", "f_ncan"]) {
    document.getElementById(id).hidden = m !== "M2";
  }
  compute();
}

function readNumber(id) {
  const input = document.getElementById(id);
  return input.validity.valid ? input.valueAsNumber : NaN;
}

function readBinary(id) {
  const value = document.getElementById(id).value;
  return value === "0" || value === "1" ? Number(value) : NaN;
}

function predict(spec) {
  const bmi = readNumber("bmi");
  const t2dm = readBinary("t2dm");
  const fib4 = readNumber("fib4");
  const masp1 = readNumber("masp1");
  if (![bmi, t2dm, fib4, masp1].every(Number.isFinite) || bmi <= 0 || fib4 <= 0 || masp1 <= 0) {
    return NaN;
  }
  const c = spec.coef;
  let lp = c.Intercept + c.ln_fib4 * Math.log(fib4) + c.BMI * bmi
         + c.t2dm * t2dm + c.log2_MASP1 * Math.log2(masp1);
  if (curModel === "M2") {
    const age = readNumber("age");
    const sex = readBinary("sex");
    const ncan = readNumber("ncan");
    if (![age, sex, ncan].every(Number.isFinite) || age < 18 || ncan <= 0) return NaN;
    lp += c.age * age + c.sex * sex + c.log2_NCAN * Math.log2(ncan);
  }
  return 1 / (1 + Math.exp(-lp));
}

function showResult(p, spec) {
  const box = document.getElementById("resBox");
  const prob = document.getElementById("resProb");
  const zone = document.getElementById("resZone");
  const boundary = document.getElementById("resBoundary");
  const adv = document.getElementById("resAdvice");
  const zh = lang === "zh";
  boundary.hidden = true;
  boundary.textContent = "";
  if (!Number.isFinite(p)) {
    prob.textContent = "--";
    box.className = "result res-mid";
    zone.textContent = zh ? "请输入完整有效数值" : "Enter valid inputs";
    adv.textContent = "--";
    return;
  }

  // Only the presentation is rounded. Equality enters the higher tier.
  const tier = p < spec.cut.low ? "low" : p < spec.cut.high ? "mid" : "high";
  const near = Math.abs(p - spec.cut.low) < 0.005 || Math.abs(p - spec.cut.high) < 0.005;
  const pct = (p * 100).toFixed(near ? 2 : 1);
  const lowPct = (spec.cut.low * 100).toFixed(2);
  const highPct = (spec.cut.high * 100).toFixed(2);
  prob.textContent = pct + "%";
  box.className = "result res-" + tier;

  let label, range;
  if (tier === "low") {
    label = zh ? "低风险" : "Low risk";
    range = `< ${lowPct}%`;
    adv.textContent = zh
      ? "可考虑暂缓转诊 VCTE，常规随访管理代谢危险因素。"
      : "May consider deferring VCTE referral with routine metabolic risk follow-up.";
  } else if (tier === "mid") {
    label = zh ? "中风险" : "Intermediate risk";
    range = `${lowPct}%–<${highPct}%`;
    adv.textContent = zh
      ? "建议安排 VCTE（肝瞬时弹性成像）进一步评估。"
      : "VCTE (transient elastography) is recommended for further evaluation.";
  } else {
    label = zh ? "高风险" : "High risk";
    range = `≥ ${highPct}%`;
    adv.textContent = zh
      ? "建议优先转诊肝病专科并完成 VCTE 评估。"
      : "Priority hepatology referral for VCTE evaluation is recommended.";
  }

  // Two decimal places can still hide a difference. Explain ties without a rounded inequality.
  if (pct === lowPct || pct === highPct) {
    const lower = pct === lowPct;
    const cut = lower ? spec.cut.low : spec.cut.high;
    const relation = zh
      ? (p < cut ? "低于" : p === cut ? "等于" : "高于")
      : (p < cut ? "below" : p === cut ? "equal to" : "above");
    range = zh ? `阈值 ${lowPct}% 和 ${highPct}%` : `cutoffs ${lowPct}% and ${highPct}%`;
    boundary.textContent = zh
      ? `按未舍入的数值，预测概率${relation}${lower ? "下" : "上"}限。两者均显示为 ${pct}%。`
      : `Before rounding, the probability is ${relation} the ${lower ? "lower" : "upper"} cutoff. Both display as ${pct}%.`;
    boundary.hidden = false;
  }
  zone.textContent = `${label} (${range})`;
}

function compute() {
  const spec = MODEL_DATA[curModel];
  showResult(predict(spec), spec);
}

document.getElementById("langBtn").addEventListener("click", toggleLang);
document.getElementById("btnCalc").addEventListener("click", compute);
for (const name of Object.keys(MODEL_DATA)) {
  document.getElementById("tab_" + name).addEventListener("click", () => setModel(name));
}
for (const input of document.querySelectorAll("input, select")) {
  input.addEventListener(input.tagName === "SELECT" ? "change" : "input", compute);
}
compute();
</script>
</body>
</html>
"""


def main() -> None:
    models = load_models()
    page = render(models)
    OUTPUT.write_text(page, encoding="utf-8")
    for name, spec in models.items():
        print(f"{name}: MH_PRO_OOF {spec['cut']}, {len(spec['coef'])} coefficients including intercept")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
