import React, { useMemo, useRef, useState } from "react";
import { Play, Square, Download, Settings, Link as LinkIcon, Activity, DollarSign, ShieldCheck } from "lucide-react";

// If shadcn/ui exists in this Canvas, these style imports will render nicely.
// If not, basic Tailwind classes below still provide a clean UI.
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Progress } from "@/components/ui/progress";

/*
  Research Orchestrator — Canvas UI (React)
  ----------------------------------------
  Multi‑agent style research pipeline entirely in the browser using the
  OpenAI Responses API + hosted tools.

  Pipeline
   1) Planner (gpt-5-mini) → objective, scope, 3–6 subquestions (JSON)
   2) For each subquestion:
      a) web_search tool → 5–8 sources
      b) summarize → findings
   3) FactChecker (web_search) on riskiest claims
   4) Synthesizer → final JSON report

  Notes
  - Uses POST /v1/responses with input_text blocks.
  - Live token + spend guardrails.
  - Retries + required beta header for tools.
*/

type Source = { title: string; url: string; publisher?: string; published?: string; quote?: string };
type Finding = { claim: string; rationale: string; confidence: number; sources: Source[] };
type ResearchPacket = { subquestion: string; findings: Finding[]; brief_reason?: string };

type PlanOut = { objective: string; scope: string[]; subquestions: string[]; brief_reason?: string };

type FinalReport = {
  topic: string;
  objective: string;
  scope: string[];
  key_takeaways: string[];
  sections: { heading: string; summary: string; insights: Finding[] }[];
  gaps_and_limitations: string[];
  overall_confidence: number;
  bibliography: Source[];
};

const DEFAULT_BASE_URL = "https://api.openai.com";
const RESPONSES_PATH = "/v1/responses";
const MODEL_OPTIONS = ["gpt-5-mini", "gpt-5", "gpt-5-chat-latest", "gpt-5-nano"];

// ---- Pricing (OpenAI pricing as of Aug 2025) ----
// GPT-5: $1.25 / 1M input, $10 / 1M output, cached input $0.125 / 1M
// GPT-5 mini: $0.25 / 1M input, $2 / 1M output, cached input $0.025 / 1M
// GPT-5 nano: $0.05 / 1M input, $0.4 / 1M output, cached input $0.005 / 1M
// Web Search tool calls for GPT‑5 family: $10 / 1K calls (plus tokens at model rate)

type ModelPricing = { inputPerMTok: number; outputPerMTok: number; cachedInputPerMTok: number; webSearchPerKCalls: number };
const PRICING_TABLE: Record<string, ModelPricing> = {
  "gpt-5": { inputPerMTok: 1.25, outputPerMTok: 10.0, cachedInputPerMTok: 0.125, webSearchPerKCalls: 10.0 },
  "gpt-5-chat-latest": { inputPerMTok: 1.25, outputPerMTok: 10.0, cachedInputPerMTok: 0.125, webSearchPerKCalls: 10.0 },
  "gpt-5-mini": { inputPerMTok: 0.25, outputPerMTok: 2.0, cachedInputPerMTok: 0.025, webSearchPerKCalls: 10.0 },
  "gpt-5-nano": { inputPerMTok: 0.05, outputPerMTok: 0.4, cachedInputPerMTok: 0.005, webSearchPerKCalls: 10.0 },
};
function resolvePricing(model: string): ModelPricing {
  if (PRICING_TABLE[model]) return PRICING_TABLE[model];
  if (model.includes("mini")) return PRICING_TABLE["gpt-5-mini"];
  if (model.includes("nano")) return PRICING_TABLE["gpt-5-nano"];
  return PRICING_TABLE["gpt-5"]; // default
}

function getLS<T>(key: string, fallback: T): T {
  try { const raw = localStorage.getItem(key); return raw ? (JSON.parse(raw) as T) : fallback; } catch { return fallback; }
}
function setLS<T>(key: string, value: T) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} }

function downloadBlob(filename: string, data: Blob | string, mime = "application/json") {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

function parseJSONSafe<T = any>(text: string): T | null {
  try { return JSON.parse(text) as T; } catch { return null; }
}

function extractOutputText(json: any): string {
  if (typeof json?.output_text === "string") return json.output_text;
  try {
    const blocks = json?.output ?? [];
    for (const b of blocks) {
      for (const c of b?.content ?? []) {
        if ((c?.type === "output_text" || c?.type === "summary_text") && typeof c?.text === "string") return c.text;
      }
    }
  } catch {}
  return "";
}

// Usage + cost accounting
type Usage = { input: number; output: number; webSearchCalls: number; costUSD: number };
function newUsage(): Usage { return { input: 0, output: 0, webSearchCalls: 0, costUSD: 0 }; }
function addUsage(u: Usage, add: Partial<Usage>) { u.input += add.input ?? 0; u.output += add.output ?? 0; u.webSearchCalls += add.webSearchCalls ?? 0; }
function estimateCostUSD(u: Usage, pricing: ModelPricing): number {
  const inputCost = (u.input / 1_000_000) * pricing.inputPerMTok;
  const outputCost = (u.output / 1_000_000) * pricing.outputPerMTok;
  const webCost = (u.webSearchCalls / 1000) * pricing.webSearchPerKCalls;
  return +(inputCost + outputCost + webCost).toFixed(6);
}

// --- Helpers to inspect Responses tool output ---
function countWebSearchCalls(raw: any): number {
  try { return (raw?.output || []).filter((o: any) => o?.type === "web_search_call").length; } catch { return 0; }
}
function extractUrlCitations(raw: any): Source[] {
  const out: Source[] = [];
  try {
    const items = raw?.output || [];
    for (const it of items) {
      if (it?.type !== "message") continue;
      for (const c of it?.content || []) {
        const anns = c?.annotations || [];
        for (const a of anns) {
          if (a?.type === "url_citation" && a?.url) {
            out.push({ title: a?.title || a.url, url: a.url });
          }
        }
      }
    }
  } catch {}
  return out;
}

async function sleep(ms: number) { return new Promise((r) => setTimeout(r, ms)); }

// --- NEW: normalize Structured Outputs format (Responses API now expects text.format with name/schema at top level) ---
function normalizeFormat(format: any): any | undefined {
  if (!format) return undefined;
  // If already in the new shape, return as-is
  if (format?.type === "json_schema" && (format?.name || format?.schema)) return format;
  // Older shape used { type:"json_schema", json_schema:{ name, schema, strict } }
  if (format?.type === "json_schema" && format?.json_schema) {
    const { name, schema, strict } = format.json_schema;
    if (!name) throw new Error('Structured output format requires a unique "name".');
    return { type: "json_schema", name, schema, strict: strict ?? true };
  }
  return format;
}

async function callResponses({
  apiKey,
  baseUrl,
  model,
  system,
  user,
  tools,
  toolChoice,
  responseFormat,
  maxOutputTokens,
  reasoningEffort = "medium",
  abortSignal,
  retries = 2,
  retryBackoffMs = 600,
}: {
  apiKey: string;
  baseUrl: string;
  model: string;
  system: string;
  user: string;
  tools?: any[];
  toolChoice?: "auto" | "required" | { type: string };
  responseFormat?: any; // Accept both legacy and new shapes; we normalize
  maxOutputTokens?: number;
  reasoningEffort?: "none" | "low" | "medium" | "high";
  abortSignal?: AbortSignal;
  retries?: number;
  retryBackoffMs?: number;
}): Promise<{ raw: any; text: string; usage?: { input_tokens: number; output_tokens: number } }> {
  const body: any = {
    model,
    reasoning: { effort: reasoningEffort },
    input: [
      { role: "system", content: [{ type: "input_text", text: system }] },
      { role: "user", content: [{ type: "input_text", text: user }] },
    ],
  };
  if (tools && tools.length) body.tools = tools;
  if (toolChoice) (body as any).tool_choice = toolChoice;
  if (responseFormat) {
    const fmt = normalizeFormat(responseFormat);
    (body as any).text = { ...((body as any).text || {}), format: fmt };
  }
  if (typeof maxOutputTokens === "number") body.max_output_tokens = maxOutputTokens;

  const endpoint = `${baseUrl.replace(/\/+$/, "")}${RESPONSES_PATH}`;

  for (let attempt = 0; attempt <= (retries ?? 0); attempt++) {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
        // Required beta header for built‑in tools like web_search
        "OpenAI-Beta": "tools=v1",
      },
      body: JSON.stringify(body),
      signal: abortSignal,
    });

    if (res.ok) {
      const json = await res.json();
      const outputText = extractOutputText(json);
      const usage = json?.usage ? { input_tokens: json.usage.input_tokens ?? 0, output_tokens: json.usage.output_tokens ?? 0 } : undefined;
      return { raw: json, text: outputText, usage };
    }

    const status = res.status;
    const text = await res.text();
    if ((status === 429 || status >= 500) && attempt < (retries ?? 0)) {
      await sleep(retryBackoffMs * Math.pow(2, attempt));
      continue;
    }
    throw new Error(`Responses API error ${status}: ${text}`);
  }
  throw new Error("Unexpected: retries exhausted without response.");
}

function ModelSelector({ label, value, onChange }: { label: string; value: string; onChange: (v: string)=>void }) {
  return (
    <div>
      <Label className="text-slate-200">{label}</Label>
      <div className="flex gap-2">
        <select
          className="bg-slate-800 border border-slate-600 rounded-md px-2 py-2 w-full text-slate-100"
          value={MODEL_OPTIONS.includes(value) ? value : "custom"}
          onChange={(e)=> {
            const v = e.target.value;
            if (v === "custom") return onChange(value);
            onChange(v);
          }}
        >
          {MODEL_OPTIONS.map(m => <option key={m} value={m}>{m}</option>)}
          <option value="custom">Custom…</option>
        </select>
      </div>
      {(!MODEL_OPTIONS.includes(value)) && (
        <Input
          value={value}
          onChange={(e)=>onChange(e.target.value)}
          placeholder="Enter custom model ID"
          className="mt-2 bg-slate-800 border border-slate-600 text-slate-100 placeholder:text-slate-400"
        />
      )}
    </div>
  );
}

// Activity timeline
type ActivityItem = { ts: string; stage: string; subq?: string; action: string; detail?: string; model?: string; tokensIn?: number; tokensOut?: number };

export default function ResearchOrchestratorApp() {
  // Config state
  const [apiKey, setApiKey] = useState<string>(getLS("ro.apiKey", ""));
  const [rememberKey, setRememberKey] = useState<boolean>(getLS("ro.rememberKey", true));
  const [baseUrl, setBaseUrl] = useState<string>(getLS("ro.baseUrl", DEFAULT_BASE_URL));

  const [plannerModel, setPlannerModel] = useState<string>(getLS("ro.plannerModel", "gpt-5-mini"));
  const [researchModel, setResearchModel] = useState<string>(getLS("ro.researchModel", "gpt-5"));
  const [factsModel, setFactsModel] = useState<string>(getLS("ro.factsModel", "gpt-5"));
  const [synthModel, setSynthModel] = useState<string>(getLS("ro.synthModel", "gpt-5"));

  // Guardrails
  const [tokenCap, setTokenCap] = useState<number>(getLS("ro.tokenCap", 300_000));
  const [budgetCapUSD, setBudgetCapUSD] = useState<number>(getLS("ro.budgetCap", 3.0));
  const [maxOutPlanner, setMaxOutPlanner] = useState<number>(getLS("ro.maxOutPlanner", 800));
  const [maxOutResearch, setMaxOutResearch] = useState<number>(getLS("ro.maxOutResearch", 650));
  const [maxOutFacts, setMaxOutFacts] = useState<number>(getLS("ro.maxOutFacts", 700));
  const [maxOutSynth, setMaxOutSynth] = useState<number>(getLS("ro.maxOutSynth", 1200));
  const [maxSubquestions, setMaxSubquestions] = useState<number>(getLS("ro.maxSubquestions", 4));

  const [topic, setTopic] = useState<string>(getLS("ro.topic", "Should Australia adopt nuclear SMRs by 2035?"));

  // Runtime state
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<number>(0);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [activity, setActivity] = useState<ActivityItem[]>([]);
  const [plan, setPlan] = useState<PlanOut | null>(null);
  const [packets, setPackets] = useState<ResearchPacket[]>([]);
  const [finalReport, setFinalReport] = useState<FinalReport | null>(null);
  const [usage, setUsage] = useState<Usage>(newUsage());

  const abortRef = useRef<AbortController | null>(null);

  function log(line: string) {
    setLogLines((prev) => [...prev, `${new Date().toLocaleTimeString()}: ${line}`]);
  }
  function pushAct(it: ActivityItem) {
    setActivity((prev) => [...prev, { ...it, ts: new Date().toLocaleTimeString() }]);
  }
  function persistConfig() {
    if (rememberKey) setLS("ro.apiKey", apiKey); else setLS("ro.apiKey", "");
    setLS("ro.rememberKey", rememberKey);
    setLS("ro.baseUrl", baseUrl);
    setLS("ro.plannerModel", plannerModel);
    setLS("ro.researchModel", researchModel);
    setLS("ro.factsModel", factsModel);
    setLS("ro.synthModel", synthModel);
    setLS("ro.tokenCap", tokenCap);
    setLS("ro.budgetCap", budgetCapUSD);
    setLS("ro.maxOutPlanner", maxOutPlanner);
    setLS("ro.maxOutResearch", maxOutResearch);
    setLS("ro.maxOutFacts", maxOutFacts);
    setLS("ro.maxOutSynth", maxOutSynth);
    setLS("ro.maxSubquestions", maxSubquestions);
    setLS("ro.topic", topic);
  }

  function getCostSoFarUSD(): number {
    return usage.costUSD;
  }

  // ---------------- Self-test for API payload shaping ----------------
  function runShapeTests() {
    const results: string[] = [];
    try {
      const legacy = { type: "json_schema", json_schema: { name: "demo", schema: { type: "object", properties: { a: { type: "string" } }, required: ["a"] }, strict: true } };
      const norm = normalizeFormat(legacy);
      const ok1 = norm && norm.type === "json_schema" && norm.name === "demo" && norm.schema?.type === "object";
      results.push(ok1 ? "PASS: legacy json_schema normalized" : "FAIL: legacy json_schema normalization");

      const modern = { type: "json_schema", name: "demo2", schema: { type: "object", properties: { b: { type: "number" } } }, strict: true };
      const norm2 = normalizeFormat(modern);
      const ok2 = norm2 && norm2.name === "demo2" && norm2.schema?.properties?.b?.type === "number";
      results.push(ok2 ? "PASS: modern json_schema preserved" : "FAIL: modern json_schema preservation");

      const none = normalizeFormat(undefined);
      results.push(none === undefined ? "PASS: undefined format stays undefined" : "FAIL: undefined format handling");
    } catch (e: any) {
      results.push(`ERROR in tests: ${e?.message || e}`);
    }
    results.forEach((r)=>log(`[Self-test] ${r}`));
  }

  async function runPipeline() {
    if (!apiKey) { alert("Please paste your OpenAI API key"); return; }
    setRunning(true); setProgress(0); setLogLines([]); setActivity([]); setPlan(null); setPackets([]); setFinalReport(null); setUsage(newUsage());
    persistConfig();

    const abort = new AbortController();
    abortRef.current = abort;

    // Helpers for guardrails
    function bumpUsage(model: string, u?: { input_tokens?: number; output_tokens?: number }, webCalls?: number) {
      if (!u) u = { input_tokens: 0, output_tokens: 0 };
      setUsage((prev) => {
        const next = { ...prev };
        addUsage(next, { input: u!.input_tokens || 0, output: u!.output_tokens || 0, webSearchCalls: webCalls ?? 0 });
        const pricing = resolvePricing(model);
        const deltaCost = estimateCostUSD({ input: u!.input_tokens || 0, output: u!.output_tokens || 0, webSearchCalls: webCalls ?? 0, costUSD: 0 }, pricing);
        next.costUSD = +(prev.costUSD + deltaCost).toFixed(6);
        return next;
      });
    }
    function overBudget(nextTokensIn?: number, nextTokensOut?: number): boolean {
      const projectedTokens = (usage.input + usage.output) + (nextTokensIn || 0) + (nextTokensOut || 0);
      if (projectedTokens > tokenCap) return true;
      const projectedCost = getCostSoFarUSD();
      return projectedCost > budgetCapUSD;
    }

    try {
      // 1) PLAN
      log("Planning scope & subquestions…");
      const planSys = `You are the planning brain of a research team. Produce JSON with keys: objective (string), scope (string[]), subquestions (string[3..6]). Include brief_reason (<=2 sentences, high-level summary; no chain-of-thought). Keep subquestions crisp and non-overlapping.`;
      const planUser = `TOPIC: ${topic}`;
      const planRes = await callResponses({ apiKey, baseUrl, model: plannerModel, system: planSys, user: planUser, reasoningEffort: "low", maxOutputTokens: maxOutPlanner, abortSignal: abort.signal });
      bumpUsage(plannerModel, planRes.usage);
      const planJson = parseJSONSafe<PlanOut>(planRes.text);
      if (!planJson || !Array.isArray(planJson.subquestions)) throw new Error("Planner returned unexpected format. Inspect logs.");
      if (planJson.subquestions.length > maxSubquestions) planJson.subquestions = planJson.subquestions.slice(0, maxSubquestions);

      setPlan(planJson);
      pushAct({ stage: "Planner", action: "Planned research", detail: planJson.brief_reason || "Plan created", model: plannerModel, tokensIn: planRes.usage?.input_tokens, tokensOut: planRes.usage?.output_tokens });
      log(`Plan ready: ${planJson.subquestions.length} subquestions.`);
      setProgress(10);

      if (overBudget()) throw new Error("Budget cap reached after planning.");

      // 2) RESEARCH
      log("Researching subquestions…");
      const subqs = planJson.subquestions;

      const results: ResearchPacket[] = [];
      for (let idx = 0; idx < subqs.length; idx++) {
        const sq = subqs[idx];
        if (overBudget()) { log("Budget reached; skipping remaining subquestions."); break; }
        // 2a) web_search
        const wsSys = `Use the web_search tool to return 5–8 recent, credible sources for the subquestion. Output JSON array with {title,url,publisher,published,quote}.`;
        const wsUser = `SUBQUESTION: ${sq}\nRecency focus: 120 days. Prefer primary docs, .gov, .edu, major outlets.`;
        const ws = await callResponses({
          apiKey,
          baseUrl,
          model: researchModel,
          system: wsSys,
          user: wsUser,
          tools: [{ type: "web_search" }],
          toolChoice: "required",
          responseFormat: { type: "json_schema", json_schema: { name: "sources", schema: { type: "array", items: { type: "object", properties: { title: { type: "string" }, url: { type: "string" }, publisher: { type: "string" }, published: { type: "string" }, quote: { type: "string" } }, required: ["url"], additionalProperties: false } }, strict: true } },
          reasoningEffort: "medium",
          maxOutputTokens: maxOutResearch,
          abortSignal: abort.signal,
          retries: 3,
          retryBackoffMs: 700,
        });
        bumpUsage(researchModel, ws.usage, Math.max(1, countWebSearchCalls(ws.raw)));
        let sources = parseJSONSafe<Source[]>(ws.text) ?? [];
        if (sources.length === 0) {
          const cited = extractUrlCitations(ws.raw);
          if (cited.length) sources = cited;
        }
        pushAct({ stage: "Research", subq: sq, action: "web_search", detail: `Returned ${sources.length} sources`, model: researchModel, tokensIn: ws.usage?.input_tokens, tokensOut: ws.usage?.output_tokens });

        if (overBudget()) { log("Budget reached; stopping research early."); break; }

        // 2b) summarize findings
        const sumSys = `Turn sources into findings. Output JSON { subquestion, brief_reason (<=2 sentences), findings: [{claim, rationale (2–4 sentences), confidence (0..1), sources:[{title,url,publisher,published,quote}]}] }. Be specific and neutral. Cap findings at 3.`;
        const sumUser = `SUBQUESTION: ${sq}\n\nSOURCES JSON:\n${JSON.stringify(sources).slice(0, 100000)}`;
        const sum = await callResponses({
          apiKey,
          baseUrl,
          model: researchModel,
          system: sumSys,
          user: sumUser,
          responseFormat: { type: "json_schema", json_schema: { name: "research_packet", schema: { type: "object", properties: { subquestion: { type: "string" }, brief_reason: { type: "string" }, findings: { type: "array", items: { type: "object", properties: { claim: { type: "string" }, rationale: { type: "string" }, confidence: { type: "number" }, sources: { type: "array", items: { type: "object", properties: { title: { type: "string" }, url: { type: "string" }, publisher: { type: "string" }, published: { type: "string" }, quote: { type: "string" } }, required: ["url"], additionalProperties: false } } }, required: ["claim","rationale","confidence","sources"], additionalProperties: false } } }, required: ["subquestion","findings"], additionalProperties: false }, strict: true } },
          reasoningEffort: "low",
          maxOutputTokens: maxOutResearch,
          abortSignal: abort.signal,
          retries: 2,
          retryBackoffMs: 600,
        });
        bumpUsage(researchModel, sum.usage);
        const packet = parseJSONSafe<ResearchPacket>(sum.text);
        if (!packet || !Array.isArray(packet.findings)) throw new Error("Summarizer returned unexpected format.");
        if (packet.findings.length > 3) packet.findings = packet.findings.slice(0,3);
        results.push(packet);
        pushAct({ stage: "Research", subq: sq, action: "summarize", detail: `${packet.findings.length} findings`, model: researchModel, tokensIn: sum.usage?.input_tokens, tokensOut: sum.usage?.output_tokens });
        log(`Subquestion ${idx + 1}/${subqs.length} complete: ${packet.findings.length} findings.`);
        setProgress(10 + Math.round(((idx + 1) / subqs.length) * 50));
      }

      setPackets(results);

      // 3) FACT‑CHECKER
      if (!overBudget()) {
        log("Fact-checking sensitive claims…");
        const factSys = `Given draft research packets (JSON), re-search the highest-impact, lowest-confidence claims using web_search. Adjust confidences up/down and normalize citations. Return the updated packets JSON. Limit to 2 tool calls.`;
        const factUser = `PACKETS JSON:\n${JSON.stringify(results).slice(0, 160000)}`; // cap huge payloads
        const fact = await callResponses({ apiKey, baseUrl, model: factsModel, system: factSys, user: factUser, tools: [{ type: "web_search" }], toolChoice: "required", reasoningEffort: "medium", maxOutputTokens: maxOutFacts, abortSignal: abort.signal, retries: 3, retryBackoffMs: 700 });
        bumpUsage(factsModel, fact.usage, 1);
        const checkedPackets = parseJSONSafe<ResearchPacket[] | ResearchPacket>(fact.text);
        const packetsArray = Array.isArray(checkedPackets) ? checkedPackets : checkedPackets ? [checkedPackets] : results;
        setPackets(packetsArray);
        pushAct({ stage: "FactCheck", action: "verify", detail: `Reviewed claims across ${packetsArray.length} packets`, model: factsModel, tokensIn: fact.usage?.input_tokens, tokensOut: fact.usage?.output_tokens });
        setProgress(70);
      } else {
        log("Skipping fact-check due to budget cap.");
      }

      // 4) SYNTHESIZER
      log("Synthesizing the final report…");
      const synthSys = `Compose the final research brief as JSON with keys: topic, objective, scope, key_takeaways (>=3), sections:[{heading, summary, insights: findings}], gaps_and_limitations (array), overall_confidence (0..1), bibliography (>=5 sources). Merge duplicates and surface uncertainties.`;
      const synthUser = `TOPIC: ${topic}\nOBJECTIVE: ${planJson.objective}\nSCOPE: ${JSON.stringify(planJson.scope)}\nPACKETS JSON: ${JSON.stringify(packets).slice(0, 160000)}`;
      const synth = await callResponses({ apiKey, baseUrl, model: synthModel, system: synthSys, user: synthUser, reasoningEffort: "medium", maxOutputTokens: maxOutSynth, abortSignal: abort.signal, retries: 2, retryBackoffMs: 700 });
      bumpUsage(synthModel, synth.usage);
      const final = parseJSONSafe<FinalReport>(synth.text);
      if (!final) throw new Error("Synthesizer returned unexpected format.");
      setFinalReport(final);
      pushAct({ stage: "Synthesize", action: "compose", detail: `Final report ready with ${final.sections.length} sections`, model: synthModel, tokensIn: synth.usage?.input_tokens, tokensOut: synth.usage?.output_tokens });
      setProgress(100);
      log("Done.");
    } catch (err: any) {
      console.error(err);
      log(`ERROR: ${err?.message || String(err)}`);
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  }

  function stopRun() {
    if (abortRef.current) abortRef.current.abort();
    setRunning(false);
    log("Aborted.");
  }

  const canRun = useMemo(() => !!apiKey && !!topic && !running, [apiKey, topic, running]);

  const spendSoFar = getCostSoFarUSD();
  const tokenSoFar = usage.input + usage.output;
  const budgetPct = Math.min(100, Math.round((spendSoFar / budgetCapUSD) * 100));
  const tokenPct = Math.min(100, Math.round((tokenSoFar / tokenCap) * 100));

  return (
    <div className="min-h-screen w-full bg-gradient-to-b from-slate-950 via-slate-900 to-slate-900 text-slate-100 p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <header className="flex items-center justify-between">
          <h1 className="text-2xl md:text-3xl font-semibold tracking-tight">Research Orchestrator • GPT‑5</h1>
          <div className="flex gap-2">
            <Button variant="secondary" size="sm" onClick={() => {
              if (!finalReport) return; downloadBlob(`research_${Date.now()}.json`, JSON.stringify(finalReport, null, 2));
            }} disabled={!finalReport} className="bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-100">
              <Download className="h-4 w-4 mr-2"/>Download JSON
            </Button>
            <Button variant="secondary" size="sm" onClick={runShapeTests} className="bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-100">
              <ShieldCheck className="h-4 w-4 mr-2"/>Run self‑test
            </Button>
          </div>
        </header>

        <Card className="bg-slate-900 border border-slate-700">
          <CardHeader className="pb-2">
            <div className="flex items-center gap-2 text-slate-200"><Settings className="h-4 w-4"/> Configuration</div>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid md:grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="apiKey" className="text-slate-200">OpenAI API Key</Label>
                <Input id="apiKey" type="password" placeholder="sk-…" value={apiKey} onChange={(e)=>setApiKey(e.target.value)} className="bg-slate-800 border border-slate-600 text-slate-100 placeholder:text-slate-400"/>
                <div className="flex items-center gap-2 text-xs text-slate-300">
                  <input id="remember" type="checkbox" className="accent-slate-300" checked={rememberKey} onChange={(e)=>setRememberKey(e.target.checked)}/>
                  <Label htmlFor="remember" className="text-slate-300">Remember in this browser</Label>
                </div>
              </div>
              <div className="space-y-2">
                <Label htmlFor="baseUrl" className="text-slate-200">Base URL (optional)</Label>
                <Input id="baseUrl" placeholder={DEFAULT_BASE_URL} value={baseUrl} onChange={(e)=>setBaseUrl(e.target.value)} className="bg-slate-800 border border-slate-600 text-slate-100 placeholder:text-slate-400"/>
                <p className="text-xs text-slate-400 flex items-center gap-1"><LinkIcon className="h-3 w-3"/>Defaults to api.openai.com</p>
              </div>
            </div>

            <div className="grid md:grid-cols-4 gap-4">
              <ModelSelector label="Planner model" value={plannerModel} onChange={setPlannerModel} />
              <ModelSelector label="Research model" value={researchModel} onChange={setResearchModel} />
              <ModelSelector label="Fact‑check model" value={factsModel} onChange={setFactsModel} />
              <ModelSelector label="Synthesizer model" value={synthModel} onChange={setSynthModel} />
            </div>

            <div className="grid md:grid-cols-5 gap-4">
              <div>
                <Label className="text-slate-200">Token cap (total)</Label>
                <Input type="number" value={tokenCap} onChange={(e)=>setTokenCap(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
              <div>
                <Label className="text-slate-200">Budget cap ($)</Label>
                <Input type="number" step="0.25" value={budgetCapUSD} onChange={(e)=>setBudgetCapUSD(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
              <div>
                <Label className="text-slate-200">Max subquestions</Label>
                <Input type="number" value={maxSubquestions} onChange={(e)=>setMaxSubquestions(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
              <div>
                <Label className="text-slate-200">Research max out tokens</Label>
                <Input type="number" value={maxOutResearch} onChange={(e)=>setMaxOutResearch(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
              <div>
                <Label className="text-slate-200">Synth max out tokens</Label>
                <Input type="number" value={maxOutSynth} onChange={(e)=>setMaxOutSynth(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
            </div>

            <div className="grid md:grid-cols-3 gap-4">
              <div>
                <Label className="text-slate-200">Planner max out tokens</Label>
                <Input type="number" value={maxOutPlanner} onChange={(e)=>setMaxOutPlanner(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
              <div>
                <Label className="text-slate-200">Fact-check max out tokens</Label>
                <Input type="number" value={maxOutFacts} onChange={(e)=>setMaxOutFacts(Number(e.target.value))} className="bg-slate-800 border border-slate-600 text-slate-100"/>
              </div>
            </div>

            <div className="space-y-2">
              <Label className="text-slate-200">Topic</Label>
              <Textarea value={topic} onChange={(e)=>setTopic(e.target.value)} placeholder="Enter your research question…" className="bg-slate-800 border border-slate-600 text-slate-100 placeholder:text-slate-400 min-h-[80px]"/>
            </div>

            <div className="flex items-center gap-3">
              <Button onClick={runPipeline} disabled={!canRun} className="gap-2 bg-blue-600 hover:bg-blue-500">
                <Play className="h-4 w-4"/> Run
              </Button>
              <Button onClick={stopRun} disabled={!running} variant="destructive" className="gap-2 bg-rose-600 hover:bg-rose-500">
                <Square className="h-4 w-4"/> Stop
              </Button>
              <div className="flex-1"/>
              <div className="w-48">
                <Progress value={progress} />
              </div>
            </div>
          </CardContent>
        </Card>

        <div className="grid md:grid-cols-3 gap-4">
          <Card className="bg-slate-900 border border-slate-700">
            <CardHeader className="pb-1"><div className="flex items-center gap-2 text-slate-200"><Activity className="h-4 w-4"/>Run Activity</div></CardHeader>
            <CardContent className="p-3">
              <div className="h-48 overflow-auto space-y-2 text-sm">
                {activity.length===0 ? <div className="text-slate-400">No activity yet.</div> : activity.map((a,i)=> (
                  <div key={i} className="rounded-md p-2 bg-slate-800 border border-slate-600">
                    <div className="text-slate-100"><span className="text-slate-400 mr-2">{a.ts}</span>{a.stage} — <span className="text-slate-300">{a.action}</span></div>
                    {a.subq && <div className="text-slate-300 truncate">{a.subq}</div>}
                    {a.detail && <div className="text-slate-400 text-xs">{a.detail}</div>}
                    <div className="text-slate-400 text-xs">{a.model} · in {a.tokensIn ?? 0} · out {a.tokensOut ?? 0}</div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          <Card className="bg-slate-900 border border-slate-700">
            <CardHeader className="pb-1"><div className="flex items-center gap-2 text-slate-200"><DollarSign className="h-4 w-4"/>Usage & Cost</div></CardHeader>
            <CardContent className="p-3 space-y-3">
              <div className="text-sm text-slate-200">Tokens so far: <span className="font-semibold">{tokenSoFar.toLocaleString()}</span></div>
              <div className="w-full">
                <div className="text-xs text-slate-300 mb-1">Token cap</div>
                <Progress value={tokenPct} />
                <div className="text-xs text-slate-400 mt-1">{tokenPct}% of {tokenCap.toLocaleString()} tokens</div>
              </div>
              <div className="text-sm text-slate-200">Estimated spend: <span className="font-semibold">${spendSoFar.toFixed(4)}</span></div>
              <div className="w-full">
                <div className="text-xs text-slate-300 mb-1">Budget cap</div>
                <Progress value={budgetPct} />
                <div className="text-xs text-slate-400 mt-1">{budgetPct}% of ${budgetCapUSD.toFixed(2)}</div>
              </div>
            </CardContent>
          </Card>

          <Card className="bg-slate-900 border border-slate-700">
            <CardHeader className="pb-1"><div className="text-slate-200">Logs</div></CardHeader>
            <CardContent className="p-3">
              <div className="h-48 overflow-auto space-y-1 text-xs font-mono bg-slate-950 text-slate-100 p-2 rounded-md border border-slate-700">
                {logLines.length===0 ? <div className="text-slate-400">No logs yet.</div> : logLines.map((l,i)=> <div key={i}>{l}</div>)}
              </div>
            </CardContent>
          </Card>
        </div>

        <Tabs defaultValue="plan" className="w-full">
          <TabsList className="bg-slate-800/80 border border-slate-600">
            <TabsTrigger value="plan">Plan</TabsTrigger>
            <TabsTrigger value="packets">Findings</TabsTrigger>
            <TabsTrigger value="report">Final Report</TabsTrigger>
          </TabsList>

          <TabsContent value="plan" className="mt-4">
            <Card className="bg-slate-900 border border-slate-700">
              <CardContent className="p-4 space-y-4">
                {plan ? (
                  <div className="space-y-3">
                    <div>
                      <div className="text-xs uppercase text-slate-400">Objective</div>
                      <div className="text-slate-100">{plan.objective}</div>
                    </div>
                    <div>
                      <div className="text-xs uppercase text-slate-400">Scope</div>
                      <ul className="list-disc pl-5 text-slate-200">
                        {plan.scope.map((s, i)=> <li key={i}>{s}</li>)}
                      </ul>
                    </div>
                    <div>
                      <div className="text-xs uppercase text-slate-400">Subquestions</div>
                      <ol className="list-decimal pl-5 text-slate-200 space-y-1">
                        {plan.subquestions.map((s, i)=> <li key={i}>{s}</li>)}
                      </ol>
                    </div>
                    {plan.brief_reason && (
                      <div>
                        <div className="text-xs uppercase text-slate-400">Planner notes</div>
                        <div className="text-slate-300">{plan.brief_reason}</div>
                      </div>
                    )}
                  </div>
                ) : <div className="text-slate-400">No plan yet.</div>}
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="packets" className="mt-4">
            <div className="space-y-4">
              {packets.length===0 ? (
                <Card className="bg-slate-900 border border-slate-700"><CardContent className="p-4 text-slate-400">No findings yet.</CardContent></Card>
              ) : packets.map((p, idx)=> (
                <Card key={idx} className="bg-slate-900 border border-slate-700">
                  <CardHeader>
                    <div className="text-slate-100 font-semibold">Q{idx+1}. {p.subquestion}</div>
                  </CardHeader>
                  <CardContent className="space-y-3">
                    {p.brief_reason && <div className="text-slate-300 text-sm">Research notes: {p.brief_reason}</div>}
                    {p.findings.map((f, j)=> (
                      <div key={j} className="rounded-xl p-3 bg-slate-800 border border-slate-600">
                        <div className="font-medium text-slate-100">{f.claim}</div>
                        <div className="text-slate-300 text-sm mt-1">{f.rationale}</div>
                        <div className="text-xs text-slate-400 mt-2">Confidence: {(f.confidence*100).toFixed(0)}%</div>
                        <div className="mt-2 space-y-1">
                          {f.sources?.slice(0,6).map((s, k)=> (
                            <div key={k} className="text-xs text-slate-300 truncate">
                              <a href={s.url} target="_blank" className="underline decoration-slate-500 hover:decoration-slate-300 text-sky-300">{s.title || s.url}</a>
                              {s.publisher ? <span className="ml-2 text-slate-400">· {s.publisher}</span> : null}
                              {s.published ? <span className="ml-2 text-slate-400">· {s.published}</span> : null}
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </CardContent>
                </Card>
              ))}
            </div>
          </TabsContent>

          <TabsContent value="report" className="mt-4">
            <Card className="bg-slate-900 border border-slate-700">
              <CardContent className="p-4 space-y-4">
                {!finalReport ? (
                  <div className="text-slate-400">No report yet.</div>
                ) : (
                  <div className="space-y-4">
                    <div>
                      <div className="text-xs uppercase text-slate-400">Topic</div>
                      <div className="text-lg text-slate-100">{finalReport.topic}</div>
                    </div>
                    <div>
                      <div className="text-xs uppercase text-slate-400">Key takeaways</div>
                      <ul className="list-disc pl-5 text-slate-200 space-y-1">
                        {finalReport.key_takeaways.map((t,i)=> <li key={i}>{t}</li>)}
                      </ul>
                    </div>
                    <div className="grid gap-4">
                      {finalReport.sections.map((sec, i)=> (
                        <div key={i} className="rounded-xl p-4 bg-slate-800 border border-slate-600">
                          <div className="font-semibold text-slate-100">{sec.heading}</div>
                          <div className="text-sm text-slate-300 mt-1">{sec.summary}</div>
                          <div className="mt-2 space-y-2">
                            {sec.insights.map((f, j)=> (
                              <div key={j} className="text-sm">
                                <div className="text-slate-200">• {f.claim}</div>
                                <div className="text-slate-400">{f.rationale}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                    <div>
                      <div className="text-xs uppercase text-slate-400">Gaps & limitations</div>
                      <ul className="list-disc pl-5 text-slate-300">
                        {finalReport.gaps_and_limitations.map((g,i)=> <li key={i}>{g}</li>)}
                      </ul>
                    </div>
                    <div className="text-xs text-slate-300">Overall confidence: {(finalReport.overall_confidence*100).toFixed(0)}%</div>
                    <div>
                      <div className="text-xs uppercase text-slate-400">Bibliography</div>
                      <div className="grid md:grid-cols-2 gap-2 mt-1">
                        {finalReport.bibliography.map((s, i)=> (
                          <div key={i} className="text-xs text-slate-300 truncate">
                            <a href={s.url} target="_blank" className="underline decoration-slate-500 hover:decoration-slate-300 text-sky-300">{s.title || s.url}</a>
                            {s.publisher ? <span className="ml-2 text-slate-400">· {s.publisher}</span> : null}
                            {s.published ? <span className="ml-2 text-slate-400">· {s.published}</span> : null}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>

        <footer className="text-center text-xs text-slate-400 pt-4">Built for Canvas • Runs entirely client‑side using the OpenAI Responses API • Pricing sourced from OpenAI API pricing page</footer>
      </div>
    </div>
  );
}
