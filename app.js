const DEFAULT_API = localStorage.getItem("sia_api_url") || "http://localhost:8000";
let apiBaseUrl = DEFAULT_API.replace(/\/$/, "");
let currentSymbol = "";
let currentChartType = "daily";
let chart = null;
let candleSeries = null;

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[m]));
}

async function apiFetch(path, options = {}) {
  const res = await fetch(`${apiBaseUrl}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

function switchView(target) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((el) => el.classList.remove("active"));
  const v = document.getElementById(`view-${target}`);
  if (v) v.classList.add("active");
  const btn = document.querySelector(`.nav-btn[data-target="${target}"]`);
  if (btn) btn.classList.add("active");
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const t = btn.dataset.target;
    switchView(t);
    if (t === "performance") loadPerformance();
  });
});

document.querySelectorAll(".chip[data-chart]").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.querySelectorAll(".chip[data-chart]").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    currentChartType = chip.dataset.chart;
    if (currentSymbol) loadSymbolChart(currentSymbol);
  });
});

async function loadHealth() {
  const badge = document.getElementById("conn-badge");
  const grid = document.getElementById("health-grid");
  try {
    const h = await apiFetch("/api/system/health");
    badge.textContent = h.db_connected ? "API 연결됨" : "DB 미연결";
    badge.className = `badge ${h.db_connected ? "badge-ok" : "badge-warn"}`;
    grid.innerHTML = [
      ["DB 연결", h.db_connected ? "정상" : "실패"],
      ["FinanceDataReader", h.fdr_available ? "사용 가능" : "미설치"],
      ["yfinance", h.yf_available ? "사용 가능" : "미설치"],
      ["LLM API 설정", h.llm_configured ? "설정됨" : "미설정"],
    ].map(([k, v]) => `<div class="stat-box"><div class="stat-label">${esc(k)}</div><div class="stat-val">${esc(v)}</div></div>`).join("");
  } catch (e) {
    badge.textContent = "API 미연결";
    badge.className = "badge badge-warn";
    grid.innerHTML = `<div class="empty-state">백엔드(${esc(apiBaseUrl)}) 연결 실패: ${esc(e.message)}</div>`;
  }
}

async function loadMarkets() {
  const box = document.getElementById("markets-list");
  try {
    const rows = await apiFetch("/api/markets");
    if (!rows.length) {
      box.textContent = "등록된 시장 정보가 없습니다. 상단 '무료 데이터 수집' 버튼을 눌러주세요.";
      return;
    }
    box.innerHTML = rows.map((m) => {
      const idx = m.latest_index;
      const right = idx
        ? `<span><strong>${esc(idx.code)}</strong> ${Number(idx.close).toLocaleString()} (${idx.change_pct >= 0 ? "+" : ""}${Number(idx.change_pct).toFixed(2)}%)</span>`
        : `<span class="muted">${esc(m.timezone)} · ${esc(m.currency)}</span>`;
      return `<div class="list-item"><span>${esc(m.name)} (${esc(m.code)})</span>${right}</div>`;
    }).join("");
  } catch (e) {
    box.textContent = `시장 조회 불가: ${e.message}`;
  }
}

async function runScreener(targetId = "screener-list") {
  const box = document.getElementById(targetId);
  const market = document.getElementById("filter-market")?.value || "";
  const sort = document.getElementById("filter-sort")?.value || "prob_up_desc";
  const params = new URLSearchParams({ sort_by: sort });
  if (market) params.set("market", market);
  try {
    const items = await apiFetch(`/api/screener?${params.toString()}`);
    if (!items.length) {
      box.textContent = "조건에 맞는 예측 결과가 없습니다.";
      return;
    }
    box.innerHTML = items.map((it) => `
      <div class="list-item" style="cursor:pointer" data-sym="${esc(it.ticker)}">
        <div>
          <strong>${esc(it.name)}</strong> <span class="muted">${esc(it.ticker)} · ${esc(it.exchange)}</span>
          <div class="muted">상태: ${esc(it.data_freshness)} / ${esc(it.status)}</div>
        </div>
        <div style="text-align:right">
          <div style="color:var(--up);font-weight:700">상승 ${(it.prob_up * 100).toFixed(1)}%</div>
          <div class="muted">하락 ${(it.prob_down * 100).toFixed(1)}%</div>
        </div>
      </div>
    `).join("");
    box.querySelectorAll("[data-sym]").forEach((el) => {
      el.addEventListener("click", () => {
        document.getElementById("detail-symbol").value = el.dataset.sym;
        switchView("detail");
        loadSymbolDetail(el.dataset.sym);
      });
    });
  } catch (e) {
    box.textContent = `스캐너 조회 실패: ${e.message}`;
  }
}

function renderChart(rows) {
  const container = document.getElementById("price-chart");
  container.innerHTML = "";
  if (!window.LightweightCharts || !rows.length) {
    container.innerHTML = `<div class="empty-state" style="padding:16px">표시할 시세 데이터가 없습니다.</div>`;
    return;
  }
  chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: 280,
    layout: { background: { color: "#0d1320" }, textColor: "#9fb0cc" },
    grid: { vertLines: { color: "#1d273b" }, horzLines: { color: "#1d273b" } },
    timeScale: { borderColor: "#253047" },
  });
  candleSeries = chart.addCandlestickSeries({
    upColor: "#ef4444", downColor: "#3b82f6",
    borderVisible: false, wickUpColor: "#ef4444", wickDownColor: "#3b82f6",
  });
  const data = rows.map((r) => ({
    time: currentChartType === "daily" ? r.time : Math.floor(new Date(r.time).getTime() / 1000),
    open: r.open, high: r.high, low: r.low, close: r.close,
  }));
  candleSeries.setData(data);
  chart.timeScale().fitContent();
}

async function loadSymbolChart(symbol) {
  try {
    const path = currentChartType === "daily"
      ? `/api/stocks/${encodeURIComponent(symbol)}/prices/daily`
      : `/api/stocks/${encodeURIComponent(symbol)}/prices/hourly`;
    const rows = await apiFetch(path);
    renderChart(rows);
  } catch (e) {
    document.getElementById("price-chart").innerHTML = `<div class="empty-state" style="padding:16px">차트 로드 실패: ${esc(e.message)}</div>`;
  }
}

async function loadSymbolDetail(symbol) {
  if (!symbol) return;
  currentSymbol = symbol.trim().toUpperCase();
  const header = document.getElementById("detail-header");
  const predBox = document.getElementById("detail-prediction");
  const repBox = document.getElementById("detail-report");
  try {
    const s = await apiFetch(`/api/stocks/${encodeURIComponent(currentSymbol)}`);
    header.innerHTML = `<strong>${esc(s.name)}</strong> (${esc(s.ticker)}) · ${esc(s.market_code)} / ${esc(s.exchange)}`;
  } catch (e) {
    header.textContent = `종목 조회 실패: ${e.message}`;
  }
  await loadSymbolChart(currentSymbol);
  try {
    const p = await apiFetch(`/api/stocks/${encodeURIComponent(currentSymbol)}/prediction`);
    const u = (p.prob_up * 100).toFixed(1), f = (p.prob_flat * 100).toFixed(1), d = (p.prob_down * 100).toFixed(1);
    predBox.innerHTML = `
      <div>상승 <b>${u}%</b> · 보합 <b>${f}%</b> · 하락 <b>${d}%</b></div>
      <div class="prob-bar">
        <div class="prob-up" style="width:${u}%"></div>
        <div class="prob-flat" style="width:${f}%"></div>
        <div class="prob-down" style="width:${d}%"></div>
      </div>
      <div class="muted" style="margin-top:6px">기준가: ${esc(p.base_close)} · 신선도: ${esc(p.data_freshness)}</div>
    `;
  } catch (e) {
    predBox.textContent = `예측 조회 불가: ${e.message}`;
  }
  try {
    const reps = await apiFetch(`/api/stocks/${encodeURIComponent(currentSymbol)}/reports`);
    if (!reps.length) {
      repBox.textContent = "저장된 보고서가 없습니다.";
    } else {
      const r = reps[0].report;
      repBox.innerHTML = `
        <div><strong>요약:</strong> ${esc(r.stock_summary)}</div>
        <div class="muted" style="margin-top:4px">${esc(r.interpretation)}</div>
        <div class="muted" style="margin-top:4px">기준 시각: ${esc(r.data_as_of)}</div>
      `;
    }
  } catch {
    repBox.textContent = "보고서 조회 불가";
  }
}

async function loadPerformance() {
  const perfBox = document.getElementById("perf-list");
  const histBox = document.getElementById("history-list");
  try {
    const models = await apiFetch("/api/performance");
    perfBox.innerHTML = models.length
      ? models.map((m) => `<div class="list-item"><span>${esc(m.market_code)} · ${esc(m.model_name)} (${esc(m.version)})</span><span class="muted">${m.is_active ? "활성" : "비활성"}</span></div>`).join("")
      : "등록된 모델 검증 결과가 없습니다.";
  } catch (e) {
    perfBox.textContent = `성능 조회 실패: ${e.message}`;
  }
  try {
    const rows = await apiFetch("/api/predictions/history");
    histBox.innerHTML = rows.length
      ? rows.map((r) => `<div class="list-item"><span>${esc(r.ticker)} (${esc(r.evaluated_date)})</span><span>${r.actual_return_pct}% · ${r.is_hit ? "적중" : "미적중"}</span></div>`).join("")
      : "평가된 과거 예측 이력이 없습니다.";
  } catch (e) {
    histBox.textContent = `이력 조회 실패: ${e.message}`;
  }
}

document.getElementById("btn-sync-data").addEventListener("click", async () => {
  const msg = document.getElementById("sync-status");
  const btn = document.getElementById("btn-sync-data");
  btn.disabled = true;
  msg.textContent = "FinanceDataReader / yfinance로 KR·US 데이터 수집 및 예측 계산 중... (최대 1분 내외)";
  try {
    const res = await apiFetch("/api/system/sync", { method: "POST" });
    msg.textContent = `수집 완료: 종목 ${res.stocks_synced.length}개, 지수 ${res.indices_saved}건, 오류 ${res.errors.length}건`;
    await loadMarkets();
    await runScreener("dashboard-candidates");
  } catch (e) {
    msg.textContent = `수집 실패: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("btn-run-screener").addEventListener("click", () => runScreener("screener-list"));
document.getElementById("btn-load-symbol").addEventListener("click", () => {
  loadSymbolDetail(document.getElementById("detail-symbol").value);
});
document.getElementById("btn-gen-report").addEventListener("click", async () => {
  if (!currentSymbol) return;
  const repBox = document.getElementById("detail-report");
  repBox.textContent = "보고서 생성 요청 중...";
  try {
    const res = await apiFetch(`/api/stocks/${encodeURIComponent(currentSymbol)}/report`, { method: "POST" });
    repBox.innerHTML = `<div><strong>요약:</strong> ${esc(res.report.stock_summary)}</div><div class="muted">${esc(res.report.interpretation)}</div>`;
  } catch (e) {
    repBox.textContent = `보고서 생성 실패: ${e.message}`;
  }
});

document.getElementById("api-base-url").value = apiBaseUrl;
document.getElementById("btn-save-settings").addEventListener("click", () => {
  apiBaseUrl = document.getElementById("api-base-url").value.trim().replace(/\/$/, "");
  localStorage.setItem("sia_api_url", apiBaseUrl);
  document.getElementById("settings-status").textContent = "저장되었습니다. 연결 상태를 확인합니다.";
  loadHealth();
  loadMarkets();
});

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("service-worker.js").catch(() => {});
}

loadHealth();
loadMarkets();
runScreener("dashboard-candidates");
