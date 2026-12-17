(function () {
  "use strict";

  const API_BASE = window.SIGNGUARD_API_BASE || "http://127.0.0.1:8000";
  const HISTORY_KEY = "signguard-recognition-history-v1";
  const modules = {
    digits: { label: "Digit Recognition", short: "Digits", icon: "7", href: "digit.html" },
    characters: { label: "Character Recognition", short: "Characters", icon: "A", href: "character.html" },
    signatures: { label: "Signature Verification", short: "Signatures", icon: "S", href: "signature.html" },
    handwriting: { label: "Handwriting OCR", short: "Handwriting", icon: "✎", href: "handwriting.html" }
  };

  function getHistory() {
    try {
      const value = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      return Array.isArray(value) ? value : [];
    } catch (_) {
      return [];
    }
  }

  function setHistory(items) {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 40)));
  }

  function addHistory(entry) {
    const items = getHistory();
    items.unshift(entry);
    setHistory(items);
    renderHistoryWidgets();
  }

  function escapeText(value) {
    return String(value == null ? "" : value);
  }

  function formatTime(value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  }

  function checkBackend() {
    const labels = document.querySelectorAll("[data-backend-status]");
    if (!labels.length) return;
    const setStatus = (online) => labels.forEach((label) => {
      const dot = label.parentElement && label.parentElement.querySelector(".status-dot");
      if (dot) {
        dot.classList.toggle("online", online);
        dot.classList.toggle("offline", !online);
      }
      label.textContent = online ? "Backend online" : "Backend unavailable";
      label.setAttribute("aria-label", online ? "Backend online" : "Backend unavailable");
    });
    fetch(API_BASE + "/api/health", { method: "GET" })
      .then((response) => {
        if (!response.ok) throw new Error("Backend returned " + response.status);
        return response.json();
      })
      .then((data) => {
        const online = data && data.status === "healthy";
        setStatus(online);
      })
      .catch(() => setStatus(false));
  }

  function renderRecent() {
    const container = document.querySelector("[data-recent-list]");
    if (!container) return;
    const items = getHistory().slice(0, 5);
    container.replaceChildren();
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "Your successful recognition requests will appear here.";
      container.appendChild(empty);
      return;
    }
    items.forEach((item) => {
      const module = modules[item.module] || { label: item.moduleLabel || "Recognition", icon: "•" };
      const row = document.createElement("div");
      row.className = "activity-row";
      const moduleCell = document.createElement("div");
      moduleCell.className = "activity-module";
      const icon = document.createElement("span");
      icon.className = "activity-mini-icon";
      icon.textContent = module.icon;
      const label = document.createElement("span");
      label.textContent = module.short || module.label;
      moduleCell.append(icon, label);
      const result = document.createElement("div");
      result.className = "activity-result";
      result.textContent = escapeText(item.prediction || "Completed");
      const file = document.createElement("div");
      file.className = "activity-file";
      file.textContent = escapeText(item.fileName || "Image upload");
      const time = document.createElement("div");
      time.className = "activity-time";
      time.textContent = formatTime(item.createdAt);
      row.append(moduleCell, result, file, time);
      container.appendChild(row);
    });
  }

  function renderHistoryPage() {
    const body = document.querySelector("[data-history-body]");
    const empty = document.querySelector("[data-history-empty]");
    if (!body || !empty) return;
    const items = getHistory();
    body.replaceChildren();
    empty.hidden = items.length > 0;
    items.forEach((item) => {
      const module = modules[item.module] || { label: item.moduleLabel || "Recognition" };
      const tr = document.createElement("tr");
      [
        module.label,
        item.fileName || "Image upload",
        item.prediction || "—",
        item.confidence == null ? "Not provided" : Math.round(Number(item.confidence) * 100) + "%",
        formatTime(item.createdAt)
      ].forEach((value) => {
        const td = document.createElement("td");
        td.textContent = escapeText(value);
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }

  function renderCounters() {
    const items = getHistory();
    const total = document.querySelector("[data-total-runs]");
    if (total) total.textContent = String(items.length);
    document.querySelectorAll("[data-module-runs]").forEach((element) => {
      const count = items.filter((item) => item.module === element.dataset.moduleRuns).length;
      element.textContent = String(count);
    });
  }

  function renderHistoryWidgets() {
    renderRecent();
    renderHistoryPage();
    renderCounters();
  }

  function initializeNavigation() {
    const current = location.pathname.split("/").pop() || "index.html";
    document.querySelectorAll("[data-nav-link]").forEach((link) => {
      if (link.getAttribute("href") === current) {
        link.classList.add("active");
        link.setAttribute("aria-current", "page");
      }
    });
    const title = document.body.dataset.pageTitle;
    const crumb = document.querySelector("[data-page-crumb]");
    if (title && crumb) crumb.textContent = title;
  }

  document.addEventListener("DOMContentLoaded", () => {
    initializeNavigation();
    checkBackend();
    window.setInterval(checkBackend, 30000);
    renderHistoryWidgets();
    document.querySelectorAll("[data-clear-history]").forEach((button) => {
      button.addEventListener("click", () => {
        setHistory([]);
        renderHistoryWidgets();
      });
    });
  });

  window.SignGuard = {
    API_BASE,
    addHistory,
    getHistory
  };
})();
