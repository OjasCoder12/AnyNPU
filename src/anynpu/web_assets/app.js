(function () {
  "use strict";

  var VIEWS = ["benchmarks", "generate", "system"];
  var SVG_NS = "http://www.w3.org/2000/svg";
  var cachedOverview = null;

  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function svg(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, String(attrs[key]));
      });
    }
    return node;
  }

  function fmt(value, digits) {
    if (typeof value !== "number" || !isFinite(value)) {
      return "n/a";
    }
    var places = digits === undefined ? 2 : digits;
    return value.toLocaleString("en-US", {
      minimumFractionDigits: places,
      maximumFractionDigits: places,
    });
  }

  function fmtPct(value) {
    if (typeof value !== "number" || !isFinite(value)) {
      return "n/a";
    }
    return String(Math.round(value * 10) / 10) + "%";
  }

  async function fetchJson(url, options) {
    var response;
    try {
      response = await fetch(url, options);
    } catch (error) {
      throw new Error("Could not reach the local AnyNPU server.");
    }
    var payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (!response.ok) {
      var message =
        payload && payload.error
          ? payload.error
          : "Request failed with status " + response.status + ".";
      throw new Error(message);
    }
    return payload;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function renderState(container, kind, message, actionLabel, action) {
    clear(container);
    var state = el("p", "state" + (kind === "error" ? " state--error" : ""), message);
    if (kind === "error") {
      state.setAttribute("role", "alert");
    }
    container.appendChild(state);
    if (actionLabel && action) {
      var button = el("button", "btn btn--secondary", actionLabel);
      button.type = "button";
      button.addEventListener("click", action);
      var actions = el("div", "form-actions");
      actions.appendChild(button);
      container.appendChild(actions);
    }
  }

  function statList(items) {
    var dl = el("dl", "stats");
    items.forEach(function (item) {
      var wrap = el("div", "stat");
      wrap.appendChild(el("dt", null, item[0]));
      wrap.appendChild(el("dd", null, item[1]));
      dl.appendChild(wrap);
    });
    return dl;
  }

  function barRow(label, valueText, ratio, accent) {
    var row = el("div", "bar-row");
    row.appendChild(el("span", "bar-label", label));
    var track = el("div", "bar-track");
    track.setAttribute("aria-hidden", "true");
    var fill = el("div", "bar-fill" + (accent ? " bar-fill--accent" : ""));
    fill.style.width = Math.max(2, Math.min(100, ratio * 100)).toFixed(2) + "%";
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("span", "bar-value", valueText));
    return row;
  }

  function buildScalingChart(rows) {
    var width = 640;
    var height = 240;
    var left = 48;
    var right = 14;
    var top = 18;
    var bottom = 32;
    var plotW = width - left - right;
    var plotH = height - top - bottom;
    var maxTokens = 0;
    rows.forEach(function (row) {
      if (row.median_tokens_per_s > maxTokens) {
        maxTokens = row.median_tokens_per_s;
      }
    });
    var yMax = maxTokens > 0 ? Math.ceil((maxTokens * 1.12) / 1000) * 1000 : 1;
    var batches = rows.map(function (row) {
      return Math.max(1, Number(row.batch));
    });
    var minLog = Math.min.apply(null, batches.map(function (b) { return Math.log2(b); }));
    var maxLog = Math.max.apply(null, batches.map(function (b) { return Math.log2(b); }));
    var spanLog = maxLog === minLog ? 1 : maxLog - minLog;
    var chart = svg("svg", {
      class: "chart",
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "Decode throughput by batch size on Tesla T4",
    });
    chart.appendChild(svg("title")).textContent =
      "AnyNPU Torch decode throughput by batch size on Tesla T4";

    var ticks = 4;
    for (var t = 0; t <= ticks; t += 1) {
      var value = (yMax / ticks) * t;
      var y = top + plotH - (value / yMax) * plotH;
      chart.appendChild(svg("line", {
        class: "chart-grid",
        x1: left,
        y1: y,
        x2: width - right,
        y2: y,
      }));
      var label = svg("text", {
        class: "chart-label",
        x: left - 8,
        y: y + 3,
        "text-anchor": "end",
      });
      label.textContent = Math.round(value).toLocaleString("en-US");
      chart.appendChild(label);
    }
    chart.appendChild(svg("line", {
      class: "chart-axis",
      x1: left,
      y1: top + plotH,
      x2: width - right,
      y2: top + plotH,
    }));

    var points = [];
    rows.forEach(function (row) {
      var batch = Math.max(1, Number(row.batch));
      var x = left + ((Math.log2(batch) - minLog) / spanLog) * plotW;
      var y = top + plotH - (row.median_tokens_per_s / yMax) * plotH;
      points.push({ x: x, y: y, row: row });
    });
    var pathData = points
      .map(function (point, index) {
        return (index === 0 ? "M" : "L") + point.x.toFixed(1) + " " + point.y.toFixed(1);
      })
      .join(" ");
    chart.appendChild(svg("path", { class: "chart-line", d: pathData }));

    points.forEach(function (point) {
      var circle = svg("circle", {
        class: "chart-point",
        cx: point.x.toFixed(1),
        cy: point.y.toFixed(1),
        r: "3.2",
      });
      var title = svg("title");
      title.textContent =
        "batch " + point.row.batch + ": " + fmt(point.row.median_tokens_per_s) + " tok/s";
      circle.appendChild(title);
      chart.appendChild(circle);
    });

    var tickBatches = [1, 32, 256, 1024, 1536].filter(function (value) {
      return batches.indexOf(value) !== -1;
    });
    tickBatches.forEach(function (batch) {
      var x = left + ((Math.log2(batch) - minLog) / spanLog) * plotW;
      var label = svg("text", {
        class: "chart-label",
        x: x,
        y: top + plotH + 18,
        "text-anchor": "middle",
      });
      label.textContent = String(batch);
      chart.appendChild(label);
    });
    return chart;
  }

  function renderBenchmarks(data) {
    var body = $("#benchmarks-body");
    clear(body);
    var files = data.files || {};
    var t4 = files.t4;
    var m1 = files.m1;
    if (!t4 && !m1) {
      var target = data.directory || data.requested_directory || "the repository benchmarks folder";
      renderState(
        body,
        "empty",
        "No benchmark results found in " + target + ". Run anynpu web from the repository root or pass --benchmarks-dir PATH.",
        "reload",
        loadBenchmarks
      );
      return;
    }
    if (t4) {
      var sourceLine = $("#benchmarks-source");
      if (sourceLine) {
        sourceLine.textContent =
          "source: benchmarks/smollm-135m-t4-colab.json (" +
          (t4.date || "undated") +
          ", " +
          (t4.environment ? t4.environment.hardware : "Tesla T4") +
          ")";
      }
      var results = t4.anynpu_torch.results || [];
      var single = t4.anynpu_torch.single;
      var best = t4.anynpu_torch.best;
      var ollama = t4.ollama && t4.ollama.summary ? t4.ollama.summary : null;
      if (single && ollama) {
        var maxValue = Math.max(single.median_tokens_per_s, ollama.median_tokens_per_s);
        var ratio = single.median_tokens_per_s / ollama.median_tokens_per_s;
        var comparison = el("section", "well well--chart");
        var head = el("div", "well-head");
        head.appendChild(el("h2", null, "single-stream decode"));
        head.appendChild(el("p", "readout", "batch 1, 32 tokens, prompt Hello"));
        comparison.appendChild(head);
        var bars = el("div", "bars");
        bars.appendChild(barRow(
          "AnyNPU Torch, Triton int8 CUDA graph",
          fmt(single.median_tokens_per_s) + " tok/s",
          single.median_tokens_per_s / maxValue,
          true
        ));
        bars.appendChild(barRow(
          "Ollama smollm:135m, default Q4_0 runtime",
          fmt(ollama.median_tokens_per_s) + " tok/s",
          ollama.median_tokens_per_s / maxValue,
          false
        ));
        if (ollama.best_tokens_per_s) {
          bars.appendChild(barRow(
            "Ollama best cycle",
            fmt(ollama.best_tokens_per_s) + " tok/s",
            ollama.best_tokens_per_s / maxValue,
            false
          ));
        }
        comparison.appendChild(bars);
        comparison.appendChild(el(
          "p",
          "note",
          "AnyNPU is " + fmt(ratio) + "× faster single-stream on the same T4, using int8 group-64 weight-only quantization (higher precision than Ollama Q4_0). Graph capture and warmup are excluded from timed decode."
        ));
        comparison.appendChild(el("p", "source", "source: benchmarks/smollm-135m-t4-colab.json"));
        body.appendChild(comparison);
      }
      if (best && ollama) {
        var aggregate = el("section", "well well--chart");
        var aggHead = el("div", "well-head");
        aggHead.appendChild(el("h2", null, "batched aggregate"));
        aggHead.appendChild(el("p", "readout", "peak at batch " + best.batch + ", fp16 batched path"));
        aggregate.appendChild(aggHead);
        aggregate.appendChild(statList([
          ["aggregate median", fmt(best.median_tokens_per_s) + " tok/s"],
          ["gpu utilization", (best.gpu_utilization_avg_pct === undefined ? "n/a" : best.gpu_utilization_avg_pct + "% avg / " + best.gpu_utilization_max_pct + "% max")],
          ["ratio to Ollama single-stream", fmt(best.median_tokens_per_s / ollama.median_tokens_per_s, 1) + "×"],
        ]));
        aggregate.appendChild(buildScalingChart(results));
        var wrap = el("div", "table-wrap");
        var table = el("table");
        var thead = el("thead");
        var headRow = el("tr");
        ["batch", "median tok/s", "best tok/s", "gpu util", "mode"].forEach(function (name) {
          headRow.appendChild(el("th", null, name));
        });
        thead.appendChild(headRow);
        table.appendChild(thead);
        var tbody = el("tbody");
        results.forEach(function (row) {
          var tr = el("tr");
          tr.appendChild(el("td", "num", row.batch));
          tr.appendChild(el("td", "num", fmt(row.median_tokens_per_s)));
          tr.appendChild(el("td", "num", fmt(row.best_tokens_per_s)));
          tr.appendChild(el(
            "td",
            "num",
            row.gpu_utilization_avg_pct === undefined || row.gpu_utilization_avg_pct === null
              ? "n/a"
              : row.gpu_utilization_avg_pct + "% / " + row.gpu_utilization_max_pct + "%"
          ));
          tr.appendChild(el("td", "mono", row.mode || "n/a"));
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        wrap.appendChild(table);
        aggregate.appendChild(wrap);
        var caveats = t4.caveats || [];
        if (caveats.length) {
          aggregate.appendChild(el("p", "source", "note: " + caveats[0]));
        }
        body.appendChild(aggregate);
      }
    }
    if (m1) {
      var summary = m1.summary || {};
      var cpu = el("section", "well");
      var cpuHead = el("div", "well-head");
      cpuHead.appendChild(el("h2", null, "cpu comparison"));
      cpuHead.appendChild(el("p", "readout", (m1.environment && m1.environment.hardware ? m1.environment.hardware : "Apple M1") + ", " + fmtPct(summary.paired_improvement_percent || 0) + " paired median gain"));
      cpu.appendChild(cpuHead);
      cpu.appendChild(statList([
        ["AnyNPU aggregate mean", fmt(summary.aggregate_mean_anynpu_tok_s, 1) + " tok/s"],
        ["Ollama aggregate mean", fmt(summary.aggregate_mean_ollama_tok_s, 1) + " tok/s"],
        ["paired wins", String(summary.anynpu_paired_wins || 0) + " / " + String(summary.cycle_count || 0)],
      ]));
      var cpuWrap = el("div", "table-wrap");
      var cpuTable = el("table");
      var cpuBody = el("tbody");
      var cpuRows = [
        ["aggregate mean", "tok/s", summary.aggregate_mean_anynpu_tok_s, summary.aggregate_mean_ollama_tok_s],
        ["marginal median", "tok/s", summary.marginal_median_anynpu_tok_s, summary.marginal_median_ollama_tok_s],
        ["best cycle", "tok/s", summary.anynpu_best_tok_s, summary.ollama_best_tok_s],
      ];
      cpuRows.forEach(function (row) {
        var tr = el("tr");
        tr.appendChild(el("td", null, row[0]));
        tr.appendChild(el("td", "num", fmt(row[2], 1) + " " + row[1]));
        tr.appendChild(el("td", "num", fmt(row[3], 1) + " " + row[1]));
        cpuBody.appendChild(tr);
      });
      var cpuHeadRow = el("tr");
      ["metric", "AnyNPU Q4 block-64", "Ollama Q4_0"].forEach(function (name) {
        cpuHeadRow.appendChild(el("th", null, name));
      });
      cpuTable.appendChild(el("thead")).appendChild(cpuHeadRow);
      cpuTable.appendChild(cpuBody);
      cpuWrap.appendChild(cpuTable);
      cpu.appendChild(cpuWrap);
      cpu.appendChild(el("p", "source", "source: benchmarks/smollm-135m-m1-cpu.json"));
      body.appendChild(cpu);
    }
  }

  async function loadBenchmarks() {
    var body = $("#benchmarks-body");
    if (!body) {
      return;
    }
    renderState(body, "loading", "loading benchmarks…");
    try {
      var data = await fetchJson("/api/benchmarks");
      renderBenchmarks(data);
    } catch (error) {
      renderState(body, "error", error.message || "Could not load benchmarks.", "retry", loadBenchmarks);
    }
  }

  function renderSystem(data) {
    var body = $("#system-body");
    clear(body);
    var dl = el("dl", "facts");
    function addFact(label, value) {
      dl.appendChild(el("dt", null, label));
      dl.appendChild(el("dd", null, value));
    }
    addFact("anynpu version", data.version || "unknown");
    addFact("python", data.python || "unknown");
    addFact("platform", data.platform || "unknown");
    if (data.default_model) {
      addFact("default model", data.default_model);
    }
    addFact("benchmarks directory", data.benchmarks_dir || "not found");
    var torchInfo = data.torch_backend || {};
    if (torchInfo.available) {
      var torchParts = [];
      if (torchInfo.torch_version) {
        torchParts.push("torch " + torchInfo.torch_version);
      }
      if (torchInfo.transformers_version) {
        torchParts.push("transformers " + torchInfo.transformers_version);
      }
      if (torchInfo.cuda_device) {
        torchParts.push("cuda " + torchInfo.cuda_device);
      } else if (torchInfo.mps_available) {
        torchParts.push("mps");
      } else {
        torchParts.push("cpu");
      }
      addFact("torch backend", torchParts.join(", "));
    } else {
      addFact("torch backend", "unavailable: " + (torchInfo.error || "not installed"));
    }
    var llm = data.llm || {};
    if (llm.available) {
      addFact("rust llm runtime", "available");
      if (llm.supported_architectures) {
        addFact("architectures", llm.supported_architectures.join(", "));
      }
      if (llm.features) {
        var features = el("ul", "feature-list");
        Object.keys(llm.features).sort().forEach(function (name) {
          features.appendChild(el("li", null, name + ": " + llm.features[name]));
        });
        dl.appendChild(el("dt", null, "features"));
        var dd = el("dd");
        dd.appendChild(features);
        dl.appendChild(dd);
      }
    } else {
      addFact("rust llm runtime", "unavailable: " + (llm.error || "not built"));
    }
    body.appendChild(dl);
    var actions = el("div", "form-actions");
    var refresh = el("button", "btn btn--secondary", "refresh");
    refresh.type = "button";
    refresh.addEventListener("click", function () { loadSystem(); });
    actions.appendChild(refresh);
    body.appendChild(actions);
  }

  async function loadSystem() {
    var body = $("#system-body");
    if (!body) {
      return;
    }
    renderState(body, "loading", "loading system status…");
    try {
      var data = await fetchJson("/api/overview");
      cachedOverview = data;
      renderSystem(data);
    } catch (error) {
      renderState(body, "error", error.message || "Could not load system status.", "retry", loadSystem);
    }
  }

  async function primeOverview() {
    try {
      var data = await fetchJson("/api/overview");
      cachedOverview = data;
      var modelInput = $("#model");
      if (modelInput && !modelInput.value && data.default_model) {
        modelInput.value = data.default_model;
      }
    } catch (error) {
      // The system tab reports the error when opened.
    }
  }

  function renderGeneration(output, data) {
    clear(output);
    var meta = el("div", "output-meta");
    meta.appendChild(el("span", "readout", "backend " + (data.backend || "torch")));
    meta.appendChild(el("span", "readout", (data.generated_tokens || 0) + " tokens"));
    if (data.decode_ms !== undefined && data.decode_ms !== null) {
      meta.appendChild(el("span", "readout", "decode " + fmt(data.decode_ms, 1) + " ms"));
    }
    if (data.decode_mode) {
      meta.appendChild(el("span", "readout", data.decode_mode));
    }
    if (data.quantization) {
      meta.appendChild(el("span", "readout", data.quantization));
    }
    output.appendChild(meta);
    var text = data.text;
    if (!text && Array.isArray(data.tokens)) {
      text = data.tokens.join(" ");
    }
    output.appendChild(el("p", "output-text", text || "(empty response)"));
  }

  function setupGenerate() {
    var form = $("#generate-form");
    var button = $("#generate-button");
    var status = $("#generate-status");
    var output = $("#generate-output");
    if (!form || !button || !status || !output) {
      return;
    }
    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      var modelInput = $("#model");
      var promptInput = $("#prompt");
      var maxInput = $("#max-tokens");
      var backendInput = $("#backend");
      var model = modelInput ? modelInput.value.trim() : "";
      var prompt = promptInput ? promptInput.value.trim() : "";
      var maxTokens = maxInput ? parseInt(maxInput.value, 10) : 32;
      if (!model) {
        status.textContent = "enter a model directory";
        if (modelInput) {
          modelInput.focus();
        }
        return;
      }
      if (!prompt) {
        status.textContent = "enter a prompt";
        if (promptInput) {
          promptInput.focus();
          promptInput.reportValidity();
        }
        return;
      }
      if (!isFinite(maxTokens) || maxTokens < 1 || maxTokens > 256) {
        status.textContent = "max tokens must be 1 to 256";
        if (maxInput) {
          maxInput.focus();
        }
        return;
      }
      button.disabled = true;
      status.textContent = "generating…";
      renderState(output, "loading", "running model…");
      try {
        var data = await fetchJson("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: model,
            backend: backendInput ? backendInput.value : "auto",
            prompt: prompt,
            max_tokens: maxTokens,
          }),
        });
        renderGeneration(output, data);
        status.textContent = "generated " + (data.generated_tokens || 0) + " tokens";
      } catch (error) {
        renderState(output, "error", error.message || "Generation failed.");
        status.textContent = "generation failed";
      } finally {
        button.disabled = false;
      }
    });
  }

  function setupRouting() {
    var tabs = Array.prototype.slice.call(document.querySelectorAll(".tab"));
    function viewFromHash() {
      var name = (window.location.hash || "").replace(/^#/, "");
      return VIEWS.indexOf(name) !== -1 ? name : "benchmarks";
    }
    function applyView(view, focusPanel) {
      VIEWS.forEach(function (name) {
        var tab = document.querySelector('.tab[data-view="' + name + '"]');
        var panel = document.getElementById("panel-" + name);
        var active = name === view;
        if (tab) {
          tab.setAttribute("aria-selected", active ? "true" : "false");
          tab.tabIndex = active ? 0 : -1;
        }
        if (panel) {
          if (active) {
            panel.removeAttribute("hidden");
          } else {
            panel.setAttribute("hidden", "");
          }
        }
      });
      if (view === "system" && !$("#system-body .facts")) {
        loadSystem();
      }
      if (focusPanel) {
        var panel = document.getElementById("panel-" + view);
        if (panel) {
          panel.focus();
        }
      }
    }
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        var view = tab.getAttribute("data-view");
        if (window.location.hash !== "#" + view) {
          window.location.hash = view;
        } else {
          applyView(view, false);
        }
      });
      tab.addEventListener("keydown", function (event) {
        var index = tabs.indexOf(tab);
        var next = null;
        if (event.key === "ArrowRight") {
          next = tabs[(index + 1) % tabs.length];
        } else if (event.key === "ArrowLeft") {
          next = tabs[(index - 1 + tabs.length) % tabs.length];
        } else if (event.key === "Home") {
          next = tabs[0];
        } else if (event.key === "End") {
          next = tabs[tabs.length - 1];
        }
        if (next) {
          event.preventDefault();
          next.focus();
          var view = next.getAttribute("data-view");
          window.location.hash = view;
        }
      });
    });
    window.addEventListener("hashchange", function () {
      applyView(viewFromHash(), false);
    });
    var initial = viewFromHash();
    if (!window.location.hash) {
      try {
        window.history.replaceState(null, "", "#" + initial);
      } catch (error) {
        // routing still works without history updates
      }
    }
    applyView(initial, false);
  }

  function init() {
    setupRouting();
    setupGenerate();
    primeOverview();
    loadBenchmarks();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
