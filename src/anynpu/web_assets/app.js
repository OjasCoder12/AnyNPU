(function () {
  "use strict";

  var VIEWS = ["benchmarks", "generate", "system"];
  var SVG_NS = "http://www.w3.org/2000/svg";
  var STORAGE = {
    history: "anynpu.console.history.v1",
    models: "anynpu.console.models.v1",
  };
  var HISTORY_LIMIT = 12;
  var MODEL_LIMIT = 8;

  var state = {
    overview: null,
    history: [],
    recentModels: [],
    running: false,
    generated: null,
  };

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

  function numOrNull(value) {
    if (value === null || value === undefined || value === "") {
      return null;
    }
    var number = Number(value);
    return isFinite(number) ? number : null;
  }

  function tokensPerSecond(data) {
    var generated = Number(data && data.generated_tokens ? data.generated_tokens : 0);
    var decodeMs = Number(data && data.decode_ms);
    if (generated > 0 && isFinite(decodeMs) && decodeMs > 0) {
      return generated / (decodeMs / 1000);
    }
    return null;
  }

  function timeLabel(timestamp) {
    var date = new Date(timestamp);
    if (isNaN(date.getTime())) {
      return "unknown time";
    }
    return date.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
  }

  function readStorage(key, fallback) {
    try {
      var raw = window.localStorage.getItem(key);
      if (!raw) {
        return fallback;
      }
      var parsed = JSON.parse(raw);
      return parsed === null || parsed === undefined ? fallback : parsed;
    } catch (error) {
      return fallback;
    }
  }

  function writeStorage(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
      return true;
    } catch (error) {
      return false;
    }
  }

  function downloadText(filename, text, mime) {
    var blob = new Blob([text], { type: mime || "text/plain;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var link = el("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 1000);
  }

  async function copyText(text) {
    if (!text) {
      return false;
    }
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (error) {
      // fall through to the textarea fallback
    }
    try {
      var area = el("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      var copied = document.execCommand("copy");
      document.body.removeChild(area);
      return copied;
    } catch (error) {
      return false;
    }
  }

  function copyWithFeedback(button, text) {
    var original = button.textContent;
    copyText(text).then(function (copied) {
      button.textContent = copied ? "copied" : "copy failed";
      setTimeout(function () {
        button.textContent = original;
      }, 1400);
    });
  }

  function csvCell(value) {
    var text = value === null || value === undefined ? "" : String(value);
    if (/[",\n\r]/.test(text)) {
      return '"' + text.replace(/"/g, '""') + '"';
    }
    return text;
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
    var stateNode = el("p", "state" + (kind === "error" ? " state--error" : ""), message);
    if (kind === "error") {
      stateNode.setAttribute("role", "alert");
    }
    container.appendChild(stateNode);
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

  function chipRow(items) {
    var row = el("div", "chips");
    items.forEach(function (item) {
      if (item) {
        row.appendChild(el("span", "chip", item));
      }
    });
    return row;
  }

  function field(labelText, control) {
    var wrap = el("div", "field");
    var id = control.getAttribute("id");
    if (id) {
      var label = el("label", null, labelText);
      label.setAttribute("for", id);
      wrap.appendChild(label);
    }
    wrap.appendChild(control);
    return wrap;
  }

  // ---------------------------------------------------------------------------
  // Charts
  // ---------------------------------------------------------------------------

  function niceCeil(value) {
    if (!(value > 0) || !isFinite(value)) {
      return 1;
    }
    var exp = Math.pow(10, Math.floor(Math.log10(value)));
    var frac = value / exp;
    var pick = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 2.5 ? 2.5 : frac <= 5 ? 5 : 10;
    return pick * exp;
  }

  var CHART_METRICS = {
    median_tokens_per_s: {
      label: "decode throughput (tok/s)",
      value: function (row) {
        return numOrNull(row.median_tokens_per_s);
      },
      format: function (value) {
        return fmt(value, 2) + " tok/s";
      },
      axis: function (value) {
        return Math.round(value).toLocaleString("en-US");
      },
    },
    gpu_utilization_avg_pct: {
      label: "gpu utilization (avg %)",
      value: function (row) {
        return numOrNull(row.gpu_utilization_avg_pct);
      },
      format: function (value) {
        return fmt(value, 1) + "%";
      },
      axis: function (value) {
        return Math.round(value) + "%";
      },
      fixedMax: 100,
    },
    median_decode_ms: {
      label: "decode latency (ms, lower is better)",
      value: function (row) {
        return numOrNull(row.median_decode_ms);
      },
      format: function (value) {
        return fmt(value, 2) + " ms";
      },
      axis: function (value) {
        return fmt(value, 0);
      },
    },
    gpu_memory_max_mib: {
      label: "gpu memory (max MiB)",
      value: function (row) {
        return numOrNull(row.gpu_memory_max_mib);
      },
      format: function (value) {
        return fmt(value, 0) + " MiB";
      },
      axis: function (value) {
        return fmt(value, 0);
      },
    },
  };

  function buildMetricChart(rows, metricKey) {
    var config = CHART_METRICS[metricKey] || CHART_METRICS.median_tokens_per_s;
    var wrap = el("div", "chart-wrap");
    var sorted = rows.slice().sort(function (a, b) {
      return Number(a.batch) - Number(b.batch);
    });
    var plotted = [];
    sorted.forEach(function (row) {
      var value = config.value(row);
      if (value !== null) {
        plotted.push({ row: row, value: value });
      }
    });
    if (!plotted.length) {
      wrap.appendChild(el("p", "state", "no data for this metric"));
      return wrap;
    }

    var width = 640;
    var height = 240;
    var left = 56;
    var right = 16;
    var top = 18;
    var bottom = 34;
    var plotW = width - left - right;
    var plotH = height - top - bottom;
    var maxValue = Math.max.apply(null, plotted.map(function (point) { return point.value; }));
    var yMax = config.fixedMax ? config.fixedMax : niceCeil(maxValue * 1.12);
    var batches = sorted.map(function (row) {
      return Math.max(1, Number(row.batch));
    });
    var minLog = Math.min.apply(null, batches.map(function (batch) { return Math.log2(batch); }));
    var maxLog = Math.max.apply(null, batches.map(function (batch) { return Math.log2(batch); }));
    var spanLog = maxLog === minLog ? 1 : maxLog - minLog;

    var chart = svg("svg", {
      class: "chart",
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "AnyNPU Torch " + config.label + " by batch size",
    });
    chart.appendChild(svg("title")).textContent =
      "AnyNPU Torch " + config.label + " by batch size";

    var ticks = 4;
    for (var t = 0; t <= ticks; t += 1) {
      var tickValue = (yMax / ticks) * t;
      var y = top + plotH - (tickValue / yMax) * plotH;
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
      label.textContent = config.axis(tickValue);
      chart.appendChild(label);
    }
    chart.appendChild(svg("line", {
      class: "chart-axis",
      x1: left,
      y1: top + plotH,
      x2: width - right,
      y2: top + plotH,
    }));

    function xFor(batch) {
      return left + ((Math.log2(Math.max(1, batch)) - minLog) / spanLog) * plotW;
    }

    var points = plotted.map(function (point) {
      return {
        x: xFor(point.row.batch),
        y: top + plotH - (point.value / yMax) * plotH,
        row: point.row,
        value: point.value,
      };
    });
    if (points.length > 1) {
      var pathData = points
        .map(function (point, index) {
          return (index === 0 ? "M" : "L") + point.x.toFixed(1) + " " + point.y.toFixed(1);
        })
        .join(" ");
      chart.appendChild(svg("path", { class: "chart-line", d: pathData }));
    }
    points.forEach(function (point) {
      var circle = svg("circle", {
        class: "chart-point",
        cx: point.x.toFixed(1),
        cy: point.y.toFixed(1),
        r: "3.4",
      });
      var title = svg("title");
      title.textContent = "batch " + point.row.batch + ": " + config.format(point.value);
      circle.appendChild(title);
      chart.appendChild(circle);
    });

    var labelBatches = batches.filter(function (value, index, list) {
      return list.indexOf(value) === index;
    });
    if (labelBatches.length > 5) {
      var picked = [];
      for (var i = 0; i < 5; i += 1) {
        picked.push(labelBatches[Math.round((i * (labelBatches.length - 1)) / 4)]);
      }
      labelBatches = picked.filter(function (value, index, list) {
        return list.indexOf(value) === index;
      });
    }
    labelBatches.forEach(function (batch) {
      var labelX = svg("text", {
        class: "chart-label",
        x: xFor(batch).toFixed(1),
        y: top + plotH + 19,
        "text-anchor": "middle",
      });
      labelX.textContent = String(batch);
      chart.appendChild(labelX);
    });

    wrap.appendChild(chart);
    return wrap;
  }

  // ---------------------------------------------------------------------------
  // Benchmark results table (search, sort, paginate, export)
  // ---------------------------------------------------------------------------

  function utilText(row) {
    var avg = numOrNull(row.gpu_utilization_avg_pct);
    if (avg === null) {
      return "n/a";
    }
    var max = numOrNull(row.gpu_utilization_max_pct);
    return avg + "% / " + (max === null ? "n/a" : max + "%");
  }

  var BENCH_COLUMNS = [
    {
      key: "batch",
      label: "batch",
      numeric: true,
      sortValue: function (row) { return numOrNull(row.batch); },
      text: function (row) { return String(row.batch); },
    },
    {
      key: "median_tokens_per_s",
      label: "median tok/s",
      numeric: true,
      sortValue: function (row) { return numOrNull(row.median_tokens_per_s); },
      text: function (row) { return fmt(row.median_tokens_per_s); },
    },
    {
      key: "best_tokens_per_s",
      label: "best tok/s",
      numeric: true,
      sortValue: function (row) { return numOrNull(row.best_tokens_per_s); },
      text: function (row) { return fmt(row.best_tokens_per_s); },
    },
    {
      key: "median_decode_ms",
      label: "decode ms",
      numeric: true,
      sortValue: function (row) { return numOrNull(row.median_decode_ms); },
      text: function (row) { return fmt(row.median_decode_ms, 2); },
    },
    {
      key: "gpu_utilization_avg_pct",
      label: "gpu util",
      numeric: true,
      sortValue: function (row) { return numOrNull(row.gpu_utilization_avg_pct); },
      text: utilText,
    },
    {
      key: "gpu_memory_max_mib",
      label: "vram mib",
      numeric: true,
      sortValue: function (row) { return numOrNull(row.gpu_memory_max_mib); },
      text: function (row) {
        var value = numOrNull(row.gpu_memory_max_mib);
        return value === null ? "n/a" : fmt(value, 0);
      },
    },
    {
      key: "mode",
      label: "mode",
      numeric: false,
      sortValue: function (row) { return String(row.mode || ""); },
      text: function (row) { return row.mode || "n/a"; },
    },
  ];

  function activeColumns(rows) {
    return BENCH_COLUMNS.filter(function (column) {
      if (column.key === "batch" || column.key === "mode") {
        return true;
      }
      return rows.some(function (row) {
        return column.sortValue(row) !== null;
      });
    });
  }

  function buildResultsTable(rows, options) {
    options = options || {};
    var columns = activeColumns(rows);
    var tableState = {
      query: "",
      pageSize: 5,
      page: 1,
      sortKey: options.initialSort || "batch",
      sortDir: options.initialDir || "asc",
    };
    var root = el("div", "table-widget");

    var toolbar = el("div", "table-toolbar");
    var searchField = el("label", "search-field");
    var searchInput = el("input");
    searchInput.type = "search";
    searchInput.placeholder = "search rows…";
    searchInput.setAttribute("aria-label", "search benchmark rows");
    searchField.appendChild(searchInput);
    toolbar.appendChild(searchField);

    var tools = el("div", "table-tools");
    var exportCsv = el("button", "btn btn--secondary btn--small", "export csv");
    exportCsv.type = "button";
    exportCsv.title = "export filtered rows as CSV";
    var exportJson = el("button", "btn btn--secondary btn--small", "export json");
    exportJson.type = "button";
    exportJson.title = "export filtered rows as JSON";
    var pageSizeLabel = el("label", "inline-control");
    pageSizeLabel.appendChild(el("span", "readout", "rows"));
    var pageSize = el("select");
    pageSize.setAttribute("aria-label", "rows per page");
    [5, 10, 25].forEach(function (size) {
      var option = el("option", null, String(size));
      option.value = String(size);
      if (size === tableState.pageSize) {
        option.selected = true;
      }
      pageSize.appendChild(option);
    });
    pageSizeLabel.appendChild(pageSize);
    tools.appendChild(exportCsv);
    tools.appendChild(exportJson);
    tools.appendChild(pageSizeLabel);
    toolbar.appendChild(tools);
    root.appendChild(toolbar);

    var wrap = el("div", "table-wrap");
    var table = el("table");
    var thead = el("thead");
    var headRow = el("tr");
    var headerButtons = {};
    columns.forEach(function (column) {
      var th = el("th");
      th.setAttribute("scope", "col");
      th.setAttribute("aria-sort", "none");
      var button = el("button", "sort-btn");
      button.type = "button";
      button.appendChild(el("span", null, column.label));
      var indicator = el("span", "sort-indicator");
      indicator.setAttribute("aria-hidden", "true");
      indicator.textContent = "↕";
      button.appendChild(indicator);
      button.addEventListener("click", function () {
        if (tableState.sortKey === column.key) {
          tableState.sortDir = tableState.sortDir === "asc" ? "desc" : "asc";
        } else {
          tableState.sortKey = column.key;
          tableState.sortDir = column.key === "batch" || column.key === "mode" ? "asc" : "desc";
        }
        tableState.page = 1;
        render();
      });
      th.appendChild(button);
      headRow.appendChild(th);
      headerButtons[column.key] = { th: th, indicator: indicator };
    });
    thead.appendChild(headRow);
    table.appendChild(thead);
    var tbody = el("tbody");
    table.appendChild(tbody);
    wrap.appendChild(table);
    root.appendChild(wrap);

    var footer = el("div", "table-footer");
    var countText = el("p", "readout", "");
    countText.setAttribute("aria-live", "polite");
    footer.appendChild(countText);
    var pagination = el("div", "pagination");
    var prevButton = el("button", "btn btn--secondary btn--small", "previous");
    prevButton.type = "button";
    var pageInfo = el("span", "readout", "page 1 of 1");
    var nextButton = el("button", "btn btn--secondary btn--small", "next");
    nextButton.type = "button";
    prevButton.addEventListener("click", function () {
      if (tableState.page > 1) {
        tableState.page -= 1;
        render();
      }
    });
    nextButton.addEventListener("click", function () {
      tableState.page += 1;
      render();
    });
    pagination.appendChild(prevButton);
    pagination.appendChild(pageInfo);
    pagination.appendChild(nextButton);
    footer.appendChild(pagination);
    root.appendChild(footer);

    function columnByKey(key) {
      for (var i = 0; i < columns.length; i += 1) {
        if (columns[i].key === key) {
          return columns[i];
        }
      }
      return columns[0];
    }

    function filteredSorted() {
      var query = tableState.query.trim().toLowerCase();
      var list = rows.filter(function (row) {
        if (!query) {
          return true;
        }
        return columns.some(function (column) {
          return (
            column.text(row).toLowerCase().indexOf(query) !== -1 ||
            column.key.toLowerCase().indexOf(query) !== -1
          );
        });
      });
      var column = columnByKey(tableState.sortKey);
      list.sort(function (a, b) {
        var av = column.sortValue(a);
        var bv = column.sortValue(b);
        if (av === null && bv === null) {
          return 0;
        }
        if (av === null) {
          return 1;
        }
        if (bv === null) {
          return -1;
        }
        var cmp = column.numeric ? av - bv : String(av).localeCompare(String(bv));
        return tableState.sortDir === "asc" ? cmp : -cmp;
      });
      return list;
    }

    function render() {
      var list = filteredSorted();
      var total = list.length;
      var pages = Math.max(1, Math.ceil(total / tableState.pageSize));
      if (tableState.page > pages) {
        tableState.page = pages;
      }
      if (tableState.page < 1) {
        tableState.page = 1;
      }
      var start = (tableState.page - 1) * tableState.pageSize;
      var slice = list.slice(start, start + tableState.pageSize);
      clear(tbody);
      if (!slice.length) {
        var emptyRow = el("tr");
        var emptyCell = el("td", "table-empty");
        emptyCell.colSpan = columns.length;
        emptyCell.appendChild(el(
          "p",
          "state",
          tableState.query ? "no rows match “" + tableState.query + "”" : "no benchmark rows"
        ));
        emptyRow.appendChild(emptyCell);
        tbody.appendChild(emptyRow);
      } else {
        slice.forEach(function (row) {
          var tr = el("tr");
          columns.forEach(function (column, index) {
            var className = column.numeric ? "num" : "mono";
            var cell = el("td", className, column.text(row));
            if (index === 0) {
              cell.className = "num";
            }
            tr.appendChild(cell);
          });
          tbody.appendChild(tr);
        });
      }
      columns.forEach(function (column) {
        var header = headerButtons[column.key];
        var active = tableState.sortKey === column.key;
        header.th.setAttribute(
          "aria-sort",
          active ? (tableState.sortDir === "asc" ? "ascending" : "descending") : "none"
        );
        header.indicator.textContent = active ? (tableState.sortDir === "asc" ? "↑" : "↓") : "↕";
      });
      if (total === 0) {
        countText.textContent = "0 of " + rows.length + " rows";
      } else {
        countText.textContent =
          "showing " +
          (start + 1) +
          "–" +
          (start + slice.length) +
          " of " +
          total +
          " rows" +
          (tableState.query ? " (filtered from " + rows.length + ")" : "");
      }
      pageInfo.textContent = "page " + tableState.page + " of " + pages;
      prevButton.disabled = tableState.page <= 1;
      nextButton.disabled = tableState.page >= pages;
    }

    searchInput.addEventListener("input", function () {
      tableState.query = searchInput.value;
      tableState.page = 1;
      render();
    });
    pageSize.addEventListener("change", function () {
      tableState.pageSize = parseInt(pageSize.value, 10) || 5;
      tableState.page = 1;
      render();
    });
    exportCsv.addEventListener("click", function () {
      var list = filteredSorted();
      var lines = [columns.map(function (column) { return csvCell(column.key); }).join(",")];
      list.forEach(function (row) {
        lines.push(
          columns.map(function (column) {
            return csvCell(column.key === "gpu_utilization_avg_pct" ? utilText(row) : column.text(row));
          }).join(",")
        );
      });
      downloadText(options.csvName || "anynpu-benchmarks.csv", lines.join("\n") + "\n", "text/csv;charset=utf-8");
    });
    exportJson.addEventListener("click", function () {
      downloadText(
        options.jsonName || "anynpu-benchmarks.json",
        JSON.stringify(filteredSorted(), null, 2) + "\n",
        "application/json;charset=utf-8"
      );
    });

    render();
    return root;
  }

  // ---------------------------------------------------------------------------
  // Benchmarks view
  // ---------------------------------------------------------------------------

  function buildScalingSection(t4, results, best, ollama) {
    var section = el("section", "well well--chart");
    var head = el("div", "well-head");
    head.appendChild(el("h2", null, "batched aggregate"));
    var metricLabel = el("label", "inline-control");
    metricLabel.appendChild(el("span", "readout", "chart metric"));
    var metricSelect = el("select");
    metricSelect.setAttribute("aria-label", "chart metric");
    var availableMetrics = Object.keys(CHART_METRICS).filter(function (key) {
      return results.some(function (row) {
        return CHART_METRICS[key].value(row) !== null;
      });
    });
    if (availableMetrics.indexOf("median_tokens_per_s") === -1 && availableMetrics.length) {
      availableMetrics.unshift("median_tokens_per_s");
    }
    availableMetrics.forEach(function (key) {
      var option = el("option", null, CHART_METRICS[key].label);
      option.value = key;
      if (key === "median_tokens_per_s") {
        option.selected = true;
      }
      metricSelect.appendChild(option);
    });
    metricLabel.appendChild(metricSelect);
    head.appendChild(metricLabel);
    section.appendChild(head);

    var aggregateStats = [
      ["aggregate median", best ? fmt(best.median_tokens_per_s) + " tok/s" : "n/a"],
      [
        "gpu utilization",
        best && numOrNull(best.gpu_utilization_avg_pct) !== null
          ? best.gpu_utilization_avg_pct + "% avg / " + best.gpu_utilization_max_pct + "% max"
          : "n/a",
      ],
    ];
    if (ollama && numOrNull(ollama.median_tokens_per_s)) {
      aggregateStats.push([
        "ratio to Ollama single-stream",
        best ? fmt(best.median_tokens_per_s / ollama.median_tokens_per_s, 1) + "×" : "n/a",
      ]);
    } else {
      aggregateStats.push(["rows measured", String(results.length)]);
    }
    section.appendChild(statList(aggregateStats));

    var chartHolder = el("div", "chart-holder");
    function drawChart() {
      clear(chartHolder);
      chartHolder.appendChild(buildMetricChart(results, metricSelect.value));
    }
    metricSelect.addEventListener("change", drawChart);
    drawChart();
    section.appendChild(chartHolder);

    section.appendChild(buildResultsTable(results, {
      csvName: "anynpu-t4-benchmarks.csv",
      jsonName: "anynpu-t4-benchmarks.json",
    }));

    var caveats = Array.isArray(t4.caveats) ? t4.caveats : [];
    if (caveats.length) {
      var details = el("details", "method-notes");
      details.appendChild(el("summary", null, "method notes and caveats"));
      var list = el("ul");
      caveats.forEach(function (note) {
        list.appendChild(el("li", null, note));
      });
      details.appendChild(list);
      section.appendChild(details);
    }
    return section;
  }

  function buildLiveBenchRunner() {
    var section = el("section", "well");
    var head = el("div", "well-head");
    head.appendChild(el("h2", null, "live benchmark"));
    head.appendChild(el("p", "readout", "runs on this machine · real measurements"));
    section.appendChild(head);
    section.appendChild(el(
      "p",
      "note",
      "Measure this machine's local model with the AnyNPU engine. Live runs are separate from the committed benchmark files and are not saved to disk."
    ));

    var form = el("form", "form");
    form.id = "bench-form";
    form.noValidate = true;

    var modelInput = el("input");
    modelInput.id = "bench-model";
    modelInput.type = "text";
    modelInput.placeholder = "/path/to/SmolLM-135M";
    modelInput.setAttribute("list", "recent-models");
    modelInput.autocomplete = "off";
    modelInput.spellcheck = false;
    modelInput.required = true;
    var modelField = field("model directory", modelInput);
    modelField.className = "field field--wide";
    form.appendChild(modelField);

    var grid = el("div", "field-grid");

    var promptInput = el("input");
    promptInput.id = "bench-prompt";
    promptInput.type = "text";
    promptInput.value = "Hello";
    promptInput.required = true;
    grid.appendChild(field("prompt", promptInput));

    var batchesInput = el("input");
    batchesInput.id = "bench-batches";
    batchesInput.type = "text";
    batchesInput.value = "1";
    batchesInput.placeholder = "1, 8, 32";
    batchesInput.inputMode = "text";
    grid.appendChild(field("batch sizes", batchesInput));

    var maxTokensInput = el("input");
    maxTokensInput.id = "bench-max-tokens";
    maxTokensInput.type = "number";
    maxTokensInput.min = "1";
    maxTokensInput.max = "128";
    maxTokensInput.step = "1";
    maxTokensInput.value = "16";
    grid.appendChild(field("max tokens", maxTokensInput));

    var runsInput = el("input");
    runsInput.id = "bench-runs";
    runsInput.type = "number";
    runsInput.min = "1";
    runsInput.max = "5";
    runsInput.step = "1";
    runsInput.value = "2";
    grid.appendChild(field("runs", runsInput));

    var backendSelect = el("select");
    backendSelect.id = "bench-backend";
    [["auto", "auto"], ["torch", "torch"], ["rust", "rust"]].forEach(function (pair) {
      var option = el("option", null, pair[1]);
      option.value = pair[0];
      backendSelect.appendChild(option);
    });
    grid.appendChild(field("backend", backendSelect));
    form.appendChild(grid);

    var actions = el("div", "form-actions");
    var runButton = el("button", "btn btn--primary", "run live benchmark");
    runButton.type = "submit";
    var status = el("span", "readout");
    status.setAttribute("role", "status");
    actions.appendChild(runButton);
    actions.appendChild(status);
    form.appendChild(actions);
    section.appendChild(form);

    var resultsHolder = el("div", "live-results");
    resultsHolder.setAttribute("aria-live", "polite");
    section.appendChild(resultsHolder);

    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      var model = modelInput.value.trim();
      var prompt = promptInput.value.trim();
      var batches = batchesInput.value.trim();
      var maxTokens = parseInt(maxTokensInput.value, 10);
      var runs = parseInt(runsInput.value, 10);
      if (!model) {
        status.textContent = "enter a model directory";
        modelInput.focus();
        return;
      }
      if (!prompt) {
        status.textContent = "enter a prompt";
        promptInput.focus();
        return;
      }
      if (!batches) {
        status.textContent = "enter at least one batch size";
        batchesInput.focus();
        return;
      }
      if (!isFinite(maxTokens) || maxTokens < 1 || maxTokens > 128) {
        status.textContent = "max tokens must be 1 to 128";
        maxTokensInput.focus();
        return;
      }
      if (!isFinite(runs) || runs < 1 || runs > 5) {
        status.textContent = "runs must be 1 to 5";
        runsInput.focus();
        return;
      }
      runButton.disabled = true;
      status.textContent = "running live benchmark…";
      renderState(resultsHolder, "loading", "measuring…");
      try {
        var data = await fetchJson("/api/bench", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: model,
            prompt: prompt,
            batch_sizes: batches,
            max_tokens: maxTokens,
            runs: runs,
            warmup: 1,
            backend: backendSelect.value,
          }),
        });
        rememberModel(model);
        renderLiveBenchResults(resultsHolder, data);
        status.textContent = "measured " + (data.results ? data.results.length : 0) + " batch size(s)";
      } catch (error) {
        renderState(resultsHolder, "error", error.message || "Live benchmark failed.");
        status.textContent = "live benchmark failed";
      } finally {
        runButton.disabled = false;
      }
    });

    return section;
  }

  function renderLiveBenchResults(holder, data) {
    clear(holder);
    var rows = Array.isArray(data.results) ? data.results : [];
    var panel = el("div", "live-result-panel");
    var summary = el("div", "well-head");
    summary.appendChild(el("h3", null, "live result"));
    summary.appendChild(el("p", "readout", "backend " + (data.backend || "unknown") + " · mode " + (data.mode || "n/a")));
    panel.appendChild(summary);
    panel.appendChild(chipRow([
      "prompt tokens " + (data.prompt_tokens === undefined ? "n/a" : data.prompt_tokens),
      "max tokens " + (data.max_tokens === undefined ? "n/a" : data.max_tokens),
      "runs " + (data.runs === undefined ? "n/a" : data.runs),
      data.warmup !== undefined ? "warmup " + data.warmup : null,
    ]));
    if (data.note) {
      panel.appendChild(el("p", "note", data.note));
    }
    if (!rows.length) {
      panel.appendChild(el("p", "state", "The benchmark returned no rows."));
      holder.appendChild(panel);
      return;
    }
    var wrap = el("div", "table-wrap");
    var table = el("table");
    var headRow = el("tr");
    ["batch", "median tok/s", "best tok/s", "decode ms", "gpu util", "vram mib", "mode"].forEach(function (name) {
      var th = el("th", null, name);
      th.setAttribute("scope", "col");
      headRow.appendChild(th);
    });
    table.appendChild(el("thead")).appendChild(headRow);
    var tbody = el("tbody");
    rows.forEach(function (row) {
      var tr = el("tr");
      tr.appendChild(el("td", "num", row.batch));
      tr.appendChild(el("td", "num", fmt(row.median_tokens_per_s)));
      tr.appendChild(el("td", "num", fmt(row.best_tokens_per_s)));
      tr.appendChild(el("td", "num", row.median_decode_ms === undefined || row.median_decode_ms === null ? "n/a" : fmt(row.median_decode_ms, 2)));
      tr.appendChild(el("td", "num", utilText(row)));
      var vram = numOrNull(row.gpu_memory_max_mib);
      tr.appendChild(el("td", "num", vram === null ? "n/a" : fmt(vram, 0)));
      tr.appendChild(el("td", "mono", row.mode || "n/a"));
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    panel.appendChild(wrap);
    panel.appendChild(el("p", "source", "live measurement on this machine; not written to benchmarks JSON"));
    holder.appendChild(panel);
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
      body.appendChild(buildLiveBenchRunner());
      return;
    }

    if (t4) {
      var sourceLine = $("#benchmarks-source");
      var hardware = t4.environment && t4.environment.hardware ? t4.environment.hardware : "Tesla T4";
      if (sourceLine) {
        sourceLine.textContent =
          "source: benchmarks/smollm-135m-t4-colab.json (" +
          (t4.date || "undated") +
          ", " +
          hardware +
          ")";
      }
      var anynpu = t4.anynpu_torch || {};
      var results = Array.isArray(anynpu.results) ? anynpu.results : [];
      var single = anynpu.single || null;
      var best = anynpu.best || null;
      var ollama = t4.ollama && t4.ollama.summary ? t4.ollama.summary : null;
      var ratio = null;

      if (single && ollama && numOrNull(ollama.median_tokens_per_s)) {
        ratio = single.median_tokens_per_s / ollama.median_tokens_per_s;
        var overview = el("section", "well");
        var head = el("div", "well-head");
        head.appendChild(el("h2", null, "top-line results"));
        head.appendChild(el("p", "readout", hardware + " · smollm 135m · greedy decode"));
        overview.appendChild(head);
        overview.appendChild(statList([
          ["single-stream vs ollama", fmt(ratio) + "× faster"],
          ["single-stream median", fmt(single.median_tokens_per_s) + " tok/s"],
          [
            "peak batched median",
            best ? fmt(best.median_tokens_per_s) + " tok/s" : "n/a",
          ],
        ]));
        overview.appendChild(el(
          "p",
          "note",
          "Single-stream AnyNPU uses int8 group-64 weight-only quantization, which is higher precision than Ollama's default Q4_0 runtime. Batched numbers use the fp16 batched path on the same T4."
        ));
        body.appendChild(overview);

        var lead = $("#benchmarks-lead");
        if (lead) {
          lead.textContent =
            "AnyNPU Torch is " +
            fmt(ratio) +
            "× faster than Ollama single-stream on the same " +
            hardware +
            " and scales to " +
            (best ? fmt(best.median_tokens_per_s) : fmt(single.median_tokens_per_s)) +
            " tokens per second batched.";
        }
      }

      if (single && ollama) {
        var maxValue = Math.max(single.median_tokens_per_s, ollama.median_tokens_per_s);
        var comparison = el("section", "well well--chart");
        var compareHead = el("div", "well-head");
        compareHead.appendChild(el("h2", null, "single-stream decode"));
        compareHead.appendChild(el("p", "readout", "batch 1, 32 tokens, prompt Hello"));
        comparison.appendChild(compareHead);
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

      if (best && results.length) {
        body.appendChild(buildScalingSection(t4, results, best, ollama));
      }
    }

    if (m1) {
      var summary = m1.summary || {};
      var cpu = el("section", "well");
      var cpuHead = el("div", "well-head");
      cpuHead.appendChild(el("h2", null, "cpu comparison"));
      cpuHead.appendChild(el(
        "p",
        "readout",
        (m1.environment && m1.environment.hardware ? m1.environment.hardware : "Apple M1") +
          ", " +
          fmtPct(summary.paired_improvement_percent || 0) +
          " paired median gain"
      ));
      cpu.appendChild(cpuHead);
      var anyValue = numOrNull(summary.aggregate_mean_anynpu_tok_s);
      var ollamaValue = numOrNull(summary.aggregate_mean_ollama_tok_s);
      if (anyValue !== null && ollamaValue !== null) {
        var maxCpu = Math.max(anyValue, ollamaValue);
        var cpuBars = el("div", "bars");
        cpuBars.appendChild(barRow(
          "AnyNPU Q4 block-64 aggregate mean",
          fmt(anyValue, 1) + " tok/s",
          anyValue / maxCpu,
          true
        ));
        cpuBars.appendChild(barRow(
          "Ollama Q4_0 aggregate mean",
          fmt(ollamaValue, 1) + " tok/s",
          ollamaValue / maxCpu,
          false
        ));
        cpu.appendChild(cpuBars);
      }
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
        var th = el("th", null, name);
        th.setAttribute("scope", "col");
        cpuHeadRow.appendChild(th);
      });
      cpuTable.appendChild(el("thead")).appendChild(cpuHeadRow);
      cpuTable.appendChild(cpuBody);
      cpuWrap.appendChild(cpuTable);
      cpu.appendChild(cpuWrap);
      cpu.appendChild(el("p", "source", "source: benchmarks/smollm-135m-m1-cpu.json"));
      body.appendChild(cpu);
    }

    body.appendChild(buildLiveBenchRunner());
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

  // ---------------------------------------------------------------------------
  // Model memory (recent model directories)
  // ---------------------------------------------------------------------------

  function loadRecentModels() {
    var raw = readStorage(STORAGE.models, []);
    state.recentModels = Array.isArray(raw)
      ? raw.filter(function (item) { return typeof item === "string" && item.trim(); }).slice(0, MODEL_LIMIT)
      : [];
    refreshModelOptions();
  }

  function modelSuggestions() {
    var list = [];
    var add = function (value) {
      if (value && list.indexOf(value) === -1) {
        list.push(value);
      }
    };
    if (state.overview && state.overview.default_model) {
      add(String(state.overview.default_model));
    }
    state.recentModels.forEach(add);
    return list;
  }

  function refreshModelOptions() {
    var datalist = $("#recent-models");
    if (datalist) {
      clear(datalist);
      modelSuggestions().forEach(function (model) {
        var option = el("option");
        option.value = model;
        datalist.appendChild(option);
      });
    }
  }

  function rememberModel(path) {
    var value = String(path || "").trim();
    if (!value) {
      return;
    }
    state.recentModels = [value]
      .concat(state.recentModels.filter(function (item) { return item !== value; }))
      .slice(0, MODEL_LIMIT);
    writeStorage(STORAGE.models, state.recentModels);
    refreshModelOptions();
  }

  // ---------------------------------------------------------------------------
  // Generate view: model combobox, composer, history
  // ---------------------------------------------------------------------------

  function setupModelPicker() {
    var input = $("#model");
    var toggle = $("#model-toggle");
    var listbox = $("#model-listbox");
    if (!input || !toggle || !listbox) {
      return;
    }
    var activeIndex = -1;
    var currentOptions = [];
    var open = false;

    function choose(index) {
      var value = currentOptions[index];
      if (value === undefined) {
        return;
      }
      input.value = value;
      rememberModel(value);
      close();
      input.focus();
    }

    function renderOptions(filterText) {
      activeIndex = -1;
      input.removeAttribute("aria-activedescendant");
      clear(listbox);
      var suggestions = modelSuggestions();
      var query = (filterText || "").trim().toLowerCase();
      currentOptions = query
        ? suggestions.filter(function (item) { return item.toLowerCase().indexOf(query) !== -1; })
        : suggestions;
      if (!currentOptions.length) {
        var empty = el("li", "listbox-empty", suggestions.length ? "no matching model directories" : "no recent model directories yet");
        empty.setAttribute("role", "presentation");
        listbox.appendChild(empty);
        return;
      }
      currentOptions.forEach(function (value, index) {
        var option = el("li", "listbox-option");
        option.id = "model-option-" + index;
        option.setAttribute("role", "option");
        option.setAttribute("aria-selected", "false");
        option.textContent = value;
        option.addEventListener("mousedown", function (event) {
          event.preventDefault();
          choose(index);
        });
        listbox.appendChild(option);
      });
    }

    function setActive(index) {
      if (!currentOptions.length) {
        activeIndex = -1;
        input.removeAttribute("aria-activedescendant");
        return;
      }
      activeIndex = (index + currentOptions.length) % currentOptions.length;
      var options = listbox.querySelectorAll('[role="option"]');
      options.forEach(function (node, optionIndex) {
        var selected = optionIndex === activeIndex;
        node.setAttribute("aria-selected", selected ? "true" : "false");
        if (selected) {
          node.scrollIntoView({ block: "nearest" });
        }
      });
      var active = document.getElementById("model-option-" + activeIndex);
      if (active) {
        input.setAttribute("aria-activedescendant", active.id);
      }
    }

    function openList(filterText) {
      renderOptions(filterText);
      open = true;
      listbox.removeAttribute("hidden");
      input.setAttribute("aria-expanded", "true");
      toggle.setAttribute("aria-expanded", "true");
    }

    function close() {
      open = false;
      activeIndex = -1;
      listbox.setAttribute("hidden", "");
      input.setAttribute("aria-expanded", "false");
      toggle.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
    }

    input.addEventListener("focus", function () {
      openList("");
    });
    input.addEventListener("click", function () {
      if (!open) {
        openList("");
      }
    });
    input.addEventListener("input", function () {
      openList(input.value);
    });
    input.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        if (!open) {
          openList("");
        } else {
          setActive(activeIndex + 1);
        }
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        if (!open) {
          openList("");
        } else {
          setActive(activeIndex - 1);
        }
      } else if (event.key === "Enter") {
        if (open && activeIndex >= 0 && currentOptions[activeIndex] !== undefined) {
          event.preventDefault();
          choose(activeIndex);
        } else if (open) {
          close();
        }
      } else if (event.key === "Escape") {
        if (open) {
          event.preventDefault();
          close();
        }
      } else if (event.key === "Tab") {
        close();
      }
    });
    toggle.addEventListener("click", function () {
      if (open) {
        close();
      } else {
        input.focus();
        openList("");
      }
    });
    document.addEventListener("mousedown", function (event) {
      var wrap = $("#model-combobox");
      if (open && wrap && !wrap.contains(event.target)) {
        close();
      }
    });
  }

  function updatePromptComposer() {
    var promptInput = $("#prompt");
    var button = $("#generate-button");
    var counter = $("#prompt-count");
    if (!promptInput || !button) {
      return;
    }
    var value = promptInput.value;
    if (counter) {
      counter.textContent = value.length + " / 4000";
    }
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(280, Math.max(112, promptInput.scrollHeight)) + "px";
    button.disabled = state.running || !value.trim();
  }

  function renderGeneration(output, data) {
    clear(output);
    var metaItems = [
      "backend " + (data.backend || "torch"),
      (data.generated_tokens || 0) + " tokens",
    ];
    if (data.decode_ms !== undefined && data.decode_ms !== null) {
      metaItems.push("decode " + fmt(data.decode_ms, 1) + " ms");
    }
    var speed = tokensPerSecond(data);
    if (speed !== null) {
      metaItems.push(fmt(speed, 2) + " tok/s");
    }
    if (data.prefill_ms) {
      metaItems.push("prefill " + fmt(data.prefill_ms, 1) + " ms");
    }
    if (data.decode_mode) {
      metaItems.push(String(data.decode_mode));
    }
    if (data.quantization) {
      metaItems.push(String(data.quantization));
    }
    if (data.finish_reason) {
      metaItems.push("finish " + data.finish_reason);
    }
    output.appendChild(chipRow(metaItems));

    var text = data.text;
    if (!text && Array.isArray(data.tokens)) {
      text = data.tokens.join(" ");
    }
    var textValue = text || "(empty response)";
    output.appendChild(el("p", "output-text", textValue));

    var actions = el("div", "form-actions");
    var copyButton = el("button", "btn btn--secondary btn--small", "copy");
    copyButton.type = "button";
    copyButton.addEventListener("click", function () {
      copyWithFeedback(copyButton, textValue);
    });
    var downloadButton = el("button", "btn btn--secondary btn--small", "download .txt");
    downloadButton.type = "button";
    downloadButton.addEventListener("click", function () {
      downloadText("anynpu-output-" + Date.now() + ".txt", textValue, "text/plain;charset=utf-8");
    });
    actions.appendChild(copyButton);
    actions.appendChild(downloadButton);
    output.appendChild(actions);
  }

  function loadHistory() {
    var raw = readStorage(STORAGE.history, []);
    state.history = Array.isArray(raw)
      ? raw.filter(function (item) {
          return item && typeof item === "object" && typeof item.text === "string";
        }).slice(0, HISTORY_LIMIT)
      : [];
  }

  function saveHistory() {
    if (!writeStorage(STORAGE.history, state.history)) {
      state.history = state.history.slice(0, Math.max(1, Math.ceil(state.history.length / 2)));
      writeStorage(STORAGE.history, state.history);
    }
  }

  function renderHistory() {
    var list = $("#history-list");
    var clearButton = $("#history-clear");
    if (!list) {
      return;
    }
    clear(list);
    if (clearButton) {
      clearButton.disabled = !state.history.length;
    }
    if (!state.history.length) {
      list.appendChild(el(
        "p",
        "state",
        "No generations yet. Completed runs are listed here and stay in this browser."
      ));
      return;
    }
    state.history.forEach(function (entry) {
      var item = el("article", "history-item");
      var openButton = el("button", "history-open");
      openButton.type = "button";
      var promptText = entry.prompt || "(no prompt)";
      if (promptText.length > 96) {
        promptText = promptText.slice(0, 95) + "…";
      }
      openButton.appendChild(el("span", "history-prompt", promptText));
      var speed = tokensPerSecond(entry);
      var metaParts = [
        timeLabel(entry.ts),
        entry.backend || "torch",
        (entry.generated_tokens || 0) + " tokens",
      ];
      if (speed !== null) {
        metaParts.push(fmt(speed, 1) + " tok/s");
      }
      openButton.appendChild(el("span", "readout", metaParts.join(" · ")));
      openButton.addEventListener("click", function () {
        var modelInput = $("#model");
        var promptInput = $("#prompt");
        var backendInput = $("#backend");
        var maxInput = $("#max-tokens");
        var penaltyInput = $("#repeat-penalty");
        if (modelInput && entry.model) {
          modelInput.value = entry.model;
        }
        if (promptInput) {
          promptInput.value = entry.prompt || "";
        }
        if (backendInput && entry.requested_backend) {
          backendInput.value = entry.requested_backend;
        }
        if (maxInput && entry.max_tokens) {
          maxInput.value = String(entry.max_tokens);
        }
        if (penaltyInput && entry.repeat_penalty !== undefined && entry.repeat_penalty !== null) {
          penaltyInput.value = String(entry.repeat_penalty);
        }
        updatePromptComposer();
        state.generated = entry;
        renderGeneration($("#generate-output"), entry);
        var status = $("#generate-status");
        if (status) {
          status.textContent = "restored from history";
        }
        var output = $("#generate-output");
        if (output && output.scrollIntoView) {
          output.scrollIntoView({ block: "nearest", behavior: "smooth" });
        }
      });
      item.appendChild(openButton);
      var removeButton = el("button", "btn btn--secondary btn--small", "remove");
      removeButton.type = "button";
      removeButton.setAttribute("aria-label", "remove history entry: " + promptText);
      removeButton.addEventListener("click", function () {
        state.history = state.history.filter(function (candidate) {
          return candidate.id !== entry.id;
        });
        saveHistory();
        renderHistory();
      });
      item.appendChild(removeButton);
      list.appendChild(item);
    });
  }

  function setupHistory() {
    var clearButton = $("#history-clear");
    if (!clearButton) {
      return;
    }
    clearButton.addEventListener("click", function () {
      state.history = [];
      saveHistory();
      renderHistory();
    });
    renderHistory();
  }

  function setupGenerate() {
    var form = $("#generate-form");
    var button = $("#generate-button");
    var status = $("#generate-status");
    var output = $("#generate-output");
    var promptInput = $("#prompt");
    if (!form || !button || !status || !output || !promptInput) {
      return;
    }
    promptInput.addEventListener("input", updatePromptComposer);
    promptInput.addEventListener("keydown", function (event) {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        if (!button.disabled) {
          button.click();
        }
      }
    });
    updatePromptComposer();

    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      if (state.running) {
        return;
      }
      var modelInput = $("#model");
      var maxInput = $("#max-tokens");
      var penaltyInput = $("#repeat-penalty");
      var backendInput = $("#backend");
      var model = modelInput ? modelInput.value.trim() : "";
      var prompt = promptInput.value.trim();
      var maxTokens = maxInput ? parseInt(maxInput.value, 10) : 32;
      var penalty = penaltyInput ? parseFloat(penaltyInput.value) : 1.0;
      var backend = backendInput ? backendInput.value : "auto";
      if (!model) {
        status.textContent = "enter a model directory";
        if (modelInput) {
          modelInput.focus();
        }
        return;
      }
      if (!prompt) {
        status.textContent = "enter a prompt";
        promptInput.focus();
        return;
      }
      if (!isFinite(maxTokens) || maxTokens < 1 || maxTokens > 256) {
        status.textContent = "max tokens must be 1 to 256";
        if (maxInput) {
          maxInput.focus();
        }
        return;
      }
      if (!isFinite(penalty) || penalty < 0.5 || penalty > 3.0) {
        status.textContent = "repeat penalty must be 0.5 to 3.0";
        if (penaltyInput) {
          penaltyInput.focus();
        }
        return;
      }
      state.running = true;
      button.disabled = true;
      var startedAt = performance.now();
      function tick() {
        var elapsed = (performance.now() - startedAt) / 1000;
        status.textContent = "generating… " + elapsed.toFixed(1) + "s";
      }
      tick();
      var timer = window.setInterval(tick, 150);
      renderState(output, "loading", "running model…");
      try {
        var data = await fetchJson("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: model,
            backend: backend,
            prompt: prompt,
            max_tokens: maxTokens,
            repeat_penalty: penalty,
          }),
        });
        var elapsedSeconds = (performance.now() - startedAt) / 1000;
        rememberModel(model);
        state.generated = data;
        renderGeneration(output, data);
        var speed = tokensPerSecond(data);
        status.textContent =
          "generated " +
          (data.generated_tokens || 0) +
          " tokens in " +
          elapsedSeconds.toFixed(2) +
          "s" +
          (speed !== null ? " · " + fmt(speed, 2) + " tok/s" : "");
        var entry = {
          id: String(Date.now()) + "-" + Math.random().toString(36).slice(2, 8),
          ts: Date.now(),
          model: model,
          prompt: prompt,
          requested_backend: backend,
          max_tokens: maxTokens,
          repeat_penalty: penalty,
          backend: data.backend,
          text: data.text || (Array.isArray(data.tokens) ? data.tokens.join(" ") : ""),
          tokens: Array.isArray(data.tokens) ? data.tokens : undefined,
          generated_tokens: data.generated_tokens || 0,
          decode_ms: data.decode_ms,
          prefill_ms: data.prefill_ms,
          decode_mode: data.decode_mode,
          quantization: data.quantization,
          finish_reason: data.finish_reason,
        };
        state.history = [entry].concat(state.history).slice(0, HISTORY_LIMIT);
        saveHistory();
        renderHistory();
      } catch (error) {
        renderState(output, "error", error.message || "Generation failed.");
        status.textContent = "generation failed";
      } finally {
        window.clearInterval(timer);
        state.running = false;
        updatePromptComposer();
      }
    });
  }

  // ---------------------------------------------------------------------------
  // System view
  // ---------------------------------------------------------------------------

  function statusPill(available) {
    return el("span", "status-pill " + (available ? "status-pill--ok" : "status-pill--off"), available ? "available" : "unavailable");
  }

  function factList(items) {
    var dl = el("dl", "facts");
    items.forEach(function (item) {
      if (item[1] === undefined || item[1] === null || item[1] === "") {
        return;
      }
      dl.appendChild(el("dt", null, item[0]));
      dl.appendChild(el("dd", null, item[1]));
    });
    return dl;
  }

  function renderSystem(data) {
    var body = $("#system-body");
    clear(body);

    var overview = el("section", "well");
    var overviewHead = el("div", "well-head");
    overviewHead.appendChild(el("h2", null, "this process"));
    overviewHead.appendChild(el("p", "readout", "anynpu " + (data.version || "unknown")));
    overview.appendChild(overviewHead);
    var web = data.web || {};
    overview.appendChild(factList([
      ["anynpu version", data.version || "unknown"],
      ["python", data.python || "unknown"],
      ["platform", data.platform || "unknown"],
      ["machine", data.machine || "unknown"],
      ["default model", data.default_model || "not set"],
      ["benchmarks directory", data.benchmarks_dir || "not found"],
      ["source mode", web.frozen ? "bundled desktop app" : "repository / installed package"],
      [
        "cached engines",
        web.cached_engines === undefined
          ? "n/a"
          : web.cached_engines + " / " + (web.max_cached_engines || "n/a"),
      ],
    ]));
    body.appendChild(overview);

    var cards = el("div", "card-grid");

    var torchInfo = data.torch_backend || {};
    var torchCard = el("section", "well");
    var torchHead = el("div", "well-head");
    torchHead.appendChild(el("h2", null, "torch backend"));
    torchHead.appendChild(statusPill(!!torchInfo.available));
    torchCard.appendChild(torchHead);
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
      torchCard.appendChild(el("p", "note", torchParts.join(", ")));
      var torchRows = [
        ["cuda", torchInfo.cuda_available ? "available" : "not available"],
        ["mps", torchInfo.mps_available ? "available" : "not available"],
      ];
      torchCard.appendChild(factList(torchRows));
      if (torchInfo.features) {
        var torchFeatures = el("ul", "feature-list");
        Object.keys(torchInfo.features).sort().forEach(function (name) {
          torchFeatures.appendChild(el("li", null, name + ": " + torchInfo.features[name]));
        });
        torchCard.appendChild(torchFeatures);
      }
    } else {
      torchCard.appendChild(el("p", "state", "unavailable: " + (torchInfo.error || "not installed")));
      torchCard.appendChild(el("p", "source", 'Install with: pip install "anynpu[hf]"'));
    }
    cards.appendChild(torchCard);

    var llm = data.llm || {};
    var rustCard = el("section", "well");
    var rustHead = el("div", "well-head");
    rustHead.appendChild(el("h2", null, "rust llm runtime"));
    rustHead.appendChild(statusPill(!!llm.available));
    rustCard.appendChild(rustHead);
    if (llm.available) {
      rustCard.appendChild(factList([
        ["native library", llm.native_library || "loaded"],
        ["abi version", llm.abi_version === undefined ? "n/a" : String(llm.abi_version)],
        ["architectures", llm.supported_architectures ? llm.supported_architectures.join(", ") : "n/a"],
      ]));
      if (llm.features) {
        var features = el("ul", "feature-list");
        Object.keys(llm.features).sort().forEach(function (name) {
          features.appendChild(el("li", null, name + ": " + llm.features[name]));
        });
        rustCard.appendChild(features);
      }
    } else {
      rustCard.appendChild(el("p", "state", "unavailable: " + (llm.error || "not built")));
      if (llm.build) {
        rustCard.appendChild(el("p", "source", "build: " + llm.build));
      }
    }
    cards.appendChild(rustCard);
    body.appendChild(cards);

    var api = el("section", "well");
    api.appendChild(el("h2", null, "http api"));
    var apiWrap = el("div", "table-wrap");
    var apiTable = el("table");
    var apiHeadRow = el("tr");
    ["method", "endpoint", "purpose"].forEach(function (name) {
      var th = el("th", null, name);
      th.setAttribute("scope", "col");
      apiHeadRow.appendChild(th);
    });
    apiTable.appendChild(el("thead")).appendChild(apiHeadRow);
    var apiBody = el("tbody");
    [
      ["GET", "/api/overview", "system and backend snapshot"],
      ["GET", "/api/benchmarks", "committed benchmark JSON files, or an empty-state note"],
      ["POST", "/api/generate", "generate from a local model directory"],
      ["POST", "/api/bench", "run a live benchmark on this machine"],
    ].forEach(function (row) {
      var tr = el("tr");
      tr.appendChild(el("td", "mono", row[0]));
      tr.appendChild(el("td", "mono", row[1]));
      tr.appendChild(el("td", null, row[2]));
      apiBody.appendChild(tr);
    });
    apiTable.appendChild(apiBody);
    apiWrap.appendChild(apiTable);
    api.appendChild(apiWrap);
    api.appendChild(el(
      "p",
      "source",
      "Loopback only by default and no authentication. Requests are validated and serialised; generation bodies are capped at 1 MiB. Do not expose the server on a network you do not trust."
    ));
    body.appendChild(api);

    var actions = el("div", "form-actions");
    var refresh = el("button", "btn btn--secondary", "refresh");
    refresh.type = "button";
    refresh.addEventListener("click", function () { loadSystem(); });
    var copyDiag = el("button", "btn btn--secondary", "copy diagnostics");
    copyDiag.type = "button";
    copyDiag.addEventListener("click", function () {
      copyWithFeedback(copyDiag, JSON.stringify(data, null, 2));
    });
    var downloadDiag = el("button", "btn btn--secondary", "download diagnostics");
    downloadDiag.type = "button";
    downloadDiag.addEventListener("click", function () {
      downloadText("anynpu-diagnostics.json", JSON.stringify(data, null, 2) + "\n", "application/json;charset=utf-8");
    });
    actions.appendChild(refresh);
    actions.appendChild(copyDiag);
    actions.appendChild(downloadDiag);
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
      state.overview = data;
      renderSystem(data);
    } catch (error) {
      renderState(body, "error", error.message || "Could not load system status.", "retry", loadSystem);
    }
  }

  function setServerBadge(ok, text) {
    var badge = $("#server-badge");
    var label = $("#server-badge-text");
    if (label) {
      label.textContent = text;
    }
    if (badge) {
      badge.classList.toggle("live-badge--ok", ok);
      badge.classList.toggle("live-badge--off", !ok);
    }
  }

  async function primeOverview() {
    try {
      var data = await fetchJson("/api/overview");
      state.overview = data;
      setServerBadge(true, "local · v" + (data.version || "unknown"));
      ["#model", "#bench-model"].forEach(function (selector) {
        var input = $(selector);
        if (input && !input.value && data.default_model) {
          input.value = data.default_model;
        }
      });
      var promptInput = $("#prompt");
      if (promptInput && !promptInput.value) {
        updatePromptComposer();
      }
      refreshModelOptions();
    } catch (error) {
      setServerBadge(false, "offline");
    }
  }

  // ---------------------------------------------------------------------------
  // Routing and init
  // ---------------------------------------------------------------------------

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
          window.location.hash = next.getAttribute("data-view");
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
    loadRecentModels();
    loadHistory();
    setupRouting();
    setupModelPicker();
    setupGenerate();
    setupHistory();
    primeOverview();
    loadBenchmarks();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
