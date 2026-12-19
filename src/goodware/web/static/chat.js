/* Goodware chat page. Vanilla JS, no dependencies.
 *
 * Safety rule for this file: text from users, files, tools and the AI model is only ever
 * inserted with textContent / createTextNode. Nothing is assigned to innerHTML.
 */
(function () {
  "use strict";

  var thread = document.getElementById("thread");
  var form = document.getElementById("composer");
  var textarea = document.getElementById("message");
  var chipsBox = document.getElementById("chips");
  var sendBtn = document.getElementById("send");
  var fileInput = document.getElementById("file-input");
  var composerError = document.getElementById("composer-error");
  var charCount = document.getElementById("char-count");
  var fileList = document.getElementById("file-list");
  var maxChars = parseInt(textarea.getAttribute("maxlength"), 10) || 8000;

  var attachments = []; // {file_id, filename, rows, has_label, record_ref?}
  var busy = false;

  // --- small DOM helpers -------------------------------------------------------------

  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        var value = attrs[key];
        if (value === undefined || value === null || value === false) return;
        if (key === "text") node.textContent = String(value);
        else if (key === "class") node.className = value;
        else node.setAttribute(key, value === true ? "" : String(value));
      });
    }
    for (var i = 2; i < arguments.length; i++) append(node, arguments[i]);
    return node;
  }

  function append(parent, child) {
    if (child === undefined || child === null || child === false) return;
    if (Array.isArray(child)) { child.forEach(function (c) { append(parent, c); }); return; }
    parent.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }

  function readJSON(id) {
    var node = document.getElementById(id);
    if (!node) return null;
    try { return JSON.parse(node.textContent || "null"); } catch (e) { return null; }
  }

  function pct(x) {
    return typeof x === "number" ? (x * 100).toFixed(2) + "%" : "—";
  }

  function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }

  function scrollToBottom() {
    window.requestAnimationFrame(function () {
      var last = thread.lastElementChild;
      if (last) last.scrollIntoView({ block: "end", behavior: "smooth" });
    });
  }

  // --- API -----------------------------------------------------------------------------

  function api(path, options) {
    options = options || {};
    var init = { method: options.method || "GET", credentials: "same-origin", headers: { Accept: "application/json" } };
    if (options.json !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(options.json);
    } else if (options.body) {
      init.body = options.body;
    }
    return fetch(path, init).then(function (res) {
      return res.text().then(function (raw) {
        var data = null;
        try { data = raw ? JSON.parse(raw) : null; } catch (e) { data = null; }
        if (!res.ok) {
          var msg = data && data.error && data.error.message;
          if (res.status === 401) msg = "Your access has expired. Reload the page and enter the access key again.";
          var err = new Error(msg || "The server answered with status " + res.status + ".");
          err.status = res.status;
          err.data = data;
          throw err;
        }
        return data;
      });
    }, function () {
      throw new Error("The server could not be reached. Check your connection and try again.");
    });
  }

  // --- minimal safe markdown -------------------------------------------------------------

  var INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)/g;

  function inline(text) {
    var frag = document.createDocumentFragment();
    var last = 0;
    text.replace(INLINE, function (match, code, bold, offset) {
      if (offset > last) frag.appendChild(document.createTextNode(text.slice(last, offset)));
      if (code) frag.appendChild(el("code", { text: code.slice(1, -1) }));
      else frag.appendChild(el("strong", { text: bold.slice(2, -2) }));
      last = offset + match.length;
      return match;
    });
    if (last < text.length) frag.appendChild(document.createTextNode(text.slice(last)));
    return frag;
  }

  function splitRow(line) {
    var s = line.trim();
    if (s.charAt(0) === "|") s = s.slice(1);
    if (s.charAt(s.length - 1) === "|") s = s.slice(0, -1);
    return s.split("|").map(function (c) { return c.trim(); });
  }

  var RE_FENCE = /^\s*```/;
  var RE_HEAD = /^\s*(#{1,6})\s+(.*)$/;
  var RE_UL = /^\s*[-*+]\s+(.*)$/;
  var RE_OL = /^\s*\d+[.)]\s+(.*)$/;
  var RE_TABLE_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

  function isBlockStart(lines, i) {
    var line = lines[i];
    return RE_FENCE.test(line) || RE_HEAD.test(line) || RE_UL.test(line) || RE_OL.test(line) ||
      (line.trim().charAt(0) === "|" && i + 1 < lines.length && RE_TABLE_SEP.test(lines[i + 1]));
  }

  function markdown(src) {
    var frag = document.createDocumentFragment();
    var lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
    var i = 0;
    while (i < lines.length) {
      var line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (RE_FENCE.test(line)) {
        var code = [];
        i++;
        while (i < lines.length && !RE_FENCE.test(lines[i])) { code.push(lines[i]); i++; }
        i++;
        frag.appendChild(el("pre", null, el("code", { text: code.join("\n") })));
        continue;
      }
      var head = RE_HEAD.exec(line);
      if (head) {
        frag.appendChild(el(head[1].length <= 2 ? "h3" : "h4", null, inline(head[2])));
        i++;
        continue;
      }
      if (line.trim().charAt(0) === "|" && i + 1 < lines.length && RE_TABLE_SEP.test(lines[i + 1])) {
        var header = splitRow(line);
        i += 2;
        var body = [];
        while (i < lines.length && lines[i].trim().charAt(0) === "|") { body.push(splitRow(lines[i])); i++; }
        var table = el("table", { class: "data" },
          el("thead", null, el("tr", null, header.map(function (h) { return el("th", { scope: "col" }, inline(h)); }))),
          el("tbody", null, body.map(function (r) {
            return el("tr", null, header.map(function (_, k) { return el("td", null, inline(r[k] || "")); }));
          })));
        frag.appendChild(el("div", { class: "table-scroll md-table" }, table));
        continue;
      }
      if (RE_UL.test(line) || RE_OL.test(line)) {
        var ordered = !RE_UL.test(line);
        var re = ordered ? RE_OL : RE_UL;
        var list = el(ordered ? "ol" : "ul");
        while (i < lines.length && re.test(lines[i])) {
          var item = el("li", null, inline(re.exec(lines[i])[1]));
          i++;
          // indented continuation lines belong to the item
          while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !RE_UL.test(lines[i]) && !RE_OL.test(lines[i])) {
            item.appendChild(document.createTextNode(" "));
            item.appendChild(inline(lines[i].trim()));
            i++;
          }
          list.appendChild(item);
        }
        frag.appendChild(list);
        continue;
      }
      var para = el("p");
      var first = true;
      while (i < lines.length && lines[i].trim() && (first || !isBlockStart(lines, i))) {
        if (!first) para.appendChild(el("br"));
        para.appendChild(inline(lines[i]));
        first = false;
        i++;
      }
      frag.appendChild(para);
    }
    return frag;
  }

  // --- chips and session files ----------------------------------------------------------------

  function chipMeta(a) {
    if (a.record_ref) return "record · " + a.record_ref;
    return plural(a.rows, "row") + " · " + (a.has_label ? "labeled" : "no labels");
  }

  function chip(a, removable) {
    var node = el("span", { class: "chip" + (a.pending ? " chip-pending" : "") },
      el("span", { class: "chip-name", text: a.filename, title: a.filename }),
      el("span", { class: "chip-meta", text: a.pending ? "uploading…" : chipMeta(a) }));
    if (removable && !a.pending) {
      var btn = el("button", { type: "button", class: "chip-remove", "aria-label": "Remove " + a.filename, text: "×" });
      btn.addEventListener("click", function () {
        attachments = attachments.filter(function (x) { return x !== a; });
        renderChips();
        textarea.focus();
      });
      node.appendChild(btn);
    }
    return node;
  }

  function renderChips() {
    chipsBox.textContent = "";
    attachments.forEach(function (a) { chipsBox.appendChild(chip(a, true)); });
  }

  function addAttachment(info) {
    if (attachments.some(function (a) { return a.file_id === info.file_id; })) return;
    attachments.push(info);
    renderChips();
  }

  var sessionFiles = [];

  function renderFiles() {
    fileList.textContent = "";
    sessionFiles.slice().reverse().forEach(function (f) {
      var attach = el("button", { type: "button", class: "link-btn", text: "Attach", "aria-label": "Attach " + f.filename });
      attach.addEventListener("click", function () {
        addAttachment({ file_id: f.file_id, filename: f.filename, rows: f.rows, has_label: f.has_label });
        textarea.focus();
      });
      fileList.appendChild(el("li", null,
        el("span", null,
          el("span", { class: "file-name", text: f.filename }), el("br"),
          el("span", { class: "file-meta", text: f.file_id + " · " + plural(f.rows, "row") + " · " + (f.has_label ? "labeled" : "no labels") })),
        attach));
    });
  }

  function rememberFile(info) {
    if (!sessionFiles.some(function (f) { return f.file_id === info.file_id; })) {
      sessionFiles.push(info);
      renderFiles();
    }
  }

  // --- rendering turns ----------------------------------------------------------------------------

  function renderUser(user) {
    var box = el("div", { class: "msg-user" });
    if (user.text) box.appendChild(el("div", { class: "bubble", text: user.text }));
    if (user.attachments && user.attachments.length) {
      box.appendChild(el("div", { class: "chips" }, user.attachments.map(function (a) { return chip(a, false); })));
    }
    return box;
  }

  var STATUS = {
    tool_error: ["A tool call failed", "pill-bad"],
    limit_reached: ["Tool-call limit reached", "pill-warn"],
    model_error: ["AI model error", "pill-bad"],
    capped: ["Daily AI limit reached", "pill-warn"],
    request_error: ["Request failed", "pill-bad"]
  };

  function resultLink(id, query, label) {
    return el("a", { href: "/results/" + encodeURIComponent(id) + (query || ""), class: "btn btn-secondary btn-sm", text: label });
  }

  function factList(items) {
    return el("dl", { class: "facts" }, items.map(function (it) {
      return el("div", null, el("dt", null, it[0]), el("dd", { class: it[2] || "" }, it[1]));
    }));
  }

  function badge(cls, big) {
    if (!cls) return "—";
    return el("span", { class: "badge badge-" + cls + (big ? " badge-lg" : ""), text: cls });
  }

  function cardShell(title, resultId, sub) {
    var card = el("section", { class: "card", "aria-label": title });
    card.appendChild(el("div", { class: "card-head" },
      el("h3", { class: "card-title", text: title }),
      resultId ? el("span", { class: "card-id", text: resultId }) : null));
    if (sub) card.appendChild(el("p", { class: "card-sub", text: sub }));
    return card;
  }

  function shortSha(s) { return s ? (s.length > 12 ? s.slice(0, 12) + "…" : s) : ""; }

  var ROW_COLUMNS = [
    ["row", "Row", "num"], ["sha1", "SHA1", "mono"], ["status", "Status"], ["true_class", "True class"],
    ["predicted_class", "Predicted"], ["malware_score", "Model score", "num"], ["outcome", "Outcome"], ["reason", "Reason"]
  ];

  function rowsTable(rows) {
    var cols = ROW_COLUMNS.filter(function (c) {
      return rows.some(function (r) { return r[c[0]] !== undefined && r[c[0]] !== ""; });
    });
    var table = el("table", { class: "data" },
      el("thead", null, el("tr", null, cols.map(function (c) { return el("th", { scope: "col", text: c[1] }); }))),
      el("tbody", null, rows.map(function (r) {
        return el("tr", { class: r.status === "invalid" ? "row-invalid" : "" }, cols.map(function (c) {
          var v = r[c[0]];
          if (v === undefined || v === null) v = "";
          if (c[0] === "predicted_class" || c[0] === "true_class") return el("td", null, v ? badge(String(v)) : "");
          if (c[0] === "sha1") return el("td", { class: "mono", title: String(v), text: shortSha(String(v)) });
          if (c[0] === "outcome") return el("td", null, v ? el("span", { class: "outcome outcome-" + v, text: String(v) }) : "");
          var cls = c[2] === "num" ? "num" : c[0] === "reason" ? "cell-reason" : "";
          return el("td", { class: cls, text: String(v) });
        }));
      })));
    return el("div", { class: "table-scroll" }, table);
  }

  function predictionCard(r) {
    var card = cardShell("Single-record prediction", r.result_id, r.source ? "Source: " + r.source : null);
    card.appendChild(factList([
      ["Predicted class", badge(r.predicted_class, true)],
      [["Model score", el("small", { text: "not a calibrated confidence" })], String(r.malware_score), "num"],
      ["Threshold", String(r.threshold), "num"],
      ["Model version", String(r.model_version)],
      ["SHA1", r.sha1 ? el("span", { class: "mono", title: r.sha1, text: shortSha(r.sha1) }) : "—"]
    ]));
    card.appendChild(el("div", { class: "card-links" }, resultLink(r.result_id, "", "View result")));
    return card;
  }

  function batchCard(r) {
    var c = r.counts || {};
    var card = cardShell("Batch prediction", r.result_id, "File “" + (r.filename || "") + "” (" + (r.file_id || "") + ")");
    card.appendChild(el("div", { class: "stats" },
      el("div", { class: "stat" }, el("span", { class: "stat-value", text: String(c.total) }), el("span", { class: "stat-label", text: "rows" })),
      el("div", { class: "stat stat-malware" }, el("span", { class: "stat-value", text: String(c.malware) }), el("span", { class: "stat-label", text: "predicted malware" })),
      el("div", { class: "stat stat-goodware" }, el("span", { class: "stat-value", text: String(c.goodware) }), el("span", { class: "stat-label", text: "predicted goodware" })),
      el("div", { class: "stat stat-invalid" }, el("span", { class: "stat-value", text: String(c.invalid) }), el("span", { class: "stat-label", text: "invalid" }))));
    if (r.first_rows && r.first_rows.length) {
      card.appendChild(el("p", { class: "fine", text: "First " + plural(r.first_rows.length, "row") + ":" }));
      card.appendChild(rowsTable(r.first_rows));
    }
    if (r.invalid_rows_preview && r.invalid_rows_preview.length) {
      card.appendChild(el("p", { class: "fine", text: "Invalid rows are kept with a reason and get no prediction. First: " +
        r.invalid_rows_preview.map(function (p) { return "row " + p.row + " (" + p.reason + ")"; }).join("; ") }));
    }
    if (r.label_note) card.appendChild(el("p", { class: "fine", text: r.label_note }));
    card.appendChild(el("div", { class: "card-links" },
      resultLink(r.result_id, "", "View all " + plural(c.total, "row")),
      c.invalid ? resultLink(r.result_id, "?show=invalid", "Invalid rows") : null,
      el("a", { href: r.download_path || "/results/" + r.result_id + ".csv", class: "btn btn-secondary btn-sm", download: true, text: "Download CSV" })));
    return card;
  }

  function confusionTable(r) {
    function cell(n, k, ok) {
      return el("td", { class: ok ? "cm-ok" : "cm-bad" }, el("span", { class: "cm-n", text: String(n) }), el("span", { class: "cm-k", text: k }));
    }
    return el("table", { class: "cm" },
      el("caption", { class: "visually-hidden", text: "Confusion matrix: rows are the true class, columns the predicted class" }),
      el("thead", null, el("tr", null,
        el("td", { class: "cm-corner", text: "True ↓ / Predicted →" }),
        el("th", { scope: "col", text: "goodware" }), el("th", { scope: "col", text: "malware" }))),
      el("tbody", null,
        el("tr", null, el("th", { scope: "row", text: "goodware" }), cell(r.tn, "TN", true), cell(r.fp, "FP", false)),
        el("tr", null, el("th", { scope: "row", text: "malware" }), cell(r.fn, "FN", false), cell(r.tp, "TP", true))));
  }

  function evaluationCard(r) {
    var s = r.samples || {};
    var card = cardShell("Labeled evaluation", r.result_id, "File “" + (r.filename || "") + "” (" + (r.file_id || "") + ")");
    var facts = [
      ["Rows evaluated", s.evaluated + " of " + s.total + (s.invalid ? " (" + s.invalid + " invalid)" : ""), "num"],
      ["Accuracy", [pct(r.accuracy), el("small", { text: " (" + r.correct + " / " + s.evaluated + ")" })], "num"],
      ["AUC", r.auc === null || r.auc === undefined ? el("span", { class: "muted", text: "undefined" }) : r.auc.toFixed(4), "num"]
    ];
    if (r.true_class_counts) {
      facts.push(["True classes", r.true_class_counts.goodware + " goodware · " + r.true_class_counts.malware + " malware"]);
    }
    if (r.min_accuracy !== undefined) {
      facts.push(["Minimum accuracy", [pct(r.min_accuracy) + " ", r.meets_min_accuracy
        ? el("span", { class: "pill pill-ok", text: "met" })
        : el("span", { class: "pill pill-bad", text: "not met" })]]);
    }
    var left = el("div", null, factList(facts));
    if (r.auc_undefined_reason) left.appendChild(el("p", { class: "fine", text: r.auc_undefined_reason }));
    left.appendChild(el("p", { class: "fine", text: "Positive class = malware. FN = true malware predicted goodware; FP = true goodware predicted malware." }));
    card.appendChild(el("div", { class: "eval-body" }, left, el("div", null, confusionTable(r))));
    card.appendChild(el("div", { class: "card-links" },
      resultLink(r.result_id, "", "View per-row results"),
      r.fn ? resultLink(r.result_id, "?show=FN", "False negatives (" + r.fn + ")") : null,
      el("a", { href: r.download_path || "/results/" + r.result_id + ".csv", class: "btn btn-secondary btn-sm", download: true, text: "Download CSV" })));
    return card;
  }

  var OUTCOME_SHOW = { false_negative: "FN", false_positive: "FP", true_positive: "TP", true_negative: "TN" };

  function getResultCard(r) {
    var f = r.filters || {};
    var parts = Object.keys(f).map(function (k) { return k + " = " + (Array.isArray(f[k]) ? f[k].join(", ") : f[k]); });
    var sub = (parts.length ? "Filter: " + parts.join(", ") + ". " : "") +
      r.total_matches + " matching, showing " + r.returned + ".";
    var card = cardShell("Rows from result " + r.result_id, null, sub);
    if (r.rows && r.rows.length) card.appendChild(rowsTable(r.rows));
    var show = f.outcome ? "?show=" + (OUTCOME_SHOW[f.outcome] || "all")
      : f.status === "invalid" ? "?show=invalid"
      : f.predicted_class ? "?show=" + encodeURIComponent(f.predicted_class) : "";
    card.appendChild(el("div", { class: "card-links" }, resultLink(r.result_id, show, "Open result")));
    return card;
  }

  var CARD_RENDERERS = {
    predict_record: predictionCard,
    predict_batch: batchCard,
    evaluate_labeled: evaluationCard,
    get_result: getResultCard
  };

  function formatValue(v) {
    if (v === null || v === undefined) return "null";
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  }

  function activityItem(a) {
    var statusClass = a.status === "ok" ? "pill-ok" : (a.status === "skipped" || a.status === "refused") ? "pill-warn" : "pill-bad";
    var grid = el("dl", { class: "act-grid" + (a.status === "ok" ? "" : " act-error") });
    grid.appendChild(el("dt", { text: "Arguments" }));
    grid.appendChild(el("dd", { text: JSON.stringify(a.arguments === undefined ? {} : a.arguments, null, 0) }));
    if (a.key_results) {
      grid.appendChild(el("dt", { text: "Results" }));
      grid.appendChild(el("dd", { text: Object.keys(a.key_results).map(function (k) {
        return k + ": " + formatValue(a.key_results[k]);
      }).join("\n") }));
    }
    if (a.error) {
      grid.appendChild(el("dt", { text: "Error" }));
      grid.appendChild(el("dd", { text: a.error.code + ": " + a.error.message }));
    }
    if (a.result_id) {
      grid.appendChild(el("dt", { text: "Result" }));
      grid.appendChild(el("dd", null, el("a", { href: "/results/" + encodeURIComponent(a.result_id), text: a.result_id })));
    }
    return el("li", { class: "act" },
      el("div", { class: "act-head" },
        el("span", { class: "act-seq", text: a.seq + "." }),
        el("span", { class: "act-tool", text: a.tool }),
        a.model_step ? el("span", { class: "act-step", text: "step " + a.model_step }) : null,
        el("span", { class: "pill " + statusClass, text: a.status }),
        el("span", { class: "act-ms", text: a.duration_ms + " ms" })),
      grid);
  }

  function activityBlock(activity) {
    var n = (activity || []).length;
    var details = el("details", { class: "activity", open: true },
      el("summary", null, "Activity · " + (n ? plural(n, "tool call") : "no tool calls")));
    if (n) details.appendChild(el("ol", null, activity.map(activityItem)));
    else details.appendChild(el("p", { class: "act-empty", text: "The agent answered without calling a tool." }));
    return details;
  }

  function renderAssistant(turn) {
    var box = el("article", { class: "msg-assistant", "aria-label": "Assistant reply" });
    var status = STATUS[turn.status];
    box.appendChild(el("div", { class: "status-line" },
      el("p", { class: "msg-label", text: "Assistant" }),
      status ? el("span", { class: "pill " + status[1], text: status[0] }) : null));
    if (turn.notices && turn.notices.length) {
      var warnOnly = turn.status === "ok" || turn.status === "limit_reached" || turn.status === "capped";
      box.appendChild(el("ul", { class: "notices", "aria-label": "Application notices" }, turn.notices.map(function (n) {
        return el("li", { class: "notice" + (warnOnly ? " notice-warn" : "") },
          el("span", { class: "notice-kicker", text: "App notice" }), n);
      })));
    }
    if (turn.reply) box.appendChild(el("div", { class: "reply" }, markdown(turn.reply)));
    var results = turn.results || [];
    if (results.length) {
      var cards = el("div", { class: "cards" });
      results.forEach(function (r) {
        var render = CARD_RENDERERS[r.tool];
        if (render && r.result) cards.appendChild(render(r.result));
      });
      if (cards.childNodes.length) box.appendChild(cards);
    }
    box.appendChild(activityBlock(turn.activity));
    return box;
  }

  function renderEntry(entry) {
    var empty = document.getElementById("empty-state");
    if (empty) empty.remove();
    thread.appendChild(renderUser(entry.user || {}));
    thread.appendChild(renderAssistant(entry.turn || {}));
  }

  // --- composer ---------------------------------------------------------------------------------

  function showError(msg) { composerError.textContent = msg || ""; }

  function updateCount() {
    var n = textarea.value.length;
    charCount.textContent = n > maxChars * 0.8 ? n.toLocaleString() + " / " + maxChars.toLocaleString() : "";
    charCount.classList.toggle("is-over", n > maxChars);
  }

  function autoGrow() {
    textarea.style.height = "auto";
    textarea.style.height = Math.min(textarea.scrollHeight + 2, 224) + "px";
  }

  function setBusy(value) {
    busy = value;
    sendBtn.disabled = value;
    sendBtn.textContent = value ? "Working…" : "Send";
    thread.setAttribute("aria-busy", value ? "true" : "false");
  }

  function workingNode() {
    return el("article", { class: "msg-assistant", "aria-label": "Working" },
      el("div", { class: "working", role: "status" },
        el("span", { class: "dots", "aria-hidden": "true" }, el("span"), el("span"), el("span")),
        "Working: the agent is calling the AI model and the tools. This can take up to a minute."));
  }

  function send() {
    if (busy) return;
    showError("");
    var text = textarea.value;
    if (attachments.some(function (a) { return a.pending; })) { showError("Wait for the upload to finish."); return; }
    if (!text.trim() && !attachments.length) { showError("Type a message or attach a file."); return; }
    if (text.length > maxChars) { showError("The message is too long (limit " + maxChars.toLocaleString() + " characters)."); return; }
    var sent = attachments.slice();
    var empty = document.getElementById("empty-state");
    if (empty) empty.remove();
    var userNode = renderUser({ text: text, attachments: sent });
    thread.appendChild(userNode);
    var pending = workingNode();
    thread.appendChild(pending);
    scrollToBottom();
    textarea.value = "";
    attachments = [];
    renderChips();
    updateCount();
    autoGrow();
    setBusy(true);
    api("/api/chat", { method: "POST", json: { message: text, attachments: sent.map(function (a) { return a.file_id; }) } })
      .then(function (turn) {
        thread.replaceChild(renderAssistant(turn), pending);
      }, function (err) {
        thread.removeChild(pending);
        thread.removeChild(userNode);
        textarea.value = text;
        attachments = sent;
        renderChips();
        updateCount();
        autoGrow();
        showError(err.message + (err.status === 429 ? "" : " Your message was not sent; it is back in the box."));
      })
      .then(function () { setBusy(false); scrollToBottom(); textarea.focus(); });
  }

  form.addEventListener("submit", function (e) { e.preventDefault(); send(); });
  textarea.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  textarea.addEventListener("input", function () { updateCount(); autoGrow(); });

  // --- uploads ----------------------------------------------------------------------------------

  function uploadFile(file) {
    var placeholder = { file_id: "pending-" + Date.now(), filename: file.name, pending: true };
    attachments.push(placeholder);
    renderChips();
    var data = new FormData();
    data.append("file", file, file.name);
    return api("/api/upload", { method: "POST", body: data }).then(function (info) {
      attachments = attachments.filter(function (a) { return a !== placeholder; });
      addAttachment(info);
      rememberFile(info);
    }, function (err) {
      attachments = attachments.filter(function (a) { return a !== placeholder; });
      renderChips();
      showError("Upload of “" + file.name + "” was rejected: " + err.message);
    });
  }

  document.getElementById("attach-btn").addEventListener("click", function () { fileInput.click(); });
  fileInput.addEventListener("change", function () {
    showError("");
    Array.prototype.forEach.call(fileInput.files || [], uploadFile);
    fileInput.value = "";
  });

  // --- Try it presets -----------------------------------------------------------------------------

  var tryit = document.getElementById("tryit");
  if (tryit && window.matchMedia && window.matchMedia("(max-width: 860px)").matches) tryit.open = false;

  Array.prototype.forEach.call(document.querySelectorAll(".preset-btn"), function (btn) {
    btn.addEventListener("click", function () {
      if (busy) return;
      showError("");
      var prompt = btn.getAttribute("data-prompt") || "";
      var minId = btn.getAttribute("data-min-accuracy");
      if (minId) {
        var input = document.getElementById(minId);
        var value = input ? parseFloat(input.value) : NaN;
        if (!isFinite(value) || value < 0 || value > 100) {
          showError("Enter a minimum accuracy between 0 and 100 (percent).");
          if (input) input.focus();
          return;
        }
        prompt = prompt.split(btn.getAttribute("data-placeholder")).join(String(value));
      }
      var sample = btn.getAttribute("data-sample");
      attachments = [];
      renderChips();
      textarea.value = prompt;
      updateCount();
      autoGrow();
      var done = function () {
        if (tryit && window.matchMedia("(max-width: 860px)").matches) tryit.open = false;
        textarea.focus();
        textarea.setSelectionRange(textarea.value.length, textarea.value.length);
        form.scrollIntoView({ block: "end", behavior: "smooth" });
      };
      if (!sample) { done(); return; }
      var placeholder = { file_id: "pending-sample", filename: sample, pending: true };
      attachments.push(placeholder);
      renderChips();
      api("/api/samples/" + encodeURIComponent(sample), { method: "POST" }).then(function (info) {
        attachments = attachments.filter(function (a) { return a !== placeholder; });
        addAttachment(info);
        rememberFile(info);
        done();
      }, function (err) {
        attachments = attachments.filter(function (a) { return a !== placeholder; });
        renderChips();
        showError("Could not attach the sample: " + err.message);
      });
    });
  });

  // --- paste a record ---------------------------------------------------------------------------

  var dialog = document.getElementById("record-dialog");
  var recordText = document.getElementById("record-json");
  var recordError = document.getElementById("record-error");
  var recordForm = document.getElementById("record-form");

  document.getElementById("paste-record").addEventListener("click", function () {
    recordError.textContent = "";
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    recordText.focus();
  });
  document.getElementById("record-cancel").addEventListener("click", function () { dialog.close(); });

  Array.prototype.forEach.call(document.querySelectorAll("[data-example]"), function (btn) {
    btn.addEventListener("click", function () {
      var name = btn.getAttribute("data-example");
      fetch("/samples/" + encodeURIComponent(name) + ".json", { credentials: "same-origin" })
        .then(function (res) { if (!res.ok) throw new Error(); return res.json(); })
        .then(function (rec) { recordText.value = JSON.stringify(rec, null, 2); recordError.textContent = ""; },
              function () { recordError.textContent = "Could not load the example."; });
    });
  });

  recordForm.addEventListener("submit", function (e) {
    e.preventDefault();
    recordError.textContent = "";
    var parsed;
    try { parsed = JSON.parse(recordText.value); } catch (err) {
      recordError.textContent = "That is not valid JSON: " + err.message;
      return;
    }
    var submit = document.getElementById("record-submit");
    submit.disabled = true;
    api("/api/record", { method: "POST", json: { record: parsed } }).then(function (info) {
      dialog.close();
      recordText.value = "";
      addAttachment({ file_id: info.file_id, filename: "pasted record", rows: 1, has_label: false, record_ref: info.record_ref });
      rememberFile(info);
      if (!textarea.value.trim()) textarea.value = "Classify the pasted record " + info.record_ref + ".";
      updateCount();
      autoGrow();
      textarea.focus();
    }, function (err) {
      recordError.textContent = err.message;
    }).then(function () { submit.disabled = false; });
  });

  // --- new session ------------------------------------------------------------------------------

  document.getElementById("new-session").addEventListener("click", function () {
    if (!window.confirm("Start a new session? This conversation, its files and results will be deleted.")) return;
    api("/api/session/new", { method: "POST" }).then(function () { window.location.reload(); },
      function (err) { showError(err.message); });
  });

  // --- initial state ----------------------------------------------------------------------------

  (readJSON("uploads-data") || []).forEach(function (u) { sessionFiles.push(u); });
  renderFiles();
  var turns = readJSON("transcript-data") || [];
  turns.forEach(renderEntry);
  if (turns.length) {
    window.requestAnimationFrame(function () {
      var last = thread.lastElementChild;
      if (last) last.scrollIntoView({ block: "start" });
    });
  }
  updateCount();
})();
