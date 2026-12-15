/* Forge dependency notice.
 *
 * window.ForgeDeps.ensure(feature, {onReady, onCancel, title}) asks the server what a feature needs.
 * - Nothing missing: onReady() is called straight away and no notice appears.
 * - Something missing: a notice lists each item, whether Forge can install it, and the manual steps.
 *   "Install and continue" posts the user's approval, follows the install job every 2 seconds, and calls
 *   onReady() once the server reports the feature ready. "Not now" (or Escape) calls onCancel().
 * - The deps API is missing or fails: a plain message appears and the action is cancelled rather than bypassing checks.
 *
 * No external dependencies. Styles are inline. All server text is written with textContent, never innerHTML.
 * Load it with <script src="/deps_notice.js" defer>.
 */
(function () {
  "use strict";

  if (window.ForgeDeps) {
    return;
  }

  var POLL_MS = 2000;
  var GIVE_UP_MS = 16 * 60 * 1000;
  var session = null;

  function noop() {}

  function callback(fn) {
    return typeof fn === "function" ? fn : noop;
  }

  function palette() {
    var dark = false;
    try {
      dark = !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    } catch (error) {
      dark = false;
    }
    return dark
      ? { bg: "#1f2126", text: "#f1f3f5", muted: "#aab1bb", border: "#3a3f48", accent: "#7db4ff", warn: "#ffbe73", button: "#2b2f37", primary: "#7db4ff", primaryText: "#0b1220" }
      : { bg: "#ffffff", text: "#1d2025", muted: "#5b626d", border: "#d5d9e0", accent: "#2f6fe4", warn: "#8a5300", button: "#f2f4f7", primary: "#2f6fe4", primaryText: "#ffffff" };
  }

  function make(tag, text, style, attrs) {
    var node = document.createElement(tag);
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    if (style) {
      Object.keys(style).forEach(function (key) {
        node.style[key] = style[key];
      });
    }
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, attrs[key]);
      });
    }
    return node;
  }

  function append(parent) {
    for (var i = 1; i < arguments.length; i += 1) {
      if (arguments[i]) {
        parent.appendChild(arguments[i]);
      }
    }
    return parent;
  }

  function api(path, init) {
    var options = { credentials: "same-origin", headers: { Accept: "application/json" } };
    if (init) {
      options.method = init.method;
      options.body = init.body;
      options.headers["Content-Type"] = "application/json";
    }
    var pending;
    try {
      pending = fetch(path, options);
    } catch (error) {
      return Promise.reject(error);
    }
    return pending.then(function (response) {
      return response.json().then(function (data) {
        return { ok: response.ok, status: response.status, data: data && typeof data === "object" ? data : {} };
      }, function () {
        return { ok: response.ok, status: response.status, data: {} };
      });
    }).then(function (res) {
      if (!res.ok) {
        var message = typeof res.data.detail === "string" ? res.data.detail : "Forge returned an error (" + res.status + ").";
        var error = new Error(message);
        error.status = res.status;
        throw error;
      }
      return res.data;
    });
  }

  function plainMessage(text) {
    var colors = palette();
    var box = make("div", text, {
      position: "fixed", right: "16px", bottom: "16px", zIndex: "2147483000",
      maxWidth: "min(380px, calc(100vw - 32px))", padding: "12px 14px", borderRadius: "10px",
      background: colors.text, color: colors.bg, fontSize: "13px", lineHeight: "1.4",
      boxShadow: "0 8px 24px rgba(0,0,0,.25)", fontFamily: "system-ui, sans-serif"
    }, { role: "status", "aria-live": "polite" });
    document.body.appendChild(box);
    setTimeout(function () {
      if (box.parentNode) {
        box.parentNode.removeChild(box);
      }
    }, 7000);
  }

  function renderItem(item, colors) {
    var li = make("li", null, { border: "1px solid " + colors.border, borderRadius: "8px", padding: "10px 12px", listStyle: "none" });
    var head = make("div", null, { display: "flex", justifyContent: "space-between", gap: "8px", alignItems: "baseline", flexWrap: "wrap" });
    append(head,
      make("strong", item.label || item.id || "Dependency", { color: colors.text, fontSize: "14px" }),
      make("span", item.auto ? "Forge can install this" : "Manual step", { fontSize: "12px", color: item.auto ? colors.accent : colors.warn }));
    append(li, head);
    var steps = Array.isArray(item.steps) ? item.steps : [];
    if (steps.length) {
      var ol = make("ol", null, { margin: "6px 0 0 18px", padding: "0", fontSize: "13px", color: colors.muted });
      steps.forEach(function (step) {
        ol.appendChild(make("li", step));
      });
      append(li, ol);
    }
    if (item.admin_prompt) {
      append(li, make("p", "Windows may ask for an administrator password. Forge does not raise its own privileges.", { margin: "6px 0 0", fontSize: "12px", color: colors.muted }));
    }
    if (item.reboot) {
      append(li, make("p", "A restart may be needed afterwards.", { margin: "4px 0 0", fontSize: "12px", color: colors.muted }));
    }
    if (item.note) {
      append(li, make("p", item.note, { margin: "6px 0 0", fontSize: "12px", color: colors.muted }));
    }
    if (item.manual) {
      append(li, make("p", "Manual: " + item.manual, { margin: "6px 0 0", fontSize: "12px", color: colors.muted, wordBreak: "break-word" }));
    }
    var url = typeof item.url === "string" ? item.url : "";
    if (/^https:\/\//.test(url)) {
      append(li, make("a", "Official instructions", { display: "inline-block", marginTop: "6px", fontSize: "12px", color: colors.accent }, { href: url, target: "_blank", rel: "noopener noreferrer" }));
    }
    return li;
  }

  function buttonStyle(colors, primary) {
    return {
      font: "600 13px system-ui, sans-serif", padding: "8px 14px", borderRadius: "8px", cursor: "pointer",
      border: "1px solid " + (primary ? colors.primary : colors.border),
      background: primary ? colors.primary : colors.button, color: primary ? colors.primaryText : colors.text
    };
  }

  function setStatus(state, text, kind) {
    var colors = palette();
    var box = state.elements && state.elements.status;
    if (!box) {
      return;
    }
    box.textContent = text;
    box.style.color = kind === "error" ? colors.warn : colors.muted;
  }

  function setBusy(state, busy, label) {
    var primary = state.elements && state.elements.primary;
    if (!primary) {
      return;
    }
    primary.disabled = busy;
    primary.textContent = busy ? (label || "Working...") : state.primaryLabel;
  }

  function close(state) {
    if (session === state) {
      session = null;
    }
    state.closed = true;
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    if (state.listening) {
      document.removeEventListener("keydown", state.onKey, true);
      state.listening = false;
    }
    if (state.card && state.card.parentNode) {
      state.card.parentNode.removeChild(state.card);
    }
    var opener = state.opener;
    if (opener && typeof opener.focus === "function" && document.body.contains(opener)) {
      opener.focus();
    }
  }

  function dismiss() {
    var state = session;
    if (!state) {
      return;
    }
    close(state);
    state.callbacks.onCancel();
  }

  function finish() {
    var state = session;
    if (!state) {
      return;
    }
    close(state);
    state.callbacks.onReady();
  }

  function trapFocus(state, event) {
    var focusable = Array.prototype.slice.call(state.card.querySelectorAll("button, a[href]")).filter(function (node) {
      return !node.disabled;
    });
    if (!focusable.length) {
      return;
    }
    var first = focusable[0];
    var last = focusable[focusable.length - 1];
    var active = document.activeElement;
    var inside = state.card.contains(active);
    if (event.shiftKey && (active === first || !inside)) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && (active === last || !inside)) {
      event.preventDefault();
      first.focus();
    }
  }

  function showCard(state, result) {
    var colors = palette();
    var missing = result.missing.filter(function (item) {
      return item && typeof item === "object";
    });
    var autoItems = missing.filter(function (item) {
      return item.auto === true && typeof item.id === "string";
    });
    state.autoIds = autoItems.map(function (item) {
      return item.id;
    });
    state.primaryLabel = autoItems.length ? "Install and continue" : "Check again";

    var titleId = "forge-deps-title";
    var bodyId = "forge-deps-body";
    var card = make("div", null, {
      position: "fixed", right: "16px", bottom: "16px", zIndex: "2147483000",
      width: "min(440px, calc(100vw - 32px))", boxSizing: "border-box",
      padding: "16px", borderRadius: "12px", background: colors.bg, color: colors.text,
      border: "1px solid " + colors.border, boxShadow: "0 12px 36px rgba(0,0,0,.28)", fontFamily: "system-ui, sans-serif"
    }, { role: "alertdialog", "aria-modal": "true", "aria-labelledby": titleId, "aria-describedby": bodyId });

    var heading = make("h2", state.title, { margin: "0 0 6px", fontSize: "16px", color: colors.text }, { id: titleId });
    var intro = make("p", "Nothing is installed until you approve. Forge checks again after each step.", { margin: "0", fontSize: "13px", color: colors.muted }, { id: bodyId });
    var list = make("ul", null, { listStyle: "none", margin: "12px 0", padding: "0 4px 0 0", display: "grid", gap: "10px", maxHeight: "45vh", overflowY: "auto" });
    missing.forEach(function (item) {
      list.appendChild(renderItem(item, colors));
    });
    var status = make("div", "", { minHeight: "18px", marginTop: "4px", fontSize: "13px", color: colors.muted }, { role: "status", "aria-live": "polite" });
    var later = make("button", "Not now", buttonStyle(colors, false), { type: "button" });
    var primary = make("button", state.primaryLabel, buttonStyle(colors, true), { type: "button" });
    var buttons = make("div", null, { display: "flex", gap: "8px", justifyContent: "flex-end", marginTop: "12px" });
    append(buttons, later, primary);
    append(card, heading, intro, list, status, buttons);

    later.addEventListener("click", dismiss);
    primary.addEventListener("click", function () {
      if (primary.disabled) {
        return;
      }
      if (state.autoIds.length) {
        install(state);
      } else {
        recheck(state);
      }
    });

    if (state.card && state.card.parentNode) {
      state.card.parentNode.removeChild(state.card);
    }
    document.body.appendChild(card);
    state.card = card;
    state.elements = { status: status, primary: primary, list: list };
    state.opener = state.opener || document.activeElement;
    if (!state.listening) {
      state.onKey = function (event) {
        if (session !== state) {
          return;
        }
        if (event.key === "Escape" || event.key === "Esc") {
          event.preventDefault();
          dismiss();
        } else if (event.key === "Tab") {
          trapFocus(state, event);
        }
      };
      document.addEventListener("keydown", state.onKey, true);
      state.listening = true;
    }
    setTimeout(function () {
      if (!state.closed) {
        primary.focus();
      }
    }, 0);
  }

  function recheck(state) {
    setBusy(state, true, "Checking...");
    api("/api/deps/check?feature=" + encodeURIComponent(state.feature)).then(function (result) {
      if (session !== state) {
        return;
      }
      if (result.ready || !Array.isArray(result.missing) || !result.missing.length) {
        finish();
        return;
      }
      showCard(state, result);
      setStatus(state, "Still missing. Finish the steps above, then check again.", "error");
    }).catch(function (error) {
      if (session !== state) {
        return;
      }
      setBusy(state, false);
      setStatus(state, "Could not check again: " + error.message, "error");
    });
  }

  function showOutcome(state, job) {
    var colors = palette();
    if (job.error) {
      setStatus(state, "The install stopped: " + job.error, "error");
    } else {
      setStatus(state, "Some steps still need you. Finish them, then check again.", "error");
    }
    var manual = Array.isArray(job.manual) ? job.manual : [];
    manual.forEach(function (entry) {
      if (entry && typeof entry === "object") {
        state.elements.list.appendChild(renderItem(Object.assign({}, entry, { auto: false }), colors));
      }
    });
    state.primaryLabel = "Check again";
    setBusy(state, false);
  }

  function watch(state, jobId) {
    var started = Date.now();
    function tick() {
      if (session !== state || state.closed) {
        return;
      }
      api("/api/deps/jobs/" + encodeURIComponent(jobId)).then(function (job) {
        if (session !== state) {
          return;
        }
        var logs = Array.isArray(job.logs) ? job.logs : [];
        var last = logs.length ? logs[logs.length - 1] : "";
        setBusy(state, true, job.status === "waiting_for_docker" ? "Waiting for Docker..." : "Installing...");
        setStatus(state, (job.step || job.status || "Working") + (last ? ": " + last : ""), "info");
        if (job.status === "completed" || job.status === "failed") {
          if (job.ready === true) {
            finish();
          } else {
            showOutcome(state, job);
          }
          return;
        }
        if (Date.now() - started > GIVE_UP_MS) {
          setBusy(state, false);
          setStatus(state, "This is taking longer than expected. Check again when the install finishes.", "error");
          state.primaryLabel = "Check again";
          return;
        }
        state.timer = setTimeout(tick, POLL_MS);
      }).catch(function (error) {
        if (session !== state) {
          return;
        }
        setBusy(state, false);
        setStatus(state, "Lost contact with the install: " + error.message, "error");
      });
    }
    tick();
  }

  function install(state) {
    setBusy(state, true, "Starting...");
    setStatus(state, "Starting the install...", "info");
    api("/api/deps/install", {
      method: "POST",
      body: JSON.stringify({ ids: state.autoIds, approved: true, feature: state.feature })
    }).then(function (job) {
      if (session !== state) {
        return;
      }
      if (!job || typeof job.job_id !== "string") {
        throw new Error("Forge did not start the install.");
      }
      watch(state, job.job_id);
    }).catch(function (error) {
      if (session !== state) {
        return;
      }
      setBusy(state, false);
      setStatus(state, error.message || "Forge could not start the install.", "error");
    });
  }

  function ensure(feature, options) {
    var opts = options || {};
    var callbacks = { onReady: callback(opts.onReady), onCancel: callback(opts.onCancel) };
    if (typeof feature !== "string" || !feature || feature.length > 40) {
      plainMessage("Forge could not verify this action's requirements, so it was not started.");
      callbacks.onCancel();
      return;
    }
    if (session) {
      dismiss();
    }
    var title = typeof opts.title === "string" && opts.title.trim() ? opts.title.trim().slice(0, 120) : "Forge needs a few things first";
    var state = { feature: feature, title: title, callbacks: callbacks, card: null, elements: null, autoIds: [], primaryLabel: "", timer: null, closed: false, listening: false, opener: null, onKey: null };
    session = state;
    api("/api/deps/check?feature=" + encodeURIComponent(feature)).then(function (result) {
      if (session !== state) {
        return;
      }
      if (!result || result.ready || !Array.isArray(result.missing) || result.missing.length === 0) {
        finish();
        return;
      }
      state.opener = document.activeElement;
      showCard(state, result);
    }).catch(function (error) {
      if (session !== state) {
        return;
      }
      close(state);
      plainMessage("Forge could not verify its requirements (" + error.message + "). The action was not started.");
      callbacks.onCancel();
    });
  }

  // Evaluation runs answer 409 with a "needs" payload when a dependency is missing. Ask once, then retry the same
  // request with the native fetch so a failed check cannot loop back into this prompt. Training handles its own 409.
  var nativeFetch = window.fetch.bind(window);
  var GATED = /\/api\/(?:evaluations(?:\/suite)?|chat(?:\/stream)?)$/;
  window.fetch = function (input, init) {
    var url = typeof input === "string" ? input : (input && input.url) || "";
    var method = String((init && init.method) || (input && input.method) || "GET").toUpperCase();
    var pending = nativeFetch(input, init);
    if (method !== "POST" || !GATED.test(url)) {
      return pending;
    }
    return pending.then(function (response) {
      if (response.status !== 409) {
        return response;
      }
      return response.clone().json().then(function (data) {
        var needs = data && data.needs;
        if (!needs || typeof needs.feature !== "string") {
          return response;
        }
        return new Promise(function (resolve) {
          ensure(needs.feature, {
            title: "Install what this run needs",
            onReady: function () { resolve(nativeFetch(input, init)); },
            onCancel: function () { resolve(response); }
          });
        });
      }, function () { return response; });
    });
  };

  window.ForgeDeps = { ensure: ensure };
})();
