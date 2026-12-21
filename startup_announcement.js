/* Forge v0.8 startup announcement. Shown on each fresh app load. */
(function () {
  "use strict";

  function showAnnouncement() {
    if (!document.body || document.getElementById("forge-v08-announcement")) return;

    var style = document.createElement("style");
    style.textContent = [
      "#forge-v08-announcement{position:fixed;inset:0;z-index:2147483600;display:grid;place-items:center;padding:20px;background:rgba(17,20,18,.48);backdrop-filter:blur(5px);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}",
      "#forge-v08-announcement *{box-sizing:border-box}",
      "#forge-v08-announcement .f08-card{width:min(520px,100%);background:#fff;color:#191d1a;border:1px solid #e5e8e3;border-radius:16px;box-shadow:0 24px 80px rgba(0,0,0,.24);overflow:hidden}",
      "#forge-v08-announcement .f08-top{padding:26px 28px 20px;background:linear-gradient(135deg,#f7f8f5,#edf1eb);border-bottom:1px solid #e5e8e3}",
      "#forge-v08-announcement .f08-kicker{font-size:10px;font-weight:750;letter-spacing:.16em;text-transform:uppercase;color:#68806d}",
      "#forge-v08-announcement h2{font-size:30px;letter-spacing:-.065em;line-height:1.05;margin:10px 0 0;font-weight:700}",
      "#forge-v08-announcement .f08-version{display:inline-block;margin-left:7px;padding:5px 8px;border-radius:6px;background:#e1e9df;color:#48634d;font-size:10px;letter-spacing:.02em;vertical-align:middle}",
      "#forge-v08-announcement .f08-body{padding:22px 28px 26px}",
      "#forge-v08-announcement .f08-label{font-size:10px;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:#929992;margin-bottom:14px}",
      "#forge-v08-announcement .f08-item{display:grid;grid-template-columns:30px 1fr;gap:12px;padding:12px 0;border-top:1px solid #eff1ed}",
      "#forge-v08-announcement .f08-num{width:27px;height:27px;border:1px solid #e4e8e1;border-radius:8px;display:grid;place-items:center;color:#647768;font:11px ui-monospace,monospace}",
      "#forge-v08-announcement .f08-title{font-size:13px;font-weight:700;margin:1px 0 4px}",
      "#forge-v08-announcement .f08-copy{font-size:12px;line-height:1.55;color:#747c75}",
      "#forge-v08-announcement .f08-footer{display:flex;justify-content:flex-end;padding-top:20px}",
      "#forge-v08-announcement button{border:0;border-radius:8px;padding:10px 17px;background:#202522;color:#fff;font-size:12px;font-weight:650;cursor:pointer}",
      "#forge-v08-announcement button:hover{background:#39413b}",
      "#forge-v08-announcement button:focus-visible{outline:3px solid #9db6a0;outline-offset:3px}",
      "@media(max-width:520px){#forge-v08-announcement .f08-top{padding:22px}#forge-v08-announcement .f08-body{padding:18px 22px 22px}#forge-v08-announcement h2{font-size:26px}}"
    ].join("\n");
    document.head.appendChild(style);

    var overlay = document.createElement("div");
    overlay.id = "forge-v08-announcement";
    overlay.setAttribute("role", "presentation");
    var card = document.createElement("section");
    card.className = "f08-card";
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-modal", "true");
    card.setAttribute("aria-labelledby", "forge-v08-title");
    card.innerHTML =
      '<div class="f08-top"><div class="f08-kicker">Forge release announcement</div>' +
      '<h2 id="forge-v08-title">Introducing Forge <span class="f08-version">v0.8</span></h2></div>' +
      '<div class="f08-body"><div class="f08-label">What’s new</div>' +
      '<div class="f08-item"><div class="f08-num">01</div><div><div class="f08-title">Ternary 2.0</div><div class="f08-copy">Network optimizers and improved compression.</div></div></div>' +
      '<div class="f08-item"><div class="f08-num">02</div><div><div class="f08-title">Continued Pretraining (CPT)</div><div class="f08-copy">Improved memory management helps prevent system crashes and memory overload.</div></div></div>' +
      '<div class="f08-item"><div class="f08-num">03</div><div><div class="f08-title">Benchmarks</div><div class="f08-copy">Introducing the new OpenAI GDPVAL benchmark.</div></div></div>' +
      '<div class="f08-footer"><button type="button" id="forge-v08-dismiss">Continue to Forge</button></div></div>';
    overlay.appendChild(card);
    document.body.appendChild(overlay);

    var closeButton = card.querySelector("#forge-v08-dismiss");
    function close() {
      document.removeEventListener("keydown", onKey, true);
      overlay.remove();
      style.remove();
    }
    function onKey(event) {
      if (event.key === "Escape") {
        event.preventDefault();
        close();
      } else if (event.key === "Tab") {
        event.preventDefault();
        closeButton.focus();
      }
    }
    closeButton.addEventListener("click", close);
    document.addEventListener("keydown", onKey, true);
    closeButton.focus();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", showAnnouncement, { once: true });
  } else {
    showAnnouncement();
  }
})();
