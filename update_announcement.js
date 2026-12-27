/* Forge update announcement: accessible release card with Gemini-generated artwork.
 * The card appears once per release. Dismissing it stores the displayed version.
 * User-visible copy is inserted with textContent.
 */
(function () {
  "use strict";
  if (window.__forgeAnnouncement) return;
  window.__forgeAnnouncement = true;

  var VERSION = "0.8.5";
  var STORAGE_KEY = "forge.announcedVersion.artwork";
  var SHOW_DELAY_MS = 900;
  var ITEMS = [
    "Official benchmark reports: export completed runs as Forge-branded, SHA-256-stamped PDF reports.",
    "Reports include the Forge version, anonymous installation tag, run details, benchmark metrics, timestamps, and integrity metadata.",
    "Benchmark reporting and evaluation reliability fixes.",
    "Small interface, accessibility, and responsive-layout improvements."
  ];

  function alreadySeen() {
    try { return localStorage.getItem(STORAGE_KEY) === VERSION; } catch (_) { return false; }
  }
  function remember() {
    try { localStorage.setItem(STORAGE_KEY, VERSION); } catch (_) { /* storage unavailable: card may return */ }
  }
  function build() {
    var card = document.createElement("section");
    card.id = "forge-announcement";
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-modal", "false");
    card.setAttribute("aria-labelledby", "forge-announcement-title");
    card.style.cssText = [
      "position:fixed", "left:16px", "bottom:16px", "z-index:2147483000",
      "width:min(390px,calc(100vw - 32px))", "max-height:calc(100vh - 32px)",
      "overflow-y:auto", "box-sizing:border-box", "background:#fff", "color:#1a1d1a",
      "border:1px solid #dce2da", "border-radius:14px",
      "box-shadow:0 12px 36px rgba(25,30,25,.18)", "padding:16px 18px",
      "font:13px/1.5 system-ui,-apple-system,sans-serif"
    ].join(";");
    var artwork = document.createElement("img");
    artwork.src = "/assets/Gemini_Generated_Image.jpeg";
    artwork.alt = "Gemini-generated Forge artwork";
    artwork.style.cssText = "display:block;width:100%;height:132px;object-fit:cover;object-position:center;border-radius:9px;margin:0 0 13px";
    artwork.addEventListener("error", function () { artwork.hidden = true; });
    var head = document.createElement("div");
    head.style.cssText = "display:flex;align-items:center;gap:12px;margin-bottom:10px";
    var logo = document.createElement("img");
    logo.src = "/assets/forge-logo.png";
    logo.alt = "Forge";
    logo.style.cssText = "width:40px;height:40px;object-fit:contain;flex:none";
    var titles = document.createElement("div");
    titles.style.cssText = "min-width:0;flex:1";
    var title = document.createElement("div");
    title.id = "forge-announcement-title";
    title.style.cssText = "font-weight:750;font-size:15px;letter-spacing:-.02em";
    title.textContent = "Forge v" + VERSION;
    var sub = document.createElement("div");
    sub.style.cssText = "color:#5b6259;font-size:11px";
    sub.textContent = "Current release · What's new";
    titles.append(title, sub);
    head.append(logo, titles);
    var list = document.createElement("ul");
    list.style.cssText = "margin:0 0 14px;padding-left:18px";
    ITEMS.forEach(function (copy) {
      var item = document.createElement("li");
      item.style.cssText = "margin:0 0 6px";
      item.textContent = copy;
      list.append(item);
    });
    var footer = document.createElement("div");
    footer.style.cssText = "display:flex;justify-content:flex-end;padding-top:2px";
    var button = document.createElement("button");
    button.type = "button";
    button.textContent = "Got it";
    button.style.cssText = "padding:7px 16px;border-radius:8px;border:1px solid #1a1d1a;background:#1a1d1a;color:#fff;font:inherit;font-size:12px;font-weight:650;cursor:pointer";
    footer.append(button);
    function dismiss() {
      remember();
      document.removeEventListener("keydown", onKey);
      if (card.parentNode) card.parentNode.removeChild(card);
    }
    function onKey(event) { if (event.key === "Escape") dismiss(); }
    button.addEventListener("click", dismiss);
    document.addEventListener("keydown", onKey);
    card.append(artwork, head, list, footer);
    return { card: card, button: button };
  }
  function show() {
    if (alreadySeen() || document.getElementById("forge-announcement")) return;
    var announcement = build();
    document.body.appendChild(announcement.card);
    announcement.button.focus({ preventScroll: true });
  }
  function start() { window.setTimeout(show, SHOW_DELAY_MS); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
