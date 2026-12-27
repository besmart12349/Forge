/* Forge update announcement: a card with the Gemini-generated Forge artwork.
 * It is shown once per version. Dismissing it stores the version in localStorage, so it returns
 * only with the next version. All text is inserted with textContent.
 */
(function () {
  "use strict";
  if (window.__forgeAnnouncement) return;
  window.__forgeAnnouncement = true;

  var VERSION = "0.8.1";
  var STORAGE_KEY = "forge.announcedVersion.artwork";
  var SHOW_DELAY_MS = 900; // lets the startup splash finish before the card appears
  var ITEMS = [
    "Claude desktop MCP server: Claude can drive the local Forge app.",
    "FMT (Full Model Training): build a literal model from a kernel and train it from scratch.",
    "Ternary 2.0: ternary model exports.",
    "Bug fixes and stability improvements."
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
    card.setAttribute("aria-labelledby", "forge-announcement-title");
    card.style.cssText = [
      "position:fixed", "left:16px", "bottom:16px", "z-index:2147483000",
      "width:min(380px,calc(100vw - 32px))", "box-sizing:border-box",
      "background:#fff", "color:#1a1d1a", "border:1px solid #dce2da", "border-radius:14px",
      "box-shadow:0 12px 36px rgba(25,30,25,.18)", "padding:16px 18px",
      "font:14px/1.45 system-ui,-apple-system,sans-serif"
    ].join(";");

    var artwork = document.createElement("img");
    artwork.src = "/assets/Gemini_Generated_Image.jpeg";
    artwork.alt = "Gemini-generated Forge artwork";
    artwork.style.cssText = "display:block;width:100%;height:132px;object-fit:cover;border-radius:9px;margin:0 0 13px";

    var head = document.createElement("div");
    head.style.cssText = "display:flex;align-items:center;gap:12px;margin-bottom:10px";

    var logo = document.createElement("img");
    logo.src = "/assets/forge-logo.png";
    logo.alt = "Forge";
    logo.style.cssText = "width:40px;height:40px;object-fit:contain;flex:none";

    var titles = document.createElement("div");
    var title = document.createElement("div");
    title.id = "forge-announcement-title";
    title.style.cssText = "font-weight:700;font-size:15px";
    title.textContent = "Forge v" + VERSION + " is here";
    var sub = document.createElement("div");
    sub.style.cssText = "color:#5b6259;font-size:12px";
    sub.textContent = "What's new";
    titles.append(title, sub);
    head.append(logo, titles);

    var list = document.createElement("ul");
    list.style.cssText = "margin:0 0 14px;padding-left:18px";
    ITEMS.forEach(function (text) {
      var item = document.createElement("li");
      item.style.cssText = "margin:0 0 4px";
      item.textContent = text;
      list.append(item);
    });

    var button = document.createElement("button");
    button.type = "button";
    button.textContent = "Got it";
    button.style.cssText = "float:right;padding:7px 16px;border-radius:8px;border:1px solid #1a1d1a;background:#1a1d1a;color:#fff;font:inherit;cursor:pointer";

    function dismiss() {
      remember();
      document.removeEventListener("keydown", onKey);
      if (card.parentNode) card.parentNode.removeChild(card);
    }
    function onKey(event) { if (event.key === "Escape") dismiss(); }

    button.addEventListener("click", dismiss);
    document.addEventListener("keydown", onKey);

    card.append(artwork, head, list, button);
    return card;
  }

  function show() {
    if (alreadySeen() || document.getElementById("forge-announcement")) return;
    document.body.appendChild(build());
  }

  function start() { window.setTimeout(show, SHOW_DELAY_MS); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
