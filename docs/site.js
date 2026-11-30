"use strict";

document.documentElement.classList.add("js-enabled");

const menuButton = document.querySelector(".menu-toggle");
const menu = document.querySelector("#site-nav");
const compactViewport = window.matchMedia("(max-width: 800px)");

function setMenu(open, restoreFocus = false) {
  menu.classList.toggle("is-open", open);
  menuButton.setAttribute("aria-expanded", String(open));
  menuButton.querySelector(".menu-label").textContent = open ? "Close" : "Menu";
  if (restoreFocus) menuButton.focus();
}

menuButton.hidden = false;
menuButton.addEventListener("click", () => {
  setMenu(menuButton.getAttribute("aria-expanded") !== "true");
});
menu.addEventListener("click", (event) => {
  if (event.target.closest("a") && compactViewport.matches) setMenu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menu.classList.contains("is-open")) setMenu(false, true);
});
document.addEventListener("click", (event) => {
  if (!event.target.closest(".site-header") && menu.classList.contains("is-open")) setMenu(false);
});
compactViewport.addEventListener("change", () => setMenu(false));

const copyStatus = document.querySelector("#copy-status");
document.querySelectorAll("[data-copy]").forEach((button) => {
  button.hidden = false;
  button.addEventListener("click", async () => {
    const code = document.getElementById(button.dataset.copy);
    copyStatus.textContent = "";
    try {
      await navigator.clipboard.writeText(code.textContent);
      copyStatus.textContent = "Command copied.";
      button.textContent = "Copied";
      window.setTimeout(() => { button.textContent = "Copy"; }, 1800);
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      copyStatus.textContent = "Command selected. Use your device’s copy action.";
    }
  });
});
