"use strict";
document.documentElement.classList.add("js");
const menuButton = document.querySelector(".menu-toggle");
const menu = document.getElementById("site-nav");
const compactViewport = window.matchMedia("(max-width: 760px)");
function setMenu(open, restoreFocus = false) {
  menu.classList.toggle("is-open", open);
  menuButton.setAttribute("aria-expanded", String(open));
  menuButton.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  if (restoreFocus) menuButton.focus();
}
menuButton.hidden = false;
menuButton.addEventListener("click", () => setMenu(menuButton.getAttribute("aria-expanded") !== "true"));
menu.addEventListener("click", event => {
  if (event.target.closest("a") && compactViewport.matches) setMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.classList.contains("is-open")) setMenu(false, true);
});
document.addEventListener("click", event => {
  if (!event.target.closest(".site-header") && menu.classList.contains("is-open")) setMenu(false);
});
compactViewport.addEventListener("change", () => setMenu(false));

const stageTabs = [...document.querySelectorAll("[data-stage]")];
function selectStage(tab, moveFocus = false) {
  stageTabs.forEach(item => {
    const active = item === tab;
    item.setAttribute("aria-selected", String(active));
    item.tabIndex = active ? 0 : -1;
    document.getElementById(item.getAttribute("aria-controls")).hidden = !active;
  });
  if (moveFocus) tab.focus();
}
const stageTabList = document.querySelector(".stage-tabs");
stageTabList.hidden = false;
selectStage(stageTabs[0]);
function updateTabOrientation() {
  stageTabList.setAttribute("aria-orientation", compactViewport.matches ? "horizontal" : "vertical");
}
compactViewport.addEventListener("change", updateTabOrientation);
updateTabOrientation();
stageTabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectStage(tab));
  tab.addEventListener("keydown", event => {
    let target;
    if (["ArrowRight", "ArrowDown"].includes(event.key)) target = (index + 1) % stageTabs.length;
    if (["ArrowLeft", "ArrowUp"].includes(event.key)) target = (index - 1 + stageTabs.length) % stageTabs.length;
    if (event.key === "Home") target = 0;
    if (event.key === "End") target = stageTabs.length - 1;
    if (target !== undefined) { event.preventDefault(); selectStage(stageTabs[target], true); }
  });
});

const navLinks = [...menu.querySelectorAll('a[href^="#"]')];
if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      navLinks.forEach(link => {
        if (link.hash === "#" + entry.target.id) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      });
    });
  }, {rootMargin: "-20% 0px -60% 0px"});
  navLinks.forEach(link => { const section = document.querySelector(link.hash); if (section) observer.observe(section); });
}
let scrollPending = false;
function updateProgress() {
  const distance = document.documentElement.scrollHeight - window.innerHeight;
  const progress = distance > 0 ? Math.max(0, Math.min(100, window.scrollY / distance * 100)) : 0;
  document.documentElement.style.setProperty("--progress", progress + "%");
  scrollPending = false;
}
window.addEventListener("scroll", () => {
  if (!scrollPending) { scrollPending = true; window.requestAnimationFrame(updateProgress); }
}, {passive: true});
window.addEventListener("resize", updateProgress);
updateProgress();
