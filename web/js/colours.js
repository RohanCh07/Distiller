"use strict";
// The 3D set takes its colours from the list at the top of site.css, so one list colours the whole site.
(() => {
  const D = (globalThis.Distiller ??= {});
  const ONE = ["ground", "ink", "routine", "hard", "copper", "enamel", "glass", "shade", "glow", "print", "paper", "on-paper", "routine-print", "hard-print", "dial", "on-dial"];
  const MANY = ["routine-beads", "hard-beads", "wrong-beads"];
  const camel = (name) => name.replace(/-(.)/g, (_, c) => c.toUpperCase());

  D.colours = {};
  D.readColours = () => {
    const css = getComputedStyle(document.documentElement), read = (name) => css.getPropertyValue(`--${name}`).split(",").map((c) => c.trim());
    for (const name of ONE) D.colours[camel(name)] = read(name)[0];
    for (const name of MANY) D.colours[camel(name)] = read(name);
  };
  D.readColours();
})();
