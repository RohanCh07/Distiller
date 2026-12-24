# Distiller website

One page, plain HTML, CSS and JavaScript, no build step. Open `index.html` by double click, or put this folder on any static host.

The 3D set is a still. Every bead is one of the 1,959 Banking77 test requests: amber ones the small model answered, cream ones it passed to the big model, red ones it got wrong.

## Where things are

| File | What it holds |
|---|---|
| `index.html` | All the words, the two batch labels and the install commands |
| `site.css` | Colours and type at the top, then one block per section, then phones, then the picture version |
| `js/colours.js` | Hands the colours at the top of `site.css` to the 3D set |
| `js/data.js` | The test results behind the rack, the dial and every number that moves |
| `js/page.js` | Scrolling, the opening, the five steps and their lines, the blade, the labels, the receipt, the buttons |
| `js/stage.js` | The camera shots, the light, and drawing less on slow machines |
| `js/flow.js`, `js/physics.js` | The still at work, and the bead physics |
| `js/cut.js` | The rack of test tubes |
| `js/shapes.js`, `js/parts.js`, `js/looks.js`, `js/labels.js` | Outlines, models, materials, printed labels |
| `js/resting.js`, `js/floorlight.js` | Worked out ahead of time: where beads rest, and the light on the table |

## Changing it

- **Words:** edit `index.html`. The camera moves to fit whatever room the text leaves, and the house rules stretch to the width of the page.
- **The opening:** the letters s, t, i, l, l of the giant name are packed with beads (`letters` in `js/page.js`), and those beads jump into the pot (`spell` and `jumpStep` in `js/flow.js`). On a phone they pour out of the name instead.
- **The five steps:** each word acts out what it says. Its act is a rule in `site.css` (`.word.fill` and so on), driven by one number, `--p`, that goes from 0 to 1. `PARTS` in `js/page.js` says where its line points, and `data-near` names the closer look in `SHOTS`.
- **Type:** Fraunces, heavy and soft, for the one loud thing on each screen. Hanken Grotesk for everything that explains. Martian Mono for code only. They are `--display`, `--face` and `--code` at the top of `site.css`. The labels and the dial in the 3D set use them too (`js/labels.js`).
- **Colours:** the list at the top of `site.css`. The page and the 3D set both use it. After a change, run `npm run pictures` in `tools/`, and put the ground colour in `theme-color` in `index.html` and in `img/mark.svg`.
- **A new test run:** put its numbers in `js/data.js` (`BATCHES` holds the two labels), run `npm run beads` and `npm run pictures` in `tools/`, then update the same numbers in the words of `index.html`. The pot and the rack have room for about 2,000 requests.
- **Where the camera stands:** `SHOTS` in `js/stage.js`.

## Before it goes live

Link previews need a full address. In `index.html`, change `img/share.jpg` in the `og:image` line to `https://your-address/img/share.jpg`.

## What people see on weak machines

The page measures its own speed and lowers the detail step by step. Later it tries the better look once more. When even the lowest detail isn't enough, it stops moving between shots. Without WebGL, or without JavaScript, the same page shows pictures of the set. People who ask their system for less motion get still shots.

## Tools

Only needed to change the 3D set itself. In `tools/`, run `npm install`, then:

| Command | What it does |
|---|---|
| `npm run beads` | Drops the beads into every vessel again and saves where they rest |
| `npm run light` | Path-traces the light on the table. Needs Python with `bpy numpy pillow scipy` |
| `npm run pictures` | Retakes the pictures, the link preview and the phone icon. Run `npx playwright install chromium` once first |
| `npm run three` | Rebuilds `js/three.min.js` with only the parts named in `three-entry.js` |

## Licences

[three.js](https://threejs.org) is MIT. The fonts, Fraunces, Hanken Grotesk and Martian Mono, are under the SIL Open Font License (`fonts/OFL.txt`).
