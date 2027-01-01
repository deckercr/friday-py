# Vendored libraries

## highlight.js 11.13.0

- Files: `highlight.min.js` (common-languages browser build), `highlight-dark.min.css` (the `github-dark` theme), `LICENSE` (BSD 3-Clause).
- Source: the official CDN build, npm package `@highlightjs/cdn-assets@11.13.0`, fetched from
  - https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.13.0/highlight.min.js
  - https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.13.0/styles/github-dark.min.css
  - https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.13.0/LICENSE

## three.js 0.170.0

- Files: `three/build/three.module.js`, `three/examples/jsm/loaders/GLTFLoader.js`, `three/examples/jsm/controls/OrbitControls.js`, `three/examples/jsm/utils/BufferGeometryUtils.js` (imported by GLTFLoader), `three/LICENSE` (MIT). In this version `three.module.js` is self-contained.
- Source: npm package `three@0.170.0`, fetched from https://cdn.jsdelivr.net/npm/three@0.170.0/ (same paths).

## @pixiv/three-vrm 3.6.1

- Files: `three-vrm/three-vrm.module.min.js`, `three-vrm/LICENSE` (MIT).
- Source: npm package `@pixiv/three-vrm@3.6.1`, fetched from
  - https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/lib/three-vrm.module.min.js
  - https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/LICENSE
- Imports only the bare specifier `three`; the page's import map points it at the vendored three.js.

## xterm.js 6.0.0 and addon-fit 0.11.0

- Files: `xterm/xterm.js`, `xterm/xterm.css`, `xterm/addon-fit.js`, `xterm/LICENSE` (MIT, the same for both).
- Source: npm packages `@xterm/xterm@6.0.0` (`lib/xterm.js`, `css/xterm.css`) and `@xterm/addon-fit@0.11.0` (`lib/addon-fit.js`), with the source map line taken out.
- No link or clipboard addon on purpose: what a program in Friday's box prints must not reach outside its screen.
