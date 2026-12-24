"use strict";
// Colours, studio light and surfaces: glossy beads, thin glass, copper, enamel.
(() => {
  const D = (globalThis.Distiller ??= {});
  const T = globalThis.THREE, C = D.colours;
  const blend = (a, b, t) => new T.Color(a).lerp(new T.Color(b), t);

  // A photo studio built from glowing panels, turned into an environment map once.
  // Glass gets its own version with the walls off, so it shows clean window shapes and no fog.
  function studio(renderer, { forGlass = false } = {}) {
    const room = new T.Scene(), { r, g, b } = new T.Color(C.ground), dim = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.18;   // a dark ground
    const panel = (color, power, w, h, x, y, z) => {
      const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(color).multiplyScalar(power), side: T.DoubleSide }));
      m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
      return m;
    };
    const shell = new T.Mesh(new T.SphereGeometry(30, 48, 32), new T.ShaderMaterial({
      side: T.BackSide,
      uniforms: { a: { value: new T.Color(C.ground) }, b: { value: blend("#fff", C.ground, dim ? 0.6 : 0.18) } },
      vertexShader: "varying vec3 d; void main(){ d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
      fragmentShader: "varying vec3 d; uniform vec3 a, b; void main(){ float up = smoothstep(-.15, .9, d.y); vec3 c = mix(a * .82, b * 1.05, up); c *= mix(1., .55, smoothstep(.2, 1., d.z) * (1. - up)); gl_FragColor = vec4(c, 1.); }",
    }));
    if (forGlass) {
      room.background = new T.Color(0);
      panel("#ffffff", 7, 6, 9, -13, 10, 10);   // window, upper left
      panel(blend("#fff", C.ground, 0.2), 2.6, 2.2, 15, 17, 6, 7); // tall strip, right
      panel(blend("#fff", C.ground, 0.2), 1.6, 2, 12, -17, 5, -3); // thin strip, left edge
    } else {
      room.add(shell);
      panel("#ffffff", 9, 9, 12, -13, 11, 9);   // key softbox, upper left
      panel(blend("#fff", C.ground, 0.3), 4.5, 3, 16, 17, 5, 5);   // tall strip, right
      panel("#ffffff", 3.2, 16, 9, 0, 20, -3);  // overhead
      if (dim) {                                // light the edges against a dark ground, darken them against a light one
        panel(blend("#fff", C.ground, 0.6), 2.4, 4, 13, -16, 4, -9);
        panel("#fff3e8", 3, 5, 10, 13, 7, -12);
      } else {
        panel(blend("#000", C.shade, 0.35), 1, 7, 20, -15, 3, -9);
        panel(blend("#000", C.shade, 0.35), 1, 6, 20, 17, 3, -8);
        panel("#fff3e8", 3, 3.5, 9, 9, 9, -14);
      }
      panel(blend("#000", C.shade, 0.3), 1, 9, 18, 7, 0, 22);     // dark flag behind the camera, gives metal its contrast
      panel(blend("#000", C.shade, 0.72), 1, 5, 14, -22, 1, 4);
    }
    const pmrem = new T.PMREMGenerator(renderer);
    const target = pmrem.fromScene(room, forGlass ? 0.006 : 0.012, 0.1, 60, { size: 512 });
    room.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    pmrem.dispose();
    return target.texture;
  }

  const LIGHT = new T.Vector3(-4.2, 8.5, 5.2).normalize(); // towards the key light

  // ---------- beads ----------

  const BEAD_VERTEX_HEAD = `#include <common>
    attribute vec4 aBead;
    #ifndef DEPTH_ONLY
      attribute vec3 aTint; attribute vec4 aShade;
      varying vec3 vTint; varying vec4 vShade; varying vec3 vOut;
    #endif`;
  const BEAD_VERTEX_BODY = `vec3 transformed = position * aBead.w + aBead.xyz;
    #ifndef DEPTH_ONLY
      vTint = aTint; vShade = vec4(mat3(modelMatrix) * aShade.xyz, aShade.w); vOut = mat3(modelMatrix) * position;
    #endif`;

  function beadMaterial() {
    const m = new T.MeshPhysicalMaterial({ roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.045, envMapIntensity: 1 });
    m.onBeforeCompile = (s) => {
      s.vertexShader = s.vertexShader.replace("#include <common>", BEAD_VERTEX_HEAD).replace("#include <begin_vertex>", BEAD_VERTEX_BODY);
      s.fragmentShader = s.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vTint; varying vec4 vShade; varying vec3 vOut;")
        .replace("#include <color_fragment>", "diffuseColor.rgb = vTint;")
        .replace("#include <normal_fragment_begin>", `#include <normal_fragment_begin>
          // on the rim of a bead the normal can tip past the edge, which would leave dark specks
          vec3 toEye = normalize(vViewPosition);
          normal = normalize(normal + toEye * max(0., .12 - dot(normal, toEye)));
          nonPerturbedNormal = normal;`)
        .replace("#include <aomap_fragment>", `
          // contact shade from crowding neighbours, tinted by the beads' own colour bouncing around
          vec3 out3 = normalize(vOut), away = inverseTransformDirection(reflect(-geometryViewDir, geometryNormal), viewMatrix);
          float shut = clamp(vShade.w * .72 + dot(out3, vShade.xyz) * 1.9, 0., 1.);
          float hidden = clamp(vShade.w * .7 + dot(away, vShade.xyz) * 2.6, 0., 1.); // what the mirror direction sees
          vec3 bounce = pow(vec3(1. - shut * .95), 1.15 - .5 * vTint);
          reflectedLight.indirectDiffuse *= bounce;
          // light that went in on the lit side glows on the far side, as in amber (white beads stay solid)
          float through = clamp(.5 - .5 * dot(out3, vec3(${LIGHT.toArray().map((v) => v.toFixed(4)).join()})), 0., 1.);
          reflectedLight.indirectDiffuse += vTint * vTint * (1. - min(vTint.r, min(vTint.g, vTint.b))) * through * through * (1. - shut * .7) * 2.;
          reflectedLight.directDiffuse *= mix(vec3(1.), bounce, .6);
          reflectedLight.indirectSpecular *= 1. - hidden;
          clearcoatSpecularIndirect *= 1. - hidden * .96;
          clearcoatSpecularIndirect += vTint * hidden * .12;  // neighbours mirrored in the gloss`);
    };
    return m;
  }
  function beadDepthMaterial() {
    const m = new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking });
    m.onBeforeCompile = (s) => {
      s.vertexShader = "#define DEPTH_ONLY\n" + s.vertexShader.replace("#include <common>", BEAD_VERTEX_HEAD).replace("#include <begin_vertex>", BEAD_VERTEX_BODY);
    };
    return m;
  }

  // ---------- glass ----------

  let glassLight = null;
  const lightGlass = (renderer) => { glassLight = studio(renderer, { forGlass: true }); };

  // Thin glass without a refraction pass: clear when you look straight through it, denser and tinted where the wall
  // turns away, with the studio reflected on top. Glass covers a lot of the screen, four layers deep, so it has a shader
  // of its own that works out nothing else.
  const GLASS_VERTEX = `
    varying vec3 vNormal, vEye;
    void main() {
      #include <beginnormal_vertex>
      #include <defaultnormal_vertex>
      #include <begin_vertex>
      #include <project_vertex>
      vNormal = transformedNormal; vEye = -mvPosition.xyz;
    }`;
  const GLASS_FRAGMENT = `
    #include <common>
    #include <envmap_common_pars_fragment>
    uniform vec3 uTint, uSun; uniform float uDensity, uThick, uShine;
    varying vec3 vNormal, vEye;
    void main() {
      vec3 n = normalize(vNormal), eye = normalize(vEye), turn = max(abs(dFdx(n)), abs(dFdy(n)));
      float facing = saturate(dot(n, eye)), rough = min(.045 + max(max(turn.x, turn.y), turn.z), 1.);    // a tight curve blurs what it mirrors
      vec3 away = transformDirectionByInverseViewMatrix(reflect(-eye, n), viewMatrix);
      vec4 r = rough * vec4(-1., -.0275, -.572, .022) + vec4(1., .0425, 1.04, -.04);
      float edge = min(r.x * r.x, exp2(-9.28 * facing)) * r.x + r.y, mirror = .0426 * (r.z - 1.04 * edge) + 1.04 * edge + r.w;
      vec3 glint = textureLod(envMap, away, roughnessToMip(rough)).rgb;
      float a2 = pow4(rough), d = (.5 + .5 * dot(away, vec3(${LIGHT.toArray().map((v) => v.toFixed(4)).join()}))) * (a2 - 1.) + 1.;
      glint = (glint + uSun * a2 / (12.57 * d * d * max(facing, .1))) * mirror * uShine;                  // the studio, and the lamp
      float wall = (1. - exp(-uThick / max(facing, .03))) * uDensity;
      gl_FragColor = vec4(glint, wall + (1. - wall) * min(.6, glint.g * .5));
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      gl_FragColor.rgb += uTint * wall;
    }`;
  function glassMaterial({ tint = C.glass, density = 0.55, thickness = 0.055, side = T.FrontSide, shine = 1 } = {}) {
    const m = new T.ShaderMaterial({
      vertexShader: GLASS_VERTEX, fragmentShader: GLASS_FRAGMENT, side, transparent: true, depthWrite: false,
      blending: T.CustomBlending, blendEquation: T.AddEquation, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor,
      uniforms: {
        envMap: { value: glassLight }, uSun: { value: new T.Color("#fff3ea").multiplyScalar(2.2) },
        uTint: { value: new T.Color(tint).convertLinearToSRGB() }, uDensity: { value: density }, uThick: { value: thickness }, uShine: { value: shine },
      },
    });
    m.envMap = glassLight;                                    // tells three.js how the reflection is stored
    return m;
  }

  // The table top is the page itself. These patches only add the baked shade, and the light that
  // falls through the glass, on top of whatever colour the page has.
  function floor(set) {
    const { x, z, w, d, image } = D.floorlight[set];
    const map = new T.Texture(), img = new Image();
    img.onload = () => { map.image = img; map.needsUpdate = true; m.visible = true; };
    const m = new T.Mesh(new T.PlaneGeometry(w, d), new T.ShaderMaterial({
      uniforms: { map: { value: map }, shade: { value: new T.Color(C.shade).convertLinearToSRGB() }, glow: { value: new T.Color(C.glow).convertLinearToSRGB() } },
      vertexShader: "varying vec2 at; void main(){ at = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
      fragmentShader: `varying vec2 at; uniform sampler2D map; uniform vec3 shade, glow;
        void main(){
          float b = pow(texture2D(map, at).r, 1. / .7) * 1.4;
          float dark = clamp((.985 - b) * .95, 0., .9), lit = clamp((b - 1.015) * 2., 0., .6);
          gl_FragColor = vec4(shade * dark + glow * lit, dark + lit);
        }`,
      transparent: true, depthWrite: false, blending: T.CustomBlending, blendEquation: T.AddEquation, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor,
    }));
    m.rotation.x = -Math.PI / 2; m.position.set(x, 0, z); m.renderOrder = -1; m.visible = false;
    img.src = image;
    return m;
  }

  const copper = () => new T.MeshPhysicalMaterial({ color: C.copper, metalness: 1, roughness: 0.17, envMapIntensity: 1.1, clearcoat: 0.3, clearcoatRoughness: 0.06 });
  const enamel = (color = C.enamel) => new T.MeshPhysicalMaterial({ color, roughness: 0.55, clearcoat: 1, clearcoatRoughness: 0.08 });

  D.looks = { LIGHT, studio, lightGlass, floor, beadMaterial, beadDepthMaterial, glassMaterial, copper, enamel };
})();
