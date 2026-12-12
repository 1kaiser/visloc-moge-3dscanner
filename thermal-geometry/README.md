# `:thermal-geometry` (Kotlin Multiplatform: JVM / Android + WebAssembly `wasmJs`)

Shared calibrated HT-203U radiometric thermal alignment (`RGB_CALIB`, `DEPTH_F2_13DOF`, `F3` Sobel-NCC), MoGe-2 safe unprojection, LoopViM Sim(3)+grid-warp panoramic fusion, unlit `.glb` export, and binary radiometric `.ply` export.

## Build Targets

- `jvm()` — consumed directly by Android `:app` via `implementation(project(":thermal-geometry"))`.
- `wasmJs()` — compiled to an ES module + WebAssembly binary with Binaryen optimization and generated `.d.mts` TypeScript declarations (`outputModuleName = "thermal-geometry"`).

## Build & Test Commands

```bash
# Run shared KMP tests on both JVM and WebAssembly (Node.js)
./gradlew :thermal-geometry:jvmTest :thermal-geometry:wasmJsNodeTest

# Build production WebAssembly ES module bundle (.mjs + .wasm + .d.mts)
./gradlew :thermal-geometry:wasmJsProductionLibraryDistribution
```

Output directory:
`thermal-geometry/build/dist/wasmJs/productionLibrary/`
- `thermal-geometry.mjs` (ES module entry point with browser/Worker `fetch` and Node.js `fs` loading + named exports)
- `thermal-geometry.import-object.mjs` & `thermal-geometry.js-builtins.mjs` (Wasm GC + JS-string builtins runtime imports)
- `thermal-geometry.wasm` (Binaryen-optimized WebAssembly binary)
- `thermal-geometry.wasm.map` (Source map)
- `thermal-geometry.d.mts` (TypeScript declarations for `@JsExport` API)
- `package.json`

## JavaScript / Web Worker Usage Example

```js
import {
  getRgbCalibration,
  getDepthF2Calibration,
  safeUnprojectMoGeGltf,
  parseRawThermalU16,
  projectSingleViewThermal,
  exportMeshToGlb,
} from "./thermal-geometry/build/dist/wasmJs/productionLibrary/thermal-geometry.mjs";

const rgb = getRgbCalibration();
const f2 = getDepthF2Calibration();

// Unproject MoGe-2 point grid + mask + uint8 RGB
const unprojRef = safeUnprojectMoGeGltf(
  pointsF32, null, maskF32, 1.0, rgbUint8, 480, 640, false
);

// Parse unrotated 256x192 HT-203U .raw radiometric frame
const raw = parseRawThermalU16(rawUint8);

// Project single-view dual-tier thermal mesh & export GLB/PLY
const sv = projectSingleViewThermal(
  unprojRef, raw.tempC, true, 2, rgb.fx, rgb.cx, rgb.cy, rgb.k1, null, null
);
const glbBytes = exportMeshToGlb(
  sv.mesh.thOnlyPositions,
  sv.mesh.thOnlyColorsU8,
  sv.mesh.thOnlyIndices,
  sv.mesh.thOnlyNormals,
  "ThermalOnlyMesh",
  "visloc-moge-wasm",
  null,
  null
);
```
