# Real-Time Boolean Cutting

[![Real-Time Boolean Cutting](docs/thumbnail.png)](https://berkyesildurak.com/experiments/boolean-cutting)

Interactive fruit slicing with live boolean cuts and layered procedural interiors.

A cutter shape (sphere, cube, cone, torus or pyramid) carves a fruit live, with no mesh rebuilding. Five fruits share one mesh and one cut: watermelon, orange, kiwi, pomegranate and strawberry. Runs on phones too.

**Demo:** [Live demo scenes](https://berkyesildurak.com/experiments/boolean-cutting)

## Technical notes

**Libraries:** three.js 0.169, esbuild (single-file build). Textures prepared with Blender and Python.

**Techniques**
- Every cutter is an exact signed distance function. The fruit's skin discards each pixel that falls inside the cutter, and the cutter's inner surface is drawn as the cut face wherever it lies inside the fruit, trimmed at the exact skin triangle so the lip never cracks.
- The cut face is shaded by depth below the skin, which stacks the real anatomy: rind, pith and flesh, plus segments, seed shells and aril chambers placed in 3D so they stay fixed as the cutter moves.
- Triplanar texture projection (no UVs) so any cut angle looks right, with a bevel-style normal blend to round the edges.
- Mobile path: dedicated shader variants per fruit and cutter, noise read from a baked 3D texture, and resolution that adapts while you drag.
