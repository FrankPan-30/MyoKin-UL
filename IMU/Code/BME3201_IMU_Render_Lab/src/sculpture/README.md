# Sculpture renderer

The sculpture is the local asset supplied with **BME3201 Motion Lab v1.12.0**, copied from
`src/assets/upper-body-sculpture.bin`. The source project remains unchanged.

- SHA-256: `2db66548fc47786ccfcdd8910cfc6b64ef521ba70164d138772bb046cf017b37`
- Original binary: 809,499 bytes; 15,479 vertices; 30,050 triangles.
- Original appearance: vertex colour, physical alabaster material, deterministic 256² bump/roughness maps, studio lighting. No online assets.
- Original anatomy: headless torso, one complete bent arm/hand and opposite shoulder stump. Hardware, straps and electrodes are excluded.

## Rig and coordinates

`rig.ts` holds authored illustration landmarks and smooth shoulder/elbow weights (`sculpture-rig/v1`).
The source has no skeleton; these landmarks are engineering illustration parameters, not anatomical measurements.
Positions use one uniform scale of 0.18. Limb lengths come from this rig; `src/pose/poseConfig.ts` is untouched.

Native source Y-up, +Z anterior becomes domain `[z,x,y]`, then the existing proper domain→Three mapping `[x,z,-y]`.
For the left arm, reflect native X and repair winding/normals; never reflect a quaternion.
Upper/forearm bind frames use their distal axis and elbow plane. Source elbow bend is not assumed to be zero or exactly 90°.

Three bones share a single indexed surface with weights summing to one. Material groups only control stale-region appearance;
they do not cut the mesh. Hand/fingers are rigidly weighted to the forearm. There is no independent wrist/finger measurement.
The source bind shape is recovered by inverse-bind matrices. At runtime the already calibrated absolute segment quaternions
become bone world orientations; local rotations use inverse(parent world) × child world. Sensor offsets are not applied again.
Arc anchors use the same sculpture FK as the bones; angle **values** remain the existing domain calculation.

## Display-only loss handling

Live caches last valid segment poses within one reference/side/source/clock epoch. Missing parents also mark dependent regions stale.
Replay uses timestamp-indexed previous real observations, so seeking directly into a gap never reuses a future visited frame.
Acquisition clock metadata prevents retaining poses across device segments. If a later segment has no matching body reference,
the renderer stays empty and reports the missing reference. A legacy pose-only file has no extra clock information to infer.

Retained regions are grey/translucent and explicitly labelled. Original pose frames, metrics, saved samples and exports never
receive retained quaternions. Numerical values remain missing and curves break at gaps. Asset/WebGL errors offer the original
simple renderer as an error-only fallback. Geometry, material, texture, skeleton and PMREM resources are disposed on unmount.

## Forearm rotation v1

Implemented outside `src/pose` in `imu/forearmRotation.ts`:

1. Use the explicit saved neutral and resolved offsets to obtain the calibrated reference relative quaternion `R0`.
2. Compute `R = inverse(qUpper) × qFore`, then `D = inverse(R0) × R`.
3. Project `D` onto the reference forearm's local distal axis `[0,0,-1]` for swing–twist decomposition.
4. Report an anatomical-side-adjusted signed angle in **(-180°, 180°]**, pronation positive.

This is an **estimated reference-relative axial rotation for debugging**, not a validated absolute clinical pronation measurement.
Body-reference renewal changes its zero. Missing segments, absent explicit neutral, and a degenerate 180° swing return null.
Offsets-only legacy calibration is not used to invent a neutral. MATLAB fixture/unverified CSV conversion templates are not
treated as a measured body neutral; their new rotation indicator remains missing. Shared world rotation cancels, but six-axis heading drift,
mount movement and arbitrary mixed-axis motion remain limitations.

Cards, the separate signed strip under Angles, and replay share the existing device time axis. Live values use native IMU rows;
trace rendering may decimate within continuous runs, after checking every missing observation/wrap. Native recordings are untouched.
Clock/reference changes clear the live trace. Legacy recordings with explicit neutral support the same calculation. No new export
columns or schema fields are introduced: all inputs required to reproduce the metric already exist in the record.
