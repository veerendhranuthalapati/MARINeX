# SIH26143 scientific limitations

1. **Detection:** Segmentation scores ≠ verified pollution probability without calibration studies.
2. **REAL_S1:** Open-cache scenes lack measured georeferencing; ops attribution requires geolocated products.
3. **Drift:** Baseline Lagrangian model omits full 3D oil weathering; windage α configurable, not universally validated.
4. **Environment:** Demo/CSV fixtures are synthetic; Harmony/OSC ar paths need credentials and connectivity.
5. **AIS:** Coverage gaps do not prove vessel absence; rankings are investigative leads only.
6. **Age:** Single-scene observations cannot infer spill age without additional temporal evidence.
7. **DARTIS / REAL_S1 / Synthetic:** Separate corpora — never merged for training or calibration in this platform layer.

All demo outputs carry `DEMO_DATA` or `SYNTHETIC_FIXTURE` provenance labels.