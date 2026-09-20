# RUNTIME_DIAGNOSIS.md

- diag_id: `dg_step_b2`  started: `2026-09-20T11:59:22.312076+00:00`
- host=`veerendhra`  torch=2.14.0+cu126  cuda=True  gpu=NVIDIA GeForce RTX 3060 Laptop GPU
- wall_seconds=2.10
- stage_seconds:
    - `fetch_one_batch`: 1.423
    - `forward`: 0.340
    - `loss`: 0.001
    - `backward`: 0.308
    - `optimizer_step`: 0.017

## sample rows

- `R8346860_oil_00000.tif` tiff exists=True bytes=41552591
- `R8346860_oil_00003.tif` tiff exists=True bytes=41274551
- `R8346860_oil_00004.tif` tiff exists=True bytes=41316236
- `R8346860_oil_00006.tif` tiff exists=True bytes=41467971
- `R8346860_oil_00009.tif` tiff exists=True bytes=41899089
- `R8346860_oil_00010.tif` tiff exists=True bytes=41911474
- `R8346860_oil_00007.tif` tiff exists=True bytes=41857591
- `R8346860_oil_00204.tif` tiff exists=True bytes=42853508

## Interpretation

Single-batch trace completed: the data path decodes, collates, and runs one full forward/loss/backward/optimizer step through the exact trainer objects. Any remaining epoch-1 stall is not in this pipeline; the tiny overfit gate still requires the actual 25-epoch tiny training run.
