# REAL_S1_V1 Dataset Validation Report

- generated: 2026-09-17T13:15:40+00:00
- dataset: REAL_S1_V1 (Zenodo Sentinel-1 pilot, K per class)

## 1. Archive integrity (md5 vs Zenodo + py7zr CRC test)

| archive | record | status | md5_ok | py7zr test |
|---|---|---|---|---|
| 01_Train_Val_Oil_Spill_images.7z | 8346860 | not_downloaded | n/a | n/a |
| 01_Train_Val_Oil_Spill_mask.7z | 8346860 | downloaded | True | PASS |
| 01_Train_Val_No_Oil_Images.7z | 8253899 | not_downloaded | n/a | n/a |
| 01_Train_Val_Lookalike_mask.7z | 8253899 | downloaded | True | PASS |
| 01_Train_Val_No_Oil_mask.7z | 8253899 | downloaded | True | PASS |
| 01_Train_Val_Lookalike_images.7z | 8253899 | not_downloaded | n/a | n/a |
| 02_Test_images_and_ground_truth.7z | 13761290 | not_downloaded | n/a | n/a |

## 2. Extracted content (profiled files)

- images profiled: 36
- masks profiled : 36

### Image profile summary per class

| sample | class | sha256 | dims | dtype | min | max | mean |
|---|---|---|---|---|---|---|---|
| R8346860_oil_00000.tif | oil | b164662e... | 2048x2048x2 | float32 | -54.121 | 5.546 | -27.528 |
| R8346860_oil_00002.tif | oil | 922c86d0... | 2048x2048x2 | float32 | -50.258 | -14.564 | -28.636 |
| R8346860_oil_00003.tif | oil | 47c6bbb0... | 2048x2048x2 | float32 | -52.836 | -13.981 | -29.141 |
| R8346860_oil_00004.tif | oil | ea5c7c07... | 2048x2048x2 | float32 | -54.529 | -0.688 | -29.538 |
| R8346860_oil_00006.tif | oil | c409c163... | 2048x2048x2 | float32 | -54.782 | 9.050 | -29.970 |
| R8346860_oil_00009.tif | oil | a5d415e8... | 2048x2048x2 | float32 | -45.201 | 17.246 | -23.622 |
| R8346860_oil_00010.tif | oil | 60ad8781... | 2048x2048x2 | float32 | -44.710 | -8.580 | -23.391 |
| R8346860_oil_00007.tif | oil | 927b382e... | 2048x2048x2 | float32 | -47.590 | 25.424 | -23.873 |
| R8346860_oil_00008.tif | oil | f1e22287... | 2048x2048x2 | float32 | -47.590 | -10.675 | -23.947 |
| R8346860_oil_00203.tif | oil | 94d409d1... | 2048x2048x2 | float32 | -47.116 | 13.145 | -26.113 |
| R8346860_oil_00204.tif | oil | fbf23719... | 2048x2048x2 | float32 | -45.997 | -10.872 | -25.302 |
| R8346860_oil_00011.tif | oil | adbcffcf... | 2048x2048x2 | float32 | -47.776 | 9.205 | -27.393 |
| R8253899_no_oil_00005.tif | no_oil | ee33a27c... | 2048x2048x2 | float32 | -47.790 | 15.706 | -26.180 |
| R8253899_no_oil_00006.tif | no_oil | 141f112a... | 2048x2048x2 | float32 | -47.874 | 11.134 | -27.450 |
| R8253899_no_oil_00000.tif | no_oil | 226485f6... | 2048x2048x2 | float32 | -54.030 | -15.443 | -29.308 |
| R8253899_no_oil_00001.tif | no_oil | d4ae1ee4... | 2048x2048x2 | float32 | -54.670 | -14.278 | -28.789 |
| R8253899_no_oil_00002.tif | no_oil | d687f414... | 2048x2048x2 | float32 | -54.206 | 20.141 | -29.775 |
| R8253899_no_oil_00003.tif | no_oil | c4155587... | 2048x2048x2 | float32 | -49.225 | -14.523 | -29.154 |
| R8253899_no_oil_00004.tif | no_oil | 40c4a5f7... | 2048x2048x2 | float32 | -47.291 | -6.546 | -26.419 |
| R8253899_no_oil_00017.tif | no_oil | 1e1f3973... | 2048x2048x2 | float32 | -47.734 | -10.471 | -24.792 |
| R8253899_no_oil_00007.tif | no_oil | 82019341... | 2048x2048x2 | float32 | -48.940 | -9.180 | -23.219 |
| R8253899_no_oil_00008.tif | no_oil | 09581b16... | 2048x2048x2 | float32 | -48.200 | -13.334 | -25.975 |
| R8253899_no_oil_00009.tif | no_oil | de145e6b... | 2048x2048x2 | float32 | -48.156 | -13.981 | -26.947 |
| R8253899_no_oil_00010.tif | no_oil | 9d910e65... | 2048x2048x2 | float32 | -48.062 | 17.109 | -27.360 |
| R8253899_lookalike_00090.tif | lookalike | 772fb07e... | 2048x2048x2 | float32 | -48.238 | 10.503 | -27.730 |
| R8253899_lookalike_00000.tif | lookalike | 54b42e56... | 2048x2048x2 | float32 | -54.474 | -12.104 | -31.756 |
| R8253899_lookalike_00001.tif | lookalike | 3897cefc... | 2048x2048x2 | float32 | -49.231 | -15.155 | -29.664 |
| R8253899_lookalike_00002.tif | lookalike | e31cc233... | 2048x2048x2 | float32 | -48.539 | -17.917 | -29.869 |
| R8253899_lookalike_00003.tif | lookalike | c663bce7... | 2048x2048x2 | float32 | -50.020 | -13.842 | -30.085 |
| R8253899_lookalike_00004.tif | lookalike | 2d5e27ed... | 2048x2048x2 | float32 | -74.740 | 0.000 | -32.443 |
| R8253899_lookalike_00005.tif | lookalike | 73ac3847... | 2048x2048x2 | float32 | -103.029 | 0.000 | -32.517 |
| R8253899_lookalike_00006.tif | lookalike | 421801cf... | 2048x2048x2 | float32 | -85.792 | 0.000 | -30.508 |
| R8253899_lookalike_00007.tif | lookalike | 78068c13... | 2048x2048x2 | float32 | -49.281 | 0.000 | -20.386 |
| R8253899_lookalike_00008.tif | lookalike | 38710cf2... | 2048x2048x2 | float32 | -48.054 | 16.111 | -25.241 |
| R8253899_lookalike_00009.tif | lookalike | b23cd48d... | 2048x2048x2 | float32 | -48.545 | -14.107 | -26.076 |
| R8253899_lookalike_00010.tif | lookalike | 09d172b0... | 2048x2048x2 | float32 | -48.041 | 14.467 | -26.839 |

## 3. Pair validation (real label semantics)

- pairs checked: 36 (downloaded image + mask)
- valid pairs  : 36
- invalid pairs: 0

- valid oil       : 12
- valid no_oil    : 12
- valid lookalike : 12

## 4. Status summary (full manifest)

- locked_not_downloaded        : 450
- not_downloaded               : 2534
- verified                     : 36

## 5. Verdict

- archives: PASS (all downloaded archive md5 + 7z CRC ok)
- label semantics (oil positive / negative classes zeros-only): PASS
- full-corpus expansion / full-archive download on dev host: NOT YET MEASURED
