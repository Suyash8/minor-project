# Cross-dataset transfer matrix (test split)

Cell = mAP50 / mAP50-95. In brackets: dmAP50 = cross mAP50 minus the in-domain mAP50 of the same model (negative = drop). `--` = not evaluated (never filled in).

## ao2-detr

| trained on \ tested on | visdrone | codrone | dota |
|---|---|---|---|
| visdrone | **0.000 / 0.000** | 0.000 / 0.000 (-0.000) | 0.000 / 0.000 (-0.000) |
| codrone | -- | -- | -- |
| dota | -- | -- | -- |

## custom-obb

| trained on \ tested on | visdrone | codrone | dota |
|---|---|---|---|
| visdrone | **0.087 / 0.029** | 0.041 / 0.012 (-0.046) | 0.009 / 0.003 (-0.078) |
| codrone | -- | -- | -- |
| dota | -- | -- | -- |

## lsknet

| trained on \ tested on | visdrone | codrone | dota |
|---|---|---|---|
| visdrone | **0.063 / 0.019** | 0.032 / 0.009 (-0.031) | 0.003 / 0.001 (-0.060) |
| codrone | -- | -- | -- |
| dota | -- | -- | -- |

## oriented-former

| trained on \ tested on | visdrone | codrone | dota |
|---|---|---|---|
| visdrone | **0.001 / 0.000** | 0.000 / 0.000 (-0.001) | 0.000 / 0.000 (-0.001) |
| codrone | -- | -- | -- |
| dota | -- | -- | -- |

## yolo11l-obb

| trained on \ tested on | visdrone | codrone | dota |
|---|---|---|---|
| visdrone | **0.567 / 0.351** | 0.280 / 0.104 (-0.287) | 0.052 / 0.017 (-0.515) |
| codrone | -- | -- | -- |
| dota | -- | -- | -- |

## yolo26l-obb

| trained on \ tested on | visdrone | codrone | dota |
|---|---|---|---|
| visdrone | **0.719 / 0.479** | 0.324 / 0.122 (-0.394) | 0.060 / 0.020 (-0.658) |
| codrone | -- | -- | -- |
| dota | -- | -- | -- |

## Mean domain-shift change in mAP50 (cross cells only)

| model | mean dmAP50 | cells |
|---|---|---|
| yolo26l-obb | -0.5264 | 2 |
| yolo11l-obb | -0.4013 | 2 |
| custom-obb | -0.0621 | 2 |
| lsknet | -0.0457 | 2 |
| oriented-former | -0.0012 | 2 |
| ao2-detr | -0.0002 | 2 |

## Missing cells (not evaluated)

- ao2-detr: codrone -> visdrone
- ao2-detr: codrone -> codrone
- ao2-detr: codrone -> dota
- ao2-detr: dota -> visdrone
- ao2-detr: dota -> codrone
- ao2-detr: dota -> dota
- custom-obb: codrone -> visdrone
- custom-obb: codrone -> codrone
- custom-obb: codrone -> dota
- custom-obb: dota -> visdrone
- custom-obb: dota -> codrone
- custom-obb: dota -> dota
- lsknet: codrone -> visdrone
- lsknet: codrone -> codrone
- lsknet: codrone -> dota
- lsknet: dota -> visdrone
- lsknet: dota -> codrone
- lsknet: dota -> dota
- oriented-former: codrone -> visdrone
- oriented-former: codrone -> codrone
- oriented-former: codrone -> dota
- oriented-former: dota -> visdrone
- oriented-former: dota -> codrone
- oriented-former: dota -> dota
- yolo11l-obb: codrone -> visdrone
- yolo11l-obb: codrone -> codrone
- yolo11l-obb: codrone -> dota
- yolo11l-obb: dota -> visdrone
- yolo11l-obb: dota -> codrone
- yolo11l-obb: dota -> dota
- yolo26l-obb: codrone -> visdrone
- yolo26l-obb: codrone -> codrone
- yolo26l-obb: codrone -> dota
- yolo26l-obb: dota -> visdrone
- yolo26l-obb: dota -> codrone
- yolo26l-obb: dota -> dota
