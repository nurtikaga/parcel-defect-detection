# DSSC5113 · Option B · Train and validation

This dataset contains 300 parcel images selected from two public Roboflow datasets. Each split has 100 intact images and 50 damaged images.

| Image label | Defect type in manifest.csv | train | val |
|---|---|---:|---:|
| intact | | 100 | 100 |
| damaged | dent | 13 | 13 |
| damaged | tear | 13 | 13 |
| damaged | wet_stain | 12 | 12 |
| damaged | crushed_corner | 12 | 12 |
| **Total** | | **150** | **150** |

Use train and val as the roots for a binary image classifier. The class folders are intact and damaged. The manifest links each image to the original Roboflow file and records the defect type for evaluation by type.

## Labeling rules

- Dent means a visible indentation or crease in the body of the parcel. See train/damaged/dent_012_nb.jpg.
- Tear means a visible break in the cardboard or packaging material. An opened flap or separated seam alone is insufficient. See train/damaged/tear_012_nb.jpg.
- Wet stain means a visible patch or tide mark consistent with moisture. The label describes appearance. See train/damaged/wet_stain_005_nb.jpg.
- Crushed corner means deformation concentrated at a corner or along the adjoining edge. See val/damaged/crushed_corner_005_bc.jpg.
- Intact means no visible defect in the selected view. Assign one type per damaged image based on the most prominent visible cue. Omit clearly conflicting or unusable examples.

## Sources and split

- Ttttt, BoxCondition v1, [Roboflow Universe](https://universe.roboflow.com/ttttt-xe3am/boxcondition-sfato/dataset/1). CC BY 4.0.
- Damages Intact Box Dataset, New Box Dataset v1, [Roboflow Universe](https://universe.roboflow.com/damages-intact-box-dataset/new-box-dataset/dataset/1). CC BY 4.0.
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) allows redistribution with attribution and disclosure of changes. Changes here include selection, split assignment, subtype labeling and saving the images as JPEG without their original metadata.

The two sources were mixed within each split. Original file names and visual similarity were used to remove duplicates and keep identifiable photo series in a single split. Group IDs were inferred from the available information. The sources lack verified physical parcel IDs for all images. BoxCondition contains some images that were already rotated or resaved before its Roboflow export. No synthetic examples or augmentations were generated during assembly.

This is a public-data train and validation set. Option B requires a separate test set of at least 120 self-collected parcel photos, including at least 30 with real damage.
