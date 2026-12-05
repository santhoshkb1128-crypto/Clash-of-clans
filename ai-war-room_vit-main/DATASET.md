# Clash of Clans structure detector dataset

- Source: [keremberke/clash-of-clans-object-detection on Hugging Face](https://huggingface.co/datasets/keremberke/clash-of-clans-object-detection)
- Original dataset: Find This Base / Roboflow, v4-derived collection published in 2022.
- License stated on the dataset card: CC BY 4.0. Attribution is required; see the source card for exact attribution and license terms.
- Included here: 88 training images, 24 validation images, 13 test images (125 total), with COCO bounding boxes.
- Classes: air defense, air sweeper, bomb tower, cannon (source spelling: `canon`), clan castle, eagle artillery, inferno tower, hero pads, mortar, scattershot, Town Hall 13, wizard tower, and X-Bow.
- Limits: the images are old and the dataset is small. It has no troop images, troop-function labels, trap labels, or tactical examples. The dataset card reports 43% precision and 99.1% recall for its original v1 model, so false positives are a material risk.

The app must not treat this set as proof that a structure is present. Any trained weights are experimental and should be evaluated on modern, held-out game screenshots before they are allowed to produce player-facing callouts.
