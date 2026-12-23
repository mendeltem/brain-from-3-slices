# Source

Every number the film says or shows. "Results" means the files in the folder results/ of the repository brain-from-3-slices, computed on 22 and 23 December 2026.
The brains in the film are real: one public test brain (IXI) and what our networks made of its 3 slices. Everything else in the pictures is schematic.

## Facts

- Data: IXI T1 scans, public, CC BY-SA 3.0 (source 1). 581 scans, 46 dropped (badly aligned), 396 for training, 20 to watch the training, 50 for the exam, 69 from another hospital with another scanner (results/00_prepare_brains.log).
- One prepared brain: 80 x 96 x 80 points, 2 mm (two millimetres) apart (settings.py).
- 3 slices hold 5.4 % (five percent) of the brain, about 95 % is a gap (results/04_measure.json).
- Transformer: cubes of 8 x 8 x 8 points (= 512 grey values), 1,200 cubes (10 x 12 x 10), 384 numbers per token, eight (8) blocks, 15,445,120 numbers = 15.4 million, "fifteen million" (gaplib.py, results/06).
- Attention by hand, invented small example: the gap listens 33.8 % to the left edge, 35.8 % to the right edge, 26.9 % to itself, 3.5 % to the token far away that does not fit (results/01_attention_by_hand.log).
- Attention: queries, keys, values (source 2). U-Net: down and up with shortcuts (source 3). Hiding most of the picture as a task: masked autoencoders (source 4).
- Training of the transformer: 12,000 steps; error on the 20 watching brains 0.122 at step 500 and 0.084 at the end (results/03_transformer_curve.csv). Error = mean absolute difference in the gaps, grey values from 0 to 1.
- Expected error against real error, transformer, 3 slices, ten groups from sure to unsure: 0.019 and 0.018 in the surest tenth (2 %), 0.160 and 0.154 in the most unsure tenth (16 % and 15 %) (results/04_measure.json).
- Exam, 50 brains, 3 slices: average brain 0.100, U-Net 0.082, transformer 0.081. 24 slices: U-Net 0.056, transformer 0.069 (results/04 rounds 0.0687), U-Net better in 50 of 50 brains (results/04_measure.json).
- Training examples seen: U-Net 6,000 x 4 = 24,000, transformer 12,000 x 8 = 96,000: a quarter (scripts 02 and 03).
- Why the U-Net wins with more slices is our reading, not measured.
- Other scanner, 49 brains, 3 slices: 0.101 before, 0.067 (0.0665) after full fine-tuning, 0.067 (0.0672) with LoRA, 20 brains to learn from; LoRA trains 393,216 numbers = 2.5 % (results/06_finetune.json). The plain average of the 20 new brains: 0.078 (results/09_check_the_checks.json). LoRA: source 5.
- First generator: grey steps at the cube edges 2.3 times as strong as inside the cubes; real brain 1.02 (results/09, results/12).
- Generator: flow matching (source 6), 40 (forty) steps from noise to a brain (gaplib.py).
- Hybrid generator: edge ratio 1.03; detail 94 % of the real brain, blurred transformer 53 % (0.0285 / 0.0539); error of one guess 0.096; average of 8 (eight) guesses 0.079 (results/12_measure_hybrid.json, results/09).
- 12 scripts (01 to 12) after the preparation.
- "The slices decide where the guesses agree": the model's view, not a proof. A lesion between the slices cannot be seen by any network: it was not measured.

## Sources

- 1 IXI dataset, Imperial College London, brain-development.org, CC BY-SA 3.0. https://brain-development.org/ixi-dataset/
- 2 Vaswani et al. 2017, Attention is all you need. https://arxiv.org/abs/1706.03762
- 3 Ronneberger et al. 2015, U-Net. https://arxiv.org/abs/1505.04597
- 4 He et al. 2021, Masked autoencoders are scalable vision learners. https://arxiv.org/abs/2111.06377
- 5 Hu et al. 2021, LoRA. https://arxiv.org/abs/2106.09685
- 6 Lipman et al. 2022, Flow matching for generative modeling. https://arxiv.org/abs/2210.02747
- 7 Bourigault et al. 2024, X-Diffusion: MRI volumes from single slices (related work, not used). https://arxiv.org/abs/2404.19604
