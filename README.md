# A brain from 3 slices

Learn to build, train and fine-tune a transformer yourself, on one honest question:
**if you have only 3 MRI slices of a brain, how much of the rest can a network fill in, and how much is invented?**

![Given slices, filled brain, expected error, real brain](results/05_gaps_brain_0.png)

**Film (6.5 minutes, English): [film/brain_from_3_slices.mp4](film/brain_from_3_slices.mp4)**

> For teaching only. Not a medical device, not for diagnosis. What lies between the slices was never measured; the networks fill it plausibly, not truly.

## What we measured

50 test brains no network was trained on. Error = mean absolute difference in the gaps (grey values 0 to 1, 0 = perfect).

| given | average brain | U-Net | transformer | hybrid (U-Net with a transformer in the middle) |
|---|---|---|---|---|
| 3 slices (5 % of the brain) | 0.100 | 0.082 | 0.081 | 0.082 |
| 6 slices (7 %) | 0.100 | 0.080 | 0.081 | 0.079 |
| 12 slices (17 %) | 0.100 | 0.067 | 0.075 | 0.068 |
| 24 slices (34 %) | 0.101 | 0.056 | 0.069 | 0.056 |

| 3 slices, sharp or right? | error | detail inside the cubes (real brain = 100 %) | cube edges (1 = none) |
|---|---|---|---|
| transformer, answers with a mean | 0.081 | 53 % | 1.40 |
| first generator (transformer) | 0.119 | 84 % | 2.30 |
| hybrid generator, one guess | 0.096 | 94 % | 1.03 |
| hybrid generator, mean of 8 guesses | **0.079** | 64 % | 1.02 |

- **The gap map is honest on average:** where the transformer expects an error of 0.02 / 0.16, the measured error is 0.02 / 0.15.
- **The transformer is not better than the U-Net here.** With 3 slices they tie, with 12 or more the U-Net wins in all 50 brains, although it saw a quarter as many training examples.
- **LoRA works:** on another scanner the error falls from 0.101 to 0.067 with 2.5 % of the numbers trained (full fine-tuning: 0.067; plain average of the 20 new brains: 0.078).
- **Sharp is not right:** one sharp guess is further from the truth than the blurred mean.

![The hybrid generator](results/12_hybrid_guesses.png)

## The steps

| script | what you learn |
|---|---|
| `00_prepare_brains.py` | same position, same size, groups that never mix |
| `01_attention_by_hand.py` | query, key, value on four tokens, no GPU needed |
| `02_train_unet.py` | the network you know, as the yardstick |
| `03_train_transformer.py` | patches, tokens, blocks, and a loss that lets the network be unsure |
| `04_measure.py` | against simple answers, with 3 to 24 slices; is "unsure" really wrong? |
| `05_show_gaps.py` | the gap map |
| `06_finetune_other_scanner.py` | full fine-tuning against LoRA, written by hand |
| `07_train_generator.py`, `08_sharp_or_right.py` | flow matching: from noise to one possible brain |
| `09_check_the_checks.py` | two doubts about our own results, both justified |
| `10_` to `12_` | the hybrid: convolutions for detail, attention for the overview |
| `13_export_for_film.py` | only for the film |

The networks, LoRA, the losses and the training loops are in `gaplib.py`, sizes and paths in `settings.py`.

## Run it

You need Linux, an NVIDIA GPU with about 10 GB of free memory, [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) for step 0, and about 15 GB of disk space.

```bash
pip install -r requirements.txt
python 01_attention_by_hand.py      # works at once, no data, no GPU
python test_gaplib.py               # invented numbers, no data; about a minute on a GPU, very slow without one

mkdir -p data/raw && cd data/raw
wget https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar && tar xf IXI-T1.tar && cd ../..
python 00_prepare_brains.py
PY=python bash run_all.sh           # all steps; finished ones are skipped, --force true on a script repeats it
```

FSL cannot read paths with a space. On one RTX A5000, shared with other jobs, all steps together took about 8 hours.

## Limits

- One data set of healthy volunteers (IXI), 2 mm points, one resolution. No tumours, no strokes: the networks have never seen one and will not show one.
- All brains are cut with the same mask, so the outer shape is given, not guessed.
- The hybrid (steps 10 to 12) was designed after we had seen the test results of steps 4 to 8, and measured on the same 50 brains. Its numbers may be slightly optimistic.
- U-Net and transformer differ in size and in training examples; this is a lesson, not a benchmark.
- With 6 slices the outer ones lie near the edge of the brain, so they add little (7 % instead of 5 %).

Closest published work: [X-Diffusion](https://arxiv.org/abs/2404.19604) (MRI volumes from single slices).

## Licence

Code: MIT. Film and pictures: CC BY-SA 4.0, because they show brains from IXI (CC BY-SA 3.0). See [LICENSE](LICENSE) and [SOURCES.md](SOURCES.md).
The voice in the film is synthetic (Kokoro). The brains called "guess" or "generated" are made by a network.
