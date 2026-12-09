# Sample datasets

Two sample projects, each a ZIP to import: Projects tab -> **Import** -> pick
the ZIP. A project is created from the file name and the images and masks come
in together, so you have a working project in about a minute, without needing
images of your own.

## The tutorial: SIM-card contacts

`seg-studio-tutorial.zip` — 38 macro photographs of SIM-card contact pads, with
their annotation masks.

Use it when you want to learn the tool, or when your own data is not producing a
result and you need to tell "the software is misconfigured" apart from "my
dataset is not ready yet".

### What is in it

| | |
|---|---|
| Images | 38, 512x512, JPEG (quality 95, 4:4:4 — no chroma subsampling) |
| Masks | 38, PNG, one class (`class1`) |
| With a defect | 22 |
| Confirmed clean | 16 (the mask is all background and `metadata.json` marks the image clean — what **Mark Clean** records) |

The defects are small dark specks and fine scratches on the gold pads. They are
deliberately not easy: a defect a few pixels across is the case this tool exists
for, and a tutorial that only worked on obvious blobs would teach the wrong
lesson.

The 16 clean images are there on purpose too. An image with no mask at all is
*unconfirmed* — nobody has looked at it. An image marked clean has been
confirmed to contain no defect, and the model learns from it. Those are
different states, and the difference matters more than it first appears.

### Provenance and licence

Photographed by the project author on their own equipment, of their own parts.
No customer material and no third-party data. Distributed under the repository's
licence (Apache-2.0) together with the rest of the project.

## The inspection demo

`seg-studio-inspection-demo-ja.zip` and `seg-studio-inspection-demo-en.zip` — the
project the [handbook](../docs/handbook.md) works through and its pictures show:
grey brushed-metal panels with scratches and dents. The classes are キズ and 打痕
in the Japanese one and scratch and dent in the English one; import the one in
your language.

| | |
|---|---|
| Images | 11, 800x600, JPEG (quality 95, 4:4:4) |
| Masks | 11, PNG, two classes (scratch, dent) |
| With a defect | 8 (up to three scratches and two dents each) |
| Confirmed clean | 3 |

The panels are drawn, not photographed: `scripts/docs/make_demo_project.py`
paints them from fixed seeds and writes both ZIPs. Their defects are plain on
purpose, so that the handbook's steps are easy to follow; for defects as small
and as hard to see as real ones, use the tutorial. They are distributed under
the repository's licence (Apache-2.0), like the script that draws them.
