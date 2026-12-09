# Handbook screenshot shot list

How the screen pictures in the handbook (`docs/handbook.md` and its Japanese
version), the feature catalog and the README are taken, and the figures still
missing.

## How they are taken

- The handbook and catalog figures show the Japanese screen, 1440 x 900 at
  twice the resolution (2880 x 1800). They are in `docs/ja/assets/handbook/`,
  and the English handbook uses the same ones.
- The README's four (`docs/images/screenshot_*.png`) show the English screen
  at 1400 x 875. `docs/images/hero.gif` is those four and the Export Model
  dialog, scaled to 900 px wide, two seconds each.
- `apps/trainer_ui/e2e/_tools/screenshot-cli.mjs` takes them: it is given the
  project, the tab, the language, the size and what to click first.
- The projects in them are the bundled tutorial (`samples/seg-studio-tutorial.zip`)
  and the inspection demo (外観検査デモ, or Surface inspection demo on the
  English screen): `samples/seg-studio-inspection-demo-ja.zip` and `-en.zip`, 11
  panels drawn by `scripts/docs/make_demo_project.py`, with the classes scratch
  and dent.
- Keep customers' images, local paths and other projects' names out of them,
  and check that no training progress or tooltip is left on screen.

## Still missing

### 4. Add your images
- Drag & drop onto the list [04a_drag_drop.png]: the Annotate tab with a folder
  being dragged, or just after an import, while the progress bar shows.
- Frames from a video [04b_video_import.png]: the dialog that asks how many
  frames to skip, shown right after a video is dropped.

### 6. Paint the defects
- AI support panel [06e_ai_support.png]: the panel open on the Annotate tab
  during a run, with the model's words, an unfolded step with a picture it was
  shown, and the MCP labelling chip in the header.

### 8. Make extra practice images
- Lighting variants [08b_lighting.png]: the thumbnails after Lighting variants
  are made, the same scene in day, evening and night colours side by side.

### 9. How images are set aside for checking
- The split [09_prepare.png]: the run list just after a training starts, while
  the dataset is prepared, and the training and checking counts after it.

### 12. Look at the results
- Live Inspect [12c_live_inspection.png]: the Live Inspect tab with a camera
  feed and the results drawn over it as it runs, with the fps counter.

### 14. For engineers: call the model from Python
- SDK output [14_sdk_output.png]: a terminal after running quick_start.py, with
  the verdict, the number of regions found, their centres and the time taken.
