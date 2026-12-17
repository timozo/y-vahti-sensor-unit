# Yövahti Sensor Unit: posture from a 32×24 heat picture

Yövahti ("night watch") is a camera-free night watch for the Keskustori Christmas market in Tampere. Small sensor units notice a person who has been lying or sitting still in the cold for too long. A rule-based alarm then asks "are you OK?" and guides a night patrol.

This repository is the physical AI part of that idea: a tiny neural network that reads a 32×24 pixel heat picture and says whether a person is **upright, sitting or lying**. It was built for the Tampere Joulutori Innovation Challenge 2026.

**Open the page:** https://timozo.github.io/y-vahti-sensor-unit/

## What this is, and what it is not

- It is **recorded data, replayed**. It is not a live sensor.
- The data is a **public research dataset**, recorded **indoors**, with the sensor **on the ceiling at 2.4 m, looking straight down**.
- The model is tested on a **room it never saw** in training.
- It is a **separate proof on real heat recordings**. The main Yövahti demo is the 3D web viewer (repository `y-vahti`). In that viewer, the people and their postures are simulated. This page shows the posture step on real sensor data instead.
- It is **not** tested outdoors, from a pole, at an angle, or with winter clothing.

## The page

| Tab | What it shows |
|---|---|
| Replay | Three real recordings. The heat picture, the model's answer for each frame, the steady posture with its timer, and a timeline against the human labels. The network runs in your browser on every frame. |
| What the sensor sees | Three real frames: upright, sitting, lying, and how the sensor measures them. |
| How we trained it | The five steps, what the network is and how it learns, and how the human labels are used. |
| Results | One real lying period, frame by frame and after smoothing, the main numbers, what they show and their limits. |
| On a real unit | The plan for a real unit: sensor, chip and alarm rule, what the unit sends, first tests for a pole, and the next steps. |

## Data and credit

Thermal data: **FIR-Image-Action dataset**, https://github.com/noahzhy/FIR-Image-Action-Dataset, licence **CC BY-NC 4.0**.

- Sensor: Melexis MLX90640, 32×24 pixels, 8 pictures per second, wide lens (110° by 75°).
- Position: middle of the ceiling at 2.355 m, looking straight down.
- Two rooms, at most one person in the room, consenting adult volunteers.
- 126 recordings, 228,665 frames, 7.9 hours.
- The dataset authors labelled the actions: walk, stand, sit, sleeping, fallen and a few in-between ones. The actions were acted.

We grouped the labels into three postures: upright (walk, stand), sitting (sit) and lying (sleeping, fallen). In-between labels are not judged.

`index.html` contains short excerpts of this dataset (four recordings, changed: the empty room is subtracted and the values are rounded) and the six trained networks. The full dataset is not in this repository.

## How it was trained

1. **Real data.** 7.9 hours of thermal recordings from two rooms.
2. **Remove the empty room.** The unit keeps a slow memory of how warm each pixel is when nobody is there, and subtracts it. It only uses the past, so a live unit could do the same.
3. **Learn.** A tiny neural network sees a frame and the right answer, many times. Frames are also mirrored and turned.
4. **Test on a room it never saw.** Train on room 1, test on room 2. Then the other way round.
5. **Make it steady.** Three networks vote. The answer is averaged over 2 to 3 seconds. A new posture is only reported after it has led for 2 seconds. A warm spot that travels across the picture is not called lying.

Each network has 8,091 parameters. Three together are about 24,000. That is small enough to run on the ESP32-P4 chip of the M5Stack Tab5 and on similar microcontrollers. The smoothing settings were chosen on the training room only.

## Results

All numbers are from a room the model never saw. Two numbers mean the two test directions.

| What we tested | Result |
|---|---|
| Lying person found, single frames (recall) | 89 % and 85 % |
| When the model says "lying", it is right (precision, at this dataset's mix) | 82 % and 84 % |
| Lying periods of 30 s or more | 61 periods, 53 minutes (55 from the larger test, 6 from the smaller) |
| Share of that time reported as lying, from the first "lying" report | 97 % |
| Periods with no break from first report to end | 52 of 61 |
| Posture flips during lying | 669 without smoothing, 11 with smoothing |
| Walking read as lying | about 1 % of walking time, never 10 s or more |
| One-minute check-ins in all 7.9 hours | 29 fired: 28 on a person labelled lying, 1 on a mix, 0 on a sitting or walking person |
| All postures, all recordings: steady posture matches the human label | about 80 % of the judged time |

## Current limits and next steps

- **One training run per direction.** We trained once on room 1 and tested on room 2, and once the other way round. Single networks vary by several points between runs.
- **Sitting against lying.** In 11 of 48 sitting periods the model reported lying at some point, for 21 seconds at most. The dataset has almost no long sitting, so a person on a bench for ten minutes is not tested.
- **Short lying spells.** With spells of a few seconds included, the steady posture says lying 87 % and 68 % of the time.
- **Angle and height.** The data comes from one heat sensor (MLX90640, 32×24 pixels, 110° lens) looking straight down from 2.4 m. That is the only view we tested. The next step is to test and train on other angles and other heights.
- **Outdoors and winter clothing.** Not tested. We only scaled the contrast of the picture down.
- **Other people.** We tested in a new room, but probably with the same 2 to 3 volunteers. People of other heights and builds, and in other clothing, still need to be tested.
- **Several people at once.** Not tested.

## What is in this repository

| Path | What |
|---|---|
| `index.html` | The page. One self-contained file. |
| `model/` | The scripts as we ran them (background, training, tests), their logs and the six trained networks. They expect the dataset to be downloaded separately. |
| `page-src/` | The page template and the scripts that build `index.html`. |
| `LICENSE.md` | The licences: our code, and the dataset excerpts and networks. |
| `.nojekyll` | Empty file. It tells GitHub Pages to serve the files as they are. |

## Licence

See [LICENSE.md](LICENSE.md). In short: our code is MIT. The dataset excerpts and the trained networks stay under CC BY-NC 4.0: credit required, no commercial use.
