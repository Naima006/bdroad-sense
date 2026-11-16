# BDRoad-Sense-Sylhet annotation rulebook, v1.2 (final)

History: v1.0 (2026-11-15) written from the first agreement test. v1.1 (2026-11-16) added the decisions from the fresh-image test (round 3), in which Rimi and Nahida agreed at F1 = 0.93 using v1.0. v1.2 (2026-11-16) settles how unpaved-road images are handled: left empty, tagged `unpaved`, and filtered out when version 2 is generated. No labelling rule changed after v1.0. Image numbers refer to the agreement sets so each example can be opened.

## The four questions, in order

Ask these for every damaged area, top to bottom. Stop at the first "yes".

1. **Is it a hole with a rim?** → `D40_Pothole`
2. **Is it a network of crack lines forming closed cells?** → `D20_Alligator_Crack`
3. **Is it one single crack line?** → `D00_Longitudinal_Crack`
4. **Is it a patch of lost or broken surface whose boundary you can trace with your finger?** → `Other_Surface_Damage`

If the answer to all four is "no", draw nothing.

## Rule 1 — Pothole: the rim test

Label `D40_Pothole` only when you can see **both**:

- **A rim:** a step down from the road surface around at least half of the outline. It shows as a sharp edge or a thin shadow line.
- **A different floor:** the inside is not asphalt. It is soil, loose stones, brick, the layer below, or standing water.

Size does not matter upwards: a hole that fills most of the photo is still one pothole with one box. For the lower size limit see Rule 8.

| Image | Decision | Why |
|---|---|---|
| major_0063 | Pothole | Curved rim with a shadow line, soil floor. |
| major_0979 (both areas) | Pothole | Rim and exposed soil. |
| major_0710 | Pothole | Rim all round, stone floor. |
| major_1379 | Pothole | Deep, dark rim. Must never be left empty. |
| major_1233 (brick area) | Pothole | Asphalt edge visible, brick layer exposed below it. |
| major_1046 (the two large holes) | Pothole | Clear rims, exposed base. |
| major_0371 | **Other** | Sunken and cracked, but the floor is still asphalt. |
| major_1354 | **Other** | Shallow, discoloured, no visible step. |
| minor_0167 (pale patch inside the damaged area) | **Not a pothole** | Lighter colour only; no rim, no depth. It is part of the Other area. |
| major_1055 (long rut beside the white line) | **Not a pothole** | A worn strip with no rim. It is part of the Other area. |
| minor_0555, major_0549 | **Other** | Broken road edge. The open side is the shoulder, so there is no rim around it. All edge breaks are Other. |

**When unsure between Pothole and Other, choose Other.** The pothole class drives the driver alert, so it must only contain clear holes.

## Rule 2 — Other: the boundary test

Label `Other_Surface_Damage` only when the area is visibly different from the road around it **and** you can trace where it starts and ends. Typical cases: ravelling (surface stones coming loose in one area), a broken or crumbling repair patch, a shallow sunken area, an edge break.

Draw **nothing**, and leave the image as it is, when:

- The whole visible road is equally rough or worn and there is no intact asphalt to compare against (minor_0999, minor_0848, minor_0414). The road is paved, so the image stays in the dataset as an empty image.
- It is only a stain, sand, dust, leaves, tyre marks, a wet patch on intact surface, or a repair patch in good condition.

Draw **nothing and add the tag `unpaved`** when the photo is out of scope for an asphalt-damage detector:

- The road is unpaved, or so far gone that no asphalt surface remains (major_0306, minor_0503).
- The only damage is on unpaved ground beside the road, even if it is a water-filled hole (major_1276).

Tagged images are filtered out when version 2 is generated; see the working procedure. Use the tag only for these cases. If you hesitate between "unpaved" and "badly ravelled asphalt", ask in the group chat.

When damaged strips and intact strips alternate across the whole photo, so that you **can** see the difference, draw one box around all of the damaged part (major_1055: one Other box).

## Rule 3 — One connected area, one box

- A damaged area that is connected gets **one** box around all of it. Never cut it into pieces (major_0115: one box, not four; major_0162: one box for the cracked area).
- Two areas are separate only when clearly intact road lies between them, about a tenth of the image width or more (major_0987: two boxes).
- Two boxes of the **same** class must not overlap. If they would, they are one area: merge them.

## Rule 4 — Several boxes and boxes inside boxes

- An image can have any number of boxes.
- **A pothole inside an Other or Alligator area gets its own pothole box, and the surrounding area keeps its own box** (major_1046). This is the only allowed nesting, and the pothole must pass Rule 1 and Rule 8.
- Never put Other inside Other, Other inside Alligator, or Alligator inside Other.
- Where an area fits two classes, one class wins for the whole area: Alligator beats Other.

## Rule 5 — Alligator crack

- You must see crack **lines** that join into closed cells, like dried mud. Rough stone texture is not cracking (minor_0999 and minor_0805 are not alligator).
- If the cells are still mostly in place, it is Alligator even where some pieces have come out (major_0405 and minor_0258: Alligator, one box). Any hole in it that passes Rules 1 and 8 also gets a pothole box.
- If the pieces are mostly gone and no cell pattern is left, it is Other.

## Rule 6 — Longitudinal crack

- One crack line, not joined into cells, at least about a fifth of the image long.
- Box tight along the full visible length.
- A crack already sealed with tar is not labelled.
- A single crack running across the road is not in the class list. Do not label it; write the file name in the shared notes.

## Rule 7 — Where the box edges go

- Tight to the visible damage, including the part that continues into shadow if you can still see it.
- A shadow edge is never a box edge.
- If the damage runs out of the photo, the box ends at the photo border.

## Rule 8 — Too small or too far

- Do not label anything whose box would be smaller than about 5% of the image in width or height (about 50 pixels in a 1024 image).
- **This applies to potholes inside damaged areas too.** In round 3 every remaining disagreement was a small extra pothole: the small holes in major_1046 (top), minor_0258 and minor_0923 are below the limit and get no box.
- Do not label distant damage near the horizon when you cannot tell its class.

## Rule 9 — Never labelled

Manhole covers, speed breakers, road markings, the unpaved shoulder and ground beside the road, kerbs, anything off the road.

## Rule 10 — Before you press save

- Every image from a `major_damage` or `minor_damage` folder that you leave empty needs a second look.
- Count your pothole boxes: each one must pass both parts of the rim test and the size limit.

## Working procedure

- Version 1 of the Roboflow dataset stays frozen. All edits go towards a new version 2.
- Do not open or edit any image in the **test** split, unless the team has decided to make blind test labels (Nahida and Rimi only, no model predictions in view).
- Label the first 20 images together, then split the rest randomly.
- One person relabels an image; a different person checks one in ten. Note how many checked images needed a change.
- Never look at model predictions while relabelling.
- Keep a shared list of every image tagged `unpaved` (file name and who tagged it). A second person confirms each one.
- Generating version 2: same preprocessing as version 1, no augmentation, no rebalancing, and filter out the tag `unpaved`. The number of filtered images per split goes in the thesis dataset-cleaning table.
- Unclear case: do not guess alone. Post the file name in the group chat, decide together, and add the decision to this rulebook as a new example.
