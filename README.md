# Manifest Elegance Wallpaper

Valorant **Manifest Elegance** watch-face live clock wallpaper at **1920×1080**.

The hour and minute hands follow the computer's local time and step once per minute. There is no seconds hand.

## Final design (v16)

The shipped wallpaper is a static composition:

- Static background with updated gold-to-red/purple top and bottom wisps. The wisps and film grain stay still.
- Fixed top-right purple glass reflection.
- Darker metallic hands: a shorter hour hand and a longer minute hand.
- Hands step once per minute, synced to local time.
- No seconds hand.

## Repository layout

| Path | Contents |
| --- | --- |
| `wallpaper-engine/` | Ready-to-load Wallpaper Engine web package (v16 compact). |
| `assets/` | Master reference image and extracted layers (hands, glass reflection). |
| `scripts/` | Build, render, and verification scripts, grouped by version. |
| `previews/` | Preview stills and demo videos. |
| `archive/` | Earlier animated-wisp experiment (`v15_abandoned_wisp_loop.mp4`). |

## Compact Wallpaper Engine package

`wallpaper-engine/` is a lossless compact web wallpaper. The full 1920×1080 scene is stored as:

- `background_plate.png` — the static background plate.
- `frames_lo/` and `frames_hi/` — 720 minute frames each (`m_000.png` … `m_719.png`), covering every hour/minute pair on a 12-hour dial.

Each minute frame is a **230×250** crop of the dial (`x=840`, `y=400`). The crop is stored as two 8-bit PNG planes so the package stays small and reconstructs the original pixels exactly:

1. Load the matching `frames_lo/m_NNN.png` and `frames_hi/m_NNN.png` for the current local hour and minute.
2. For each RGB channel, combine the planes as `lo + (hi << 8)`.
3. Add that 16-bit difference to the background plate pixel and subtract 256.
4. Paste the reconstructed crop back onto the plate.

`index.html` caches frames, preloads the next minute, and redraws when the local minute changes. The canvas is letterboxed to fit the window.

## Load in Wallpaper Engine

1. Open Wallpaper Engine.
2. Choose **Open from folder** (or add a local wallpaper) and select the `wallpaper-engine/` directory.
3. Wallpaper Engine reads `project.json` (`type: web`, `file: index.html`) and loads the clock.

You can also open `wallpaper-engine/index.html` in a browser to preview the same reconstruction.

## Status

The Wallpaper Engine web package is ready. macOS and iOS packaging are next.
