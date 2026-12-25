# Cookie Cutter Maker

[![CI](https://github.com/ojaber/cookie-cutter-maker/actions/workflows/ci.yml/badge.svg)](https://github.com/ojaber/cookie-cutter-maker/actions/workflows/ci.yml)

Turn a picture or a word into a 3D-printable cookie cutter, with a stamp for the
lines inside. Drop in a drawing, a
logo, a photo or a 3D model, or type a name in English or Arabic. Check the
outline it traced, and download an STL or 3MF that is ready for your slicer.

![A dinosaur drawing, the outline traced from it, and the finished 3D cutter](docs/images/hero.png)

<!-- Running a public instance? Put its URL here, right under the hero. It is
     the most useful link this page can have. -->

Everything runs on your own machine or your own server. Tracing and meshing are
local Python, and photo background removal runs locally too, with no API key
and nothing per-request leaving the box (it does fetch its model weights once
on first use; the Docker image bakes them in at build time). The one feature
that talks to a third party is the optional text-to-outline tab, and it stays
switched off unless you supply an API key.

## Run it locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open <http://localhost:8000> for the app, or `/docs` for the API.

There is a `Dockerfile` and a compose file if you would rather not install
anything:

```bash
make docker-up        # or: docker compose up --build
```

The server stores nothing: uploads and generated files only exist for the
length of the request that uses them, and your browser holds the results. It
keeps your last shape, its settings and its cutter, so they are still there
after a refresh or when a phone closes the tab. A new shape replaces the old
one. **Start over** erases it, and so does opening the page after a week away.

## The web app

![The Make it 3D step: size sliders on the left, a 3D preview of the cutter on the right](docs/images/app.png)

Three steps: pick a shape, check its outline, then set the size and make the
cutter. Cookie width, height and wall thickness are in view. The cutting edge, rim and
corner settings are under "More settings". Slide them or type a number. Controls
that do nothing for the shape at hand are hidden.

A cookie starts at 90 mm along its longer side and 15 mm tall, and a grid at
30 mm tall. The cutting edge starts at 0.45 mm, one line of a 0.4 mm nozzle. Below
0.4 mm needs a finer nozzle.

The width is the cookie's. The result shows the measured size of the finished
cutter, which is a few millimetres larger because of the wall and rim. There is a light and a
dark theme. On a touch screen, tap the 3D preview to turn the model with a
finger, and tap Done to go back to scrolling.

The outline and the 3D preview are the same way round as your picture, because
the preview shows the cutter as you would use it, with the rim on top. The file
stands on its rim, ready to print, so in a slicer it looks mirrored. Tick
"Mirror" to flip the cookie.

![Words and a paw print, each joined into one cookie by a border](docs/images/border.png)

A cutter cuts one piece. A picture in several pieces, like a word or a paw
print, gets a border just wide enough to join them, and the preview shows the
drawing inside it. "Border" changes it, puts one round a single shape, or at 0
cuts only the biggest piece. The border grows and shrinks with the cookie.
Pieces too far apart to join are left out, and the page says so.

![A dog drawing with an ear line, and the cutter and stamp made from it](docs/images/stamp.png)

A cutter only cuts round the outside. For the lines inside, like an eye, a door
or the letters of a name, there is a stamp: a second piece that drops into the
cutter and presses them in. The preview shows what it will press. Cut the
cookie and leave the cutter there, drop the stamp in with the lines down, and
press. Then lift off the cutter, and the stamp after it. Neither needs supports.
The stamp looks backwards, so that the cookie does not. Photos, grids and 3D
models get none.

The cutter and the stamp each download as an STL. The 3MF has both in one file,
next to each other on the bed, so they print in one go. It is also smaller and
says that its sizes are millimetres. Your browser makes it from the STLs, in
`app/static/downloads.js`, so the API and the command line only give STLs.

Holes in the shape are filled in unless you turn on "Keep holes", which adds a
wall around each hole and flat bars across the grip side to hold it.

The shapes can be made in two places. The server uses the Python in
`cutter_pipeline`. The browser uses JavaScript versions of the same steps, in
`app/static/engine`: pictures and models stay on your device, nobody waits in a
queue, and the page can be plain files. Where the site uses the browser, the
server takes over if the engine can't load. Add `?engine=browser` or
`?engine=server` to the address to compare them.

A change to one version has to be made in the other too.
`tests/test_browser_engine.py` checks that both make the same cutters. It needs
Node.

## Five ways to make a shape

### A picture

PNG, JPG or WebP. Line art and clip art trace best: a black shape on a white
background needs no help at all. Transparent backgrounds count as white, and a
phone screenshot of a picture is cropped to the picture. Logos and drawings work well on any plain
background. Photographs work too, with the background removed on the server by
[rembg](https://github.com/danielgatis/rembg); when that is switched off the
pipeline falls back to Felzenszwalb graph-cut segmentation, which is faster and
less accurate.

You can drag a file in, click to browse, or paste an image straight from your
clipboard.

### Text

Type a name or a few words, in English or Arabic, and pick a style. The page
shows your own words in each one, from plain letters to calligraphy: script and
blackletter for English, and Naskh, Ruqaa, Nastaliq and Kufi among others for
Arabic. A new line in the box is a new line on the cookie.

The words are drawn in your browser and traced like a picture, with a border
that holds the letters and dots together. The cutter cuts round the words, and the
stamp presses the letters into the dough.

The fonts are in `app/static/fonts`, all under the SIL Open Font License. To add
one, put its file there and a line in `app/static/lettering.js`.

### A 3D model

Upload an STL and it is viewed from directly above and traced into a 2D
outline, which then goes through the same path as a picture. The cookie matches
that view. A finished cutter is recognised and measured at its cutting edge, so
it gives the same cookie as the original.

### A grid

![A 4x3 divider grid cutter resting on the print bed](docs/images/grid.png)

For brownie, fudge and dough-strip dividers you do not need a picture at all.
The Grid Builder takes columns, rows and an exact cell size in millimetres and
builds the walls directly, so the cells come out at the size you asked for
instead of being scaled to fit a target width.

Connected grid line art (tic-tac-toe style) is also detected automatically in
uploaded images and built the same way. Shape mode is set to Auto by default
and can be forced either way.

### A text prompt

Set `OPENAI_API_KEY` and the "Describe" tab will draw a simple outline from a
description using the OpenAI Images API, then trace it like any other picture.
Without a key the tab is shown as unavailable and the endpoint returns HTTP
402, so the rest of the app is unaffected.

## Command line

The pipeline runs without the web app:

```bash
# from a picture
python -m cutter_pipeline.cli --png examples/pajama_outline.png --outdir output --name pajama

# from a 3D model
python -m cutter_pipeline.cli --stl examples/dino.stl --outdir output --name dino_cutter

# a 4x3 divider grid with 30 x 25 mm cells, no input file
python -m cutter_pipeline.cli --grid 4x3 --cell-mm 30 --cell-h-mm 25 --outdir output --name brownie_grid

# from a description (needs OPENAI_API_KEY)
python -m cutter_pipeline.cli --prompt "a heart shape silhouette" --outdir output --name heart
```

The HTTP API mirrors this, and keeps nothing between calls. The one-shot form
takes a source and returns the STL as the response body (`-F format=zip` adds
the stamp, the outline SVG, the source and the trace):

```bash
curl -X POST http://localhost:8000/pipeline/from-grid \
  -F cols=4 -F rows=3 -F cell_w_mm=30 -F cell_h_mm=25 -F name=brownie_grid \
  -o brownie_grid.stl
```

The two-step form is what the web app uses. `/trace/from-png`,
`/trace/from-stl` and `/trace/from-grid` return the traced outline as `trace`
(a few KB of JSON) along with an SVG preview. Post that `trace` back to
`/stl/generate` as a file field with whatever size settings you want, as many
times as you like, without re-uploading the source. If the trace has `lines`,
post it to `/stl/stamp` with the same settings for the stamp that fits. To re-trace with different
outline settings, send the source again. Every STL response carries its
measured size and topology as JSON in the `X-Cutter-Info` header.

```bash
curl -s -X POST http://localhost:8000/trace/from-grid \
  -F cols=4 -F rows=3 -F cell_w_mm=30 | jq .trace > trace.json
curl -X POST http://localhost:8000/stl/generate \
  -F trace=@trace.json -F flange_out_mm=4 -o grid.stl
```

Full schemas are at `/docs`.

## Hosting it publicly

The defaults assume the instance is reachable from the open internet:

- **Abuse guards are on out of the box.** Per-IP rate limiting
  (`RATE_LIMIT_PER_MINUTE`) and a cap on concurrent pipeline jobs
  (`HEAVY_CONCURRENCY`) keep a small instance standing during a burst. Both are
  in-memory and per-process, which is correct for the default single-instance
  deploy. Run one uvicorn worker, or put a real rate limiter in front, if you
  scale out.
- **One bad file cannot take the site down.** Tracing and meshing run in a
  separate worker process with a memory limit (`JOB_MEMORY_MB`) and a time
  limit (`JOB_TIMEOUT_SECONDS`). A job that hits either is stopped, its sender
  gets a message saying so, and the worker is replaced. Each concurrent job has
  its own worker, so memory use grows with `HEAVY_CONCURRENCY`.
- **Nothing is stored on the server.** Each request works in a scratch directory that is
  deleted before the response goes out, so visitors' images are never kept and
  the disk cannot fill. A trace posted back to `/stl/generate` is treated as
  untrusted input: its shape, size and coordinates are checked before it
  reaches the mesher.
- **Uploads are bounded** by `MAX_UPLOAD_BYTES`, `MAX_TRACE_BYTES` and a
  decompression-bomb guard.
- **Security headers** (CSP, `X-Frame-Options`, `nosniff`, referrer policy) are
  set on every response.
- Want it semi-private? Set `ACCESS_PASSWORD` and `SESSION_SECRET` and the app
  puts a passphrase page in front of everything.

### Free tier, in about three minutes

The repo ships a `render.yaml` blueprint for [Render](https://render.com),
which runs it as a native Python service with no Docker image and no credit
card. Sign in with GitHub, choose **New → Blueprint**, pick this repo, and
click **Apply**. It redeploys on every push to the branch you choose.

Three things to know about the free plan:

- **512 MB of RAM**, so the blueprint sets `REMBG_ENABLED=false`. Photo
  background removal loads a ~170 MB U2Net model and will not fit. Outlines,
  logos and photos on a plain background all still work.
- **It sleeps after about 15 minutes idle** and takes roughly a minute to wake.
  The app retries through the wake-up rather than showing an error.
- **The disk is ephemeral**, which does not matter: the app never writes
  anything that has to survive. Your source, outline and cutter live in the
  browser, so a restart in the middle of a session loses nothing.

### Two sites from one repository

Every push to `main` updates both, if both hosts are connected to the repo:

- **Vercel** gets the browser version, as plain files that never sleep.
  `vercel.json` sets it up. Work it can't do in an old browser goes to the
  Render address in that file, so change it if yours differs.
- **Render** gets the server version, as above.

Vercel also publishes a trial copy of every other branch.

For photo AI and no sleeping, any container or Python host works: Cloud Run,
Fly.io, Railway, a small VPS. Use the full `requirements.txt` and the
`Dockerfile` there.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | _(unset)_ | Enables text-to-outline generation via the OpenAI Images API. Unset, the "Describe" tab is hidden and the endpoint returns HTTP 402. |
| `REMBG_ENABLED` | `true` | Background removal for photographic images. Set `false` to fall back to Felzenszwalb graph-cut segmentation, which is faster and less accurate. Turn it off below ~2 GB of RAM; rembg loads a ~170 MB U2Net model at startup. |
| `MAX_UPLOAD_BYTES` | `20971520` | Largest accepted upload (20 MB). |
| `MAX_TRACE_BYTES` | `4194304` | Largest trace accepted by `/stl/generate` (4 MB). A typical outline is a few KB. |
| `MAX_TRACE_PIXELS` | `2000000` | Bigger images are downscaled before tracing. Peak memory scales with pixel count, since the extractor works in LAB float64 at 24 bytes per pixel, so a 12 MP phone photo would otherwise peak near 1 GB and OOM a small instance. Outlines are normalised to 0–1 and simplified, so the extra resolution changes nothing in the result. `0` disables. |
| `ACCESS_PASSWORD` | _(unset)_ | Puts the whole app behind a passphrase login. Leave unset for an open site. |
| `SESSION_SECRET` | _(unset)_ | Signs login cookies when `ACCESS_PASSWORD` is set. Any long random string; setting it lets sessions survive restarts and replicas. |
| `RATE_LIMIT_PER_MINUTE` | `20` | Heavy pipeline POSTs allowed per client IP per minute, HTTP 429 beyond that. `0` disables. |
| `HEAVY_CONCURRENCY` | `2` | Trace and mesh jobs allowed at once. Extra requests queue briefly, then get HTTP 503. `0` disables. |
| `JOB_MEMORY_MB` | `360`, or `0` with rembg on | Memory one job may allocate on top of the idle worker, HTTP 422 beyond that. The default fits a 512 MB instance running one job at a time; it handles 50 MP images and 40x40 grids, unless the cutting edge is also set much taller than usual. Raise it if you have more RAM. `0` disables. Linux only. |
| `JOB_TIMEOUT_SECONDS` | `120` | How long one job may run before it is stopped, HTTP 422. |
| `HEAVY_QUEUE_TIMEOUT_SECONDS` | `30` | How long a request waits for a free job slot before giving up with a 503. |
| `FRAME_ANCESTORS` | `'self'` | CSP `frame-ancestors`, i.e. who may embed the app in an iframe. Set e.g. `'self' https://example.com` to allow embedding elsewhere. |

## How the cutter is shaped

The wall stands around your outline and its inner face is straight the whole
way up, so the cookie is the outline at the width you asked for, however thick
the wall or wide the rim. All the shaping happens on the outside: the rim steps
outward at the base, and the wall tapers to a thin edge at the cutting end.

That puts the widest, flattest surface at `z=0`, so it prints rim-down on the
bed with no supports and the cutting edge pointing up.

Tight inner corners are rounded by a configurable amount before the wall is
built, because the wall has to reach into them and would end in a sliver too
thin to print.

Pixel stairs are taken out of the traced line before it becomes a wall, so
curves come out as curves. The simplified outline stays within about 0.02 mm of
the smoothed one on a 95 mm cutter.

One thing that surprises people: many slicers display a closed solid with a
void inside as if it were solid. Use section or cut view to confirm the cavity
is really there.

## Tests

```bash
pip install -r requirements.txt
pytest
```

CI additionally runs a smoke test end to end, from a picture to an STL on disk
and from a grid spec to an STL on disk.

## License

MIT. Original project © seaburr, modifications © ojaber. See `LICENSE`.
