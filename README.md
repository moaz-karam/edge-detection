# Edge Detection GUI

A minimal Tkinter app that runs four edge-detection pipelines on an uploaded image.

## Run

```bash
pip install -r requirements.txt
python3 app.py
```

On Linux, Tkinter may need to be installed separately (e.g. `sudo apt install python3-tk`).

## Algorithms

Each module in `algorithms/` exposes `edge_detect(image)`:

- `canny.py` — Gaussian blur + Canny
- `dog.py` — Difference of Gaussians response
- `noise.py` — salt-and-pepper noise + median filtering + Canny
- `histogram.py` — histogram equalization + Canny

Click any result card to open a larger preview (press `Esc` to close it). Both the
main window and the preview are resizable, and all images keep their aspect ratio.
