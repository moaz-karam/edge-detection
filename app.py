import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from algorithms import canny, dog, histogram, noise

ALGORITHMS = [
    ("Canny", canny.edge_detect),
    ("Difference of Gaussians (DoG)", dog.edge_detect),
    ("Noise Addition & Removal", noise.edge_detect),
    ("Histogram Equalization", histogram.edge_detect),
]


def load_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unsupported or unreadable image file.")

    h, w = image.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def to_pil(result):
    if result.ndim == 2:
        return Image.fromarray(result)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


class EdgeDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Edge Detection")
        self.root.geometry("900x850")
        self.root.minsize(780, 720)
        self.root.configure(bg="#f3f4f6")

        self.photos = [None] * len(ALGORITHMS)
        self.full_images = [None] * len(ALGORITHMS)
        self.cards = []
        self.holders = []
        self._last_sizes = [None] * len(ALGORITHMS)
        self._resize_job = None

        self._build_header()
        self._build_grid()

        self.root.bind("<Configure>", self._on_resize)

    def _build_header(self):
        header = tk.Frame(self.root, bg="#f3f4f6")
        header.pack(fill="x", padx=18, pady=(16, 8))

        button = tk.Button(
            header,
            text="Upload Image",
            command=self.upload,
            font=("TkDefaultFont", 10, "bold"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=7,
            cursor="hand2",
        )
        button.pack(side="left")

        self.status = tk.Label(
            header,
            text="Choose an image to begin",
            bg="#f3f4f6",
            fg="#4b5563",
            anchor="w",
        )
        self.status.pack(side="left", padx=14, fill="x", expand=True)

    def _build_grid(self):
        grid = tk.Frame(self.root, bg="#f3f4f6")
        grid.pack(fill="both", expand=True, padx=10, pady=(8, 14))

        for index, (name, _) in enumerate(ALGORITHMS):
            row, col = divmod(index, 2)
            grid.rowconfigure(row, weight=1, uniform="rows")
            grid.columnconfigure(col, weight=1, uniform="cols")

            card = tk.Frame(grid, bg="white", highlightbackground="#d1d5db", highlightthickness=1)
            card.grid(row=row, column=col, padx=8, pady=8, sticky="nsew")
            card.rowconfigure(1, weight=1)
            card.columnconfigure(0, weight=1)

            name_label = tk.Label(
                card,
                text=name,
                bg="white",
                fg="#111827",
                font=("TkDefaultFont", 10, "bold"),
                justify="center",
                wraplength=300,
                height=2,
            )
            name_label.grid(row=0, column=0, pady=(10, 6))
            card.bind(
                "<Configure>",
                lambda event, label=name_label: label.config(
                    wraplength=max(120, event.width - 24)
                ),
            )

            holder = tk.Frame(card, bg="black")
            holder.grid(row=1, column=0, sticky="nsew")
            holder.rowconfigure(0, weight=1)
            holder.columnconfigure(0, weight=1)

            image_label = tk.Label(holder, text="—", bg="black", fg="#6b7280")
            image_label.grid(row=0, column=0, sticky="nsew")

            for widget in (holder, image_label):
                widget.configure(cursor="hand2")
                widget.bind("<Button-1>", lambda _event, i=index: self.preview(i))

            self.holders.append(holder)
            self.cards.append(image_label)

    def upload(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        try:
            image = load_image(path)
        except Exception as exc:
            messagebox.showerror("Could not open image", str(exc))
            return

        self.status.config(text="Processing...")
        self.root.update_idletasks()

        try:
            results = [func(image) for _, func in ALGORITHMS]
        except Exception as exc:
            messagebox.showerror("Processing failed", str(exc))
            self.status.config(text="Choose an image to begin")
            return

        self.photos = [None] * len(ALGORITHMS)
        self._last_sizes = [None] * len(ALGORITHMS)
        for index, result in enumerate(results):
            self.full_images[index] = to_pil(result)
            self.cards[index].config(image="", text="—")

        self.root.update_idletasks()
        self._render_thumbnails()

        self.root.title(f"Edge Detection — {os.path.basename(path)}")
        self.status.config(text="Click any result to enlarge")

    def _on_resize(self, event):
        if event.widget is not self.root:
            return
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(60, self._render_thumbnails)

    def _render_thumbnails(self):
        self._resize_job = None

        for index, pil_image in enumerate(self.full_images):
            if pil_image is None:
                continue

            holder = self.holders[index]
            width = holder.winfo_width()
            height = holder.winfo_height()
            if width < 2 or height < 2:
                continue

            size = (width, height)
            if size == self._last_sizes[index]:
                continue
            self._last_sizes[index] = size

            scale = min(width / pil_image.width, height / pil_image.height)
            target = (
                max(1, round(pil_image.width * scale)),
                max(1, round(pil_image.height * scale)),
            )
            thumbnail = pil_image.resize(target, Image.Resampling.LANCZOS)

            photo = ImageTk.PhotoImage(thumbnail)
            self.photos[index] = photo
            self.cards[index].config(image=photo, text="")

    def preview(self, index):
        pil_image = self.full_images[index]
        if pil_image is None:
            return

        window = tk.Toplevel(self.root)
        window.title(ALGORITHMS[index][0])
        window.configure(bg="#111827")
        window.minsize(360, 280)

        max_width = int(window.winfo_screenwidth() * 0.85)
        max_height = int(window.winfo_screenheight() * 0.85)
        scale = min(max_width / pil_image.width, max_height / pil_image.height)
        window.geometry(
            f"{max(400, round(pil_image.width * scale))}x"
            f"{max(300, round(pil_image.height * scale))}"
        )

        label = tk.Label(window, bg="#111827")
        label.pack(fill="both", expand=True, padx=12, pady=12)

        resize_job = [None]

        def render():
            resize_job[0] = None
            width = label.winfo_width()
            height = label.winfo_height()
            if width < 2 or height < 2:
                return

            fit = min(width / pil_image.width, height / pil_image.height)
            target = (
                max(1, round(pil_image.width * fit)),
                max(1, round(pil_image.height * fit)),
            )
            photo = ImageTk.PhotoImage(
                pil_image.resize(target, Image.Resampling.LANCZOS)
            )
            label.config(image=photo)
            label.image = photo

        def on_configure(event):
            if event.widget is not window:
                return
            if resize_job[0] is not None:
                window.after_cancel(resize_job[0])
            resize_job[0] = window.after(60, render)

        window.bind("<Configure>", on_configure)
        window.bind("<Escape>", lambda _event: window.destroy())
        window.after(50, render)
        window.focus_set()


def main():
    root = tk.Tk()
    EdgeDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
