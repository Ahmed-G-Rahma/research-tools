"""
PDF Merger & Compressor - Simple GUI tool to combine multiple PDF files into one,
or compress a single PDF file down to a target size.

Requirements:
    pip install pypdf pillow

Run:
    python pdf_merger_compressor.py

Usage:
    - Add 2+ PDFs  -> "Merge PDFs"
    - Tick "Compress output" and set a target size range (default 3.8 to 4.0 MB).
      The tool automatically finds the best image quality / resolution that makes
      the result land inside that range.
    - Add 1 PDF    -> tick "Compress output" -> "Compress PDF"

Notes:
    - 1 MB = 1024 x 1024 bytes (the value Windows Explorer shows).
    - A PDF can't be made bigger without adding junk, so if the input is already
      smaller than the minimum target it is saved as-is (no quality loss).
    - Size reduction comes from recompressing images. A PDF that is mostly text or
      vector graphics may not be able to reach a small target.
"""

import io
import math
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from pypdf import PdfWriter, PdfReader

try:
    from PIL import Image

    RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
except ImportError:  # Pillow missing: images can't be recompressed
    Image = None
    RESAMPLE = None

BYTES_PER_MB = 1024 * 1024


# ----------------------------------------------------------------------
# Compression engine (no GUI code in here)
# ----------------------------------------------------------------------
def _build_levels():
    """
    Compression levels ordered from gentlest to most aggressive, as
    (jpeg_quality, image_scale). Both values only ever go down along the list,
    so the output size shrinks steadily and can be found with a binary search.
    """
    # 1) Lower JPEG quality first, at full resolution
    levels = [(q, 1.0) for q in range(95, 34, -1)]
    # 2) If that isn't enough, also shrink the images
    levels += [(35, s / 100) for s in range(99, 14, -1)]
    return levels


LEVELS = _build_levels()


def build_pdf(paths, optimize=False, quality=None, scale=1.0):
    """
    Merge `paths` (in order) and return the PDF as bytes.

    optimize: lossless cleanup (compress content streams, drop duplicate objects)
    quality:  if set, recompress embedded images as JPEG at this quality (10-95)
    scale:    if < 1, also downscale embedded images by this factor
    """
    writer = PdfWriter()
    for path in paths:
        reader = PdfReader(path)
        for page in reader.pages:
            writer.add_page(page)

    if quality is not None and Image is not None:
        seen = set()  # an image shared by several pages must only be processed once
        for page in writer.pages:
            try:
                images = list(page.images)
            except Exception:
                continue
            for img in images:
                try:
                    ref = img.indirect_reference
                    if ref is None or ref.idnum in seen:
                        continue  # inline image, or already handled
                    seen.add(ref.idnum)
                    xobj = ref.get_object()
                    if "/SMask" in xobj or "/Mask" in xobj:
                        continue  # keep transparency intact
                    pil = img.image
                    if scale < 1.0:
                        w, h = pil.size
                        pil = pil.resize(
                            (max(1, round(w * scale)), max(1, round(h * scale))),
                            RESAMPLE,
                        )
                    img.replace(pil, quality=quality)
                except Exception:
                    pass  # unsupported image format: leave it as it is

    if optimize or quality is not None:
        for page in writer.pages:
            try:
                page.compress_content_streams()
            except Exception:
                pass
        try:
            writer.compress_identical_objects()
        except Exception:
            pass

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def compress_to_target(paths, min_b, max_b, status=None):
    """
    Merge/compress `paths` so the result is between min_b and max_b bytes.

    Returns (pdf_bytes, outcome) where outcome is one of:
        "ok"     - size is inside the target range
        "small"  - already smaller than min_b even without recompression
        "below"  - closest fit is a little under min_b
        "above"  - could not get under max_b (returns the smallest result found)
    """

    def say(text):
        if status:
            status(text)

    # Lossless pass first: if that already fits, no quality needs to be sacrificed.
    say("Optimizing (lossless pass)...")
    base = build_pdf(paths, optimize=True)
    if len(base) <= max_b:
        return base, ("ok" if len(base) >= min_b else "small")

    # Binary search for the gentlest level whose output is <= max_b.
    sizes = {}
    best = None  # (level_index, data) with the smallest index that fits so far
    fallback = None  # output of the most aggressive level
    lo, hi = 0, len(LEVELS) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        quality, scale = LEVELS[mid]
        say(f"Trying JPEG quality {quality}, image scale {round(scale * 100)}% ...")
        data = build_pdf(paths, optimize=True, quality=quality, scale=scale)
        sizes[mid] = len(data)
        if mid == len(LEVELS) - 1:
            fallback = data
        if len(data) <= max_b:
            best = (mid, data)
            if len(data) >= min_b:
                return data, "ok"
            hi = mid - 1
        else:
            lo = mid + 1

    if best is None:
        # Even the strongest compression is too big.
        return min(fallback, base, key=len), "above"

    # The search landed under min_b because the next gentler level overshoots
    # max_b. Fine-tune with a slightly reduced image scale at that gentler quality
    # (image size is roughly proportional to scale squared).
    idx, data = best
    if idx > 0 and (idx - 1) in sizes:
        q_hi, s_hi = LEVELS[idx - 1]
        target = (min_b + max_b) / 2
        scale = s_hi * math.sqrt(target / sizes[idx - 1])
        for _ in range(3):
            say("Fine-tuning size...")
            trial = build_pdf(paths, optimize=True, quality=q_hi, scale=scale)
            size = len(trial)
            if max_b >= size > len(data):
                data = trial
            if min_b <= size <= max_b:
                break
            scale *= math.sqrt(target / size)
            if scale >= s_hi:
                break

    return data, ("ok" if min_b <= len(data) <= max_b else "below")


# ----------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------
class PDFMergerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Merger & Compressor")
        self.root.geometry("560x430")
        self.root.minsize(500, 360)

        self.file_paths = []  # holds full paths in merge order
        self.msg_queue = queue.Queue()  # messages from the worker thread
        self.busy = False

        self._build_ui()

    def _build_ui(self):
        # --- Top buttons ---
        top_frame = tk.Frame(self.root, pady=10)
        top_frame.pack(fill="x", padx=10)

        tk.Button(top_frame, text="Add PDF(s)", command=self.add_files, width=12).pack(side="left", padx=5)
        tk.Button(top_frame, text="Remove Selected", command=self.remove_selected, width=14).pack(side="left", padx=5)
        tk.Button(top_frame, text="Move Up", command=self.move_up, width=10).pack(side="left", padx=5)
        tk.Button(top_frame, text="Move Down", command=self.move_down, width=10).pack(side="left", padx=5)

        # --- File list ---
        list_frame = tk.Frame(self.root)
        list_frame.pack(fill="both", expand=True, padx=10, pady=5)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            list_frame, selectmode=tk.SINGLE, yscrollcommand=scrollbar.set
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.listbox.yview)

        # --- Status label ---
        self.status_var = tk.StringVar(value="No files added yet.")
        tk.Label(self.root, textvariable=self.status_var, anchor="w", fg="gray").pack(
            fill="x", padx=10
        )

        # --- Compression options ---
        compress_frame = tk.Frame(self.root, pady=5)
        compress_frame.pack(fill="x", padx=10)

        self.compress_var = tk.BooleanVar(value=False)
        self.min_mb_var = tk.DoubleVar(value=3.8)
        self.max_mb_var = tk.DoubleVar(value=4.0)

        tk.Checkbutton(
            compress_frame,
            text="Compress output",
            variable=self.compress_var,
            command=self._on_compress_toggle,
        ).pack(side="left")

        spin_opts = dict(from_=0.1, to=500.0, increment=0.1, width=5, format="%.1f")
        self.target_label = tk.Label(compress_frame, text="Target size (MB):")
        self.min_spin = tk.Spinbox(compress_frame, textvariable=self.min_mb_var, **spin_opts)
        self.to_label = tk.Label(compress_frame, text="to")
        self.max_spin = tk.Spinbox(compress_frame, textvariable=self.max_mb_var, **spin_opts)
        # Hidden until "Compress output" is checked
        self._toggle_target_widgets()

        # --- Bottom: action button + progress ---
        bottom_frame = tk.Frame(self.root, pady=10)
        bottom_frame.pack(fill="x", padx=10)

        self.progress = ttk.Progressbar(bottom_frame, mode="determinate")
        self.progress.pack(fill="x", pady=(0, 8))

        self.action_btn = tk.Button(
            bottom_frame,
            text="Merge PDFs",
            command=self.process_pdfs,
            bg="#4CAF50",
            fg="white",
            height=2,
        )
        self.action_btn.pack(fill="x")

        self._update_action_button()

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------
    def _toggle_target_widgets(self):
        widgets = [self.target_label, self.min_spin, self.to_label, self.max_spin]
        if self.compress_var.get():
            self.target_label.pack(side="left", padx=(15, 5))
            self.min_spin.pack(side="left")
            self.to_label.pack(side="left", padx=5)
            self.max_spin.pack(side="left")
        else:
            for w in widgets:
                w.pack_forget()

    def _on_compress_toggle(self):
        self._toggle_target_widgets()
        self._update_status()

    def _update_action_button(self):
        """Change the main button label depending on what will happen."""
        n = len(self.file_paths)
        if n == 1:
            text = "Compress PDF"
        elif self.compress_var.get():
            text = "Merge & Compress PDFs"
        else:
            text = "Merge PDFs"
        self.action_btn.config(text=text)

    def _update_status(self):
        n = len(self.file_paths)
        msg = f"{n} file{'s' if n != 1 else ''} added."
        if n == 1 and not self.compress_var.get():
            msg += " Tick 'Compress output' to compress this file."
        self.status_var.set(msg)
        self._update_action_button()

    # ------------------------------------------------------------------
    # File list management
    # ------------------------------------------------------------------
    def add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select PDF files",
            filetypes=[("PDF files", "*.pdf")],
        )
        for p in paths:
            if p not in self.file_paths:
                self.file_paths.append(p)
                self.listbox.insert(tk.END, os.path.basename(p))
        self._update_status()

    def remove_selected(self):
        selection = self.listbox.curselection()
        if not selection:
            return
        index = selection[0]
        self.listbox.delete(index)
        del self.file_paths[index]
        self._update_status()

    def move_up(self):
        sel = self.listbox.curselection()
        if not sel or sel[0] == 0:
            return
        i = sel[0]
        self._swap(i, i - 1)
        self.listbox.selection_set(i - 1)

    def move_down(self):
        sel = self.listbox.curselection()
        if not sel or sel[0] == len(self.file_paths) - 1:
            return
        i = sel[0]
        self._swap(i, i + 1)
        self.listbox.selection_set(i + 1)

    def _swap(self, i, j):
        self.file_paths[i], self.file_paths[j] = self.file_paths[j], self.file_paths[i]
        text_i = self.listbox.get(i)
        text_j = self.listbox.get(j)
        self.listbox.delete(min(i, j), max(i, j))
        if i < j:
            self.listbox.insert(i, text_j)
            self.listbox.insert(j, text_i)
        else:
            self.listbox.insert(j, text_i)
            self.listbox.insert(i, text_j)

    # ------------------------------------------------------------------
    # Merge / compress
    # ------------------------------------------------------------------
    def process_pdfs(self):
        if self.busy:
            return

        n = len(self.file_paths)
        compress = self.compress_var.get()

        if n == 0:
            messagebox.showwarning("No files", "Add at least one PDF file.")
            return

        if n == 1 and not compress:
            messagebox.showwarning(
                "Nothing to do",
                "With a single file there is nothing to merge.\n\n"
                "Tick 'Compress output' to compress it.",
            )
            return

        min_b = max_b = 0
        if compress:
            if Image is None:
                messagebox.showerror(
                    "Pillow required",
                    "Compressing images needs the Pillow library.\n\n"
                    "Install it with:\n    pip install pillow",
                )
                return
            try:
                min_mb = float(self.min_mb_var.get())
                max_mb = float(self.max_mb_var.get())
            except (tk.TclError, ValueError):
                messagebox.showwarning(
                    "Invalid target size",
                    "Enter numbers for the target size, for example 3.8 to 4.0.",
                )
                return
            if min_mb <= 0 or max_mb < min_mb:
                messagebox.showwarning(
                    "Invalid target size",
                    "The minimum must be above 0 and not larger than the maximum.",
                )
                return
            min_b = int(min_mb * BYTES_PER_MB)
            max_b = int(max_mb * BYTES_PER_MB)

        single_mode = n == 1

        # Suggest a sensible default file name when compressing one file
        dialog_kwargs = {}
        if single_mode:
            src = self.file_paths[0]
            base, _ = os.path.splitext(os.path.basename(src))
            dialog_kwargs["initialdir"] = os.path.dirname(src)
            dialog_kwargs["initialfile"] = f"{base}_compressed.pdf"

        output_path = filedialog.asksaveasfilename(
            title="Save compressed PDF as" if single_mode else "Save merged PDF as",
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            **dialog_kwargs,
        )
        if not output_path:
            return

        # Never overwrite one of the source files
        for p in self.file_paths:
            if os.path.exists(output_path) and os.path.samefile(p, output_path):
                messagebox.showwarning(
                    "Choose another name",
                    "The output file can't be the same as one of the input files.",
                )
                return

        # Do the heavy work in a background thread so the window stays responsive
        self._begin_busy()
        threading.Thread(
            target=self._job,
            args=(list(self.file_paths), output_path, compress, single_mode, min_b, max_b),
            daemon=True,
        ).start()
        self.root.after(100, self._poll_queue)

    def _begin_busy(self):
        self.busy = True
        self.action_btn.config(state="disabled")
        self.progress.config(mode="indeterminate")
        self.progress.start(12)

    def _end_busy(self):
        self.busy = False
        self.progress.stop()
        self.progress.config(mode="determinate", value=0)
        self.action_btn.config(state="normal")
        self._update_status()

    def _job(self, paths, output_path, compress, single_mode, min_b, max_b):
        """Runs in the worker thread. Talks to the GUI only through msg_queue."""
        put = self.msg_queue.put
        try:
            original_size = sum(os.path.getsize(p) for p in paths)

            if not compress:
                put(("status", "Merging..."))
                data = build_pdf(paths)
                with open(output_path, "wb") as f:
                    f.write(data)
                put(("done", "info", f"Merged PDF saved to:\n{output_path}"))
                return

            data, outcome = compress_to_target(
                paths, min_b, max_b, status=lambda s: put(("status", s))
            )
            with open(output_path, "wb") as f:
                f.write(data)

            size = len(data)
            lo_mb, hi_mb = min_b / BYTES_PER_MB, max_b / BYTES_PER_MB
            action = "Compressed" if single_mode else "Merged & compressed"
            text = (
                f"{action} PDF saved to:\n{output_path}\n\n"
                f"Size: {original_size / BYTES_PER_MB:.2f} MB → {size / BYTES_PER_MB:.2f} MB"
            )
            level = "info"
            if outcome == "ok":
                text += f"\nWithin the {lo_mb:.1f}-{hi_mb:.1f} MB target."
            elif outcome == "small":
                text += (
                    f"\n\nThe result is already smaller than {lo_mb:.1f} MB, so it was "
                    "saved without any quality loss (a PDF can't be enlarged to reach "
                    "the minimum)."
                )
            elif outcome == "below":
                text += (
                    f"\n\nClosest possible fit: slightly under {lo_mb:.1f} MB."
                )
            else:  # "above"
                level = "warning"
                text += (
                    f"\n\nCouldn't reach {hi_mb:.1f} MB: this is the smallest size possible. "
                    "The PDF probably contains mostly text or vector graphics rather "
                    "than images, which can't be compressed much further."
                )
            put(("done", level, text))
        except Exception as e:
            put(("error", str(e)))

    def _poll_queue(self):
        """Runs in the GUI thread: shows progress text and the final result."""
        finished = False
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                if msg[0] == "status":
                    self.status_var.set(msg[1])
                    continue
                finished = True
                self._end_busy()
                if msg[0] == "done":
                    _, level, text = msg
                    if level == "info":
                        messagebox.showinfo("Success", text)
                    else:
                        messagebox.showwarning("Saved, with a note", text)
                else:
                    messagebox.showerror("Error", f"Something went wrong:\n{msg[1]}")
                break
        except queue.Empty:
            pass
        if not finished:
            self.root.after(100, self._poll_queue)


def main():
    root = tk.Tk()
    app = PDFMergerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()