# research-tools

Small tools I use in my daily research on two-phase flow and thermosyphons.
I wrote them with help from large language models (LLMs), to make repeated steps faster and semi-automated.

| File | What it does |
|---|---|
| `collect_spatiotemporal_data.py` | Merges one CSV file per time step (position and value) into one table of position against time, plus a transposed copy. |
| `psd_dominant_frequencies.py` | Reads a power spectrum (PSD) from Excel, finds the dominant low frequencies and tests whether other peaks are harmonics. Saves a plot and prints a report. |
| `pdf_merger_compressor.py` | Small window app: merges PDF files and compresses them to a chosen file size. |
| `poster_pptx_to_pdf.py` | Exports an A0 PowerPoint poster to a full-quality PDF with LibreOffice, without a paid licence. |

## Use

Set the file or folder path at the top of each script, then run it with Python 3.

Requirements: `pandas`, `numpy`, `scipy`, `matplotlib`, `openpyxl`, `pypdf`, `pillow`. The poster script needs LibreOffice.

Ahmed G. Rahma, https://ahmed-g-rahma.github.io/
