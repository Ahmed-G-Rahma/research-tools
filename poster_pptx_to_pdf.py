
from pathlib import Path
import subprocess
import tempfile
import shutil
import os

# ============================================================
# INPUT: YOUR A0 POSTER
# ============================================================
pptx_path = Path(r"path\to\your\poster.pptx")

pdf_path = pptx_path.with_suffix(".pdf")

# ============================================================
# FIND LIBREOFFICE
# ============================================================
possible_paths = [
    Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
    Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
]

soffice = next(
    (p for p in possible_paths if p.is_file()),
    None
)

if soffice is None:
    raise FileNotFoundError(
        "LibreOffice was not found. Install it, or update "
        "possible_paths to point to soffice.exe."
    )

if not pptx_path.is_file():
    raise FileNotFoundError(
        f"PowerPoint file not found:\n{pptx_path}"
    )

# ============================================================
# MAXIMUM-PRESERVATION PDF OPTIONS
# ============================================================
# Lossless compression: avoids JPEG losses during PDF export.
# Disable downsampling: preserve original embedded image pixels.
# Vector content remains vector wherever supported by the
# document and LibreOffice export engine.

pdf_filter = (
    'pdf:impress_pdf_Export:'
    '{"UseLosslessCompression":{"type":"boolean","value":"true"},'
    '"Quality":{"type":"long","value":"100"},'
    '"ReduceImageResolution":{"type":"boolean","value":"false"},'
    '"MaxImageResolution":{"type":"long","value":"1200"},'
    '"UseTaggedPDF":{"type":"boolean","value":"true"}}'
)

# Use a temporary output directory so a failed conversion
# never destroys the existing PDF.
with tempfile.TemporaryDirectory(
    prefix="poster_pdf_",
    dir=str(pptx_path.parent)
) as temporary_directory:

    temp_root = Path(temporary_directory)
    output_dir = temp_root / "output"
    profile_dir = temp_root / "lo_profile"

    output_dir.mkdir()

    command = [
        str(soffice),
        f"-env:UserInstallation={profile_dir.as_uri()}",
        "--headless",
        "--convert-to",
        pdf_filter,
        "--outdir",
        str(output_dir),
        str(pptx_path),
    ]

    print("Starting high-quality PDF export...")
    print("Image downsampling: DISABLED")
    print("Image compression: LOSSLESS")
    print("Vector preservation: ENABLED WHERE SUPPORTED")

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    generated_pdf = output_dir / pdf_path.name

    if result.returncode != 0:
        raise RuntimeError(
            "LibreOffice conversion failed.\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    if not generated_pdf.is_file():
        raise RuntimeError(
            "The PDF was not created.\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    if generated_pdf.stat().st_size == 0:
        raise RuntimeError("The generated PDF is empty.")

    # Replace the old PDF only after successful export.
    # The original PPTX remains untouched.
    os.replace(generated_pdf, pdf_path)

    print("\nSUCCESS!")
    print(f"PDF: {pdf_path}")
    print(
        f"PDF size: "
        f"{pdf_path.stat().st_size / (1024 * 1024):.2f} MB"
    )
    print("Original PowerPoint preserved.")
