# Installation

The tested platform was Jetson Orin Nano, Ubuntu 22.04, Python 3.10, NumPy 1.26.4, SciPy 1.15.3, OpenCV 4.11 and a custom Open3D 0.20 CUDA build. The repository requirements specify NumPy >=1.24,<2, SciPy >=1.10, OpenCV >=4.8, Open3D >=0.18 and Pillow >=10. CUDA is not required by the Python algorithm interfaces; generic installations are not benchmarked here.

On a conventional supported desktop Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Jetson, preserve the working architecture-compatible Open3D installation. Do not blindly replace it with a generic pip wheel. Activate the existing environment (`conda activate open3d_cuda` in the benchmark setup) and check imports:

```bash
python -c 'import numpy, scipy, cv2, open3d; print(numpy.__version__, scipy.__version__, cv2.__version__, open3d.__version__)'
python -m examples.evaluate_async --help
```

Run the script-style tests from the repository root:

```bash
for f in tests/test_*.py; do
  m=${f%.py}
  python -m "${m//\//.}" || exit 1
done
```

These checks do not substitute for dataset replay or platform-specific validation.
