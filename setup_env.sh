#!/bin/bash
# Run ONCE on the master/login node (192.XXX.XXX.XX). Sets up the Python env.
set -e
if [ ! -d "$HOME/torch-env" ]; then
  echo "Creating venv ~/torch-env"; python3 -m venv "$HOME/torch-env"
fi
source "$HOME/torch-env/bin/activate"
python -m pip install --upgrade pip
# keep an existing CUDA torch build if present; otherwise install one
if python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "Existing CUDA torch detected -- keeping it."
else
  echo "Installing torch+torchvision (CUDA 12.1 build; change index-url if your CUDA differs)"
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
fi
pip install numpy opencv-python-headless scikit-learn scipy matplotlib seaborn ptflops gdown
echo "ENV READY. Activate with: source ~/torch-env/bin/activate"
