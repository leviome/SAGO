"""Select the renderer once, before importing optional CUDA extensions."""
import os
import sys

CPU = sys.platform == 'darwin' or os.environ.get('SAGO_DEVICE') == 'cpu'
DEVICE = 'cpu' if CPU else 'cuda:0'
