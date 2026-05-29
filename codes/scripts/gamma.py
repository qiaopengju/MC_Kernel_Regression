import numpy as np
import sys
sys.path.append('codes')
from utils.utils import *

alpha = lambda Xg, S, Vg: Xg*Xg * S / (Vg + 1e-6)
beta  = lambda Xg, S, Vg: Vg / (Xg * S + 1e-6)

OUT = '/nas/qpj/results/gamma'
ref = '/data/qpj/data/ssd4_data/new_scene/L3D124S8ENDIDQ5SGYUI5L7GLUF3P3XS888-131064spp.exr'
img = load_image(ref)

Xg = np.ndarray.flatten(img['default'])
Vg = np.ndarray.flatten(img['colorVariance'])
h, w, cc = img['default'].shape

mkdir(OUT)
for n in range(4, 18):
    spp = np.power(2, n)
    ret = np.random.gamma(alpha(Xg, spp, Vg), beta(Xg, spp, Vg), h*w*cc)
    ret = np.reshape(ret, (h, w, cc))
    save_image(f'{OUT}/{spp}spp.exr', ret, hdr=True)