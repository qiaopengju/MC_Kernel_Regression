import numpy as np
import pyexr
import time
import glob
import sys
sys.path.append('codes')
from utils.utils import *

SSD1 = '/ssd1/qpj/dataset'
PWD = 'data/train'

SCENES = glob(f'{SSD1}/*.npy')

for npy in SCENES:
    t = time.time()
    img_npy = np.load(npy, allow_pickle=True).item()
    print(time.time() - t, 'np load')

    exr = f"{PWD}/{file_name(npy).split('.npy')[0]}"
    t = time.time()
    img_exr = pyexr.open(exr).get_all()
    print(time.time() - t, 'exr load')

    assert file_name(npy.split('.npy')[0]) == file_name(exr)