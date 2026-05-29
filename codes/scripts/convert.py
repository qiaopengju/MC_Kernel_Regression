import pyexr
import numpy as np
from glob import glob
from tqdm import tqdm
import sys
sys.path.append('.')
sys.path.append('codes')

from utils.utils import *

SCENES = [
    # 'bathroom',
    # 'bedroom',
    # 'classroom',
    # 'furball',
    # 'spaceship',
    # 'staircase',
    # 'dining-room',
    # 'curly_hair',
    # 'car2',
    # 'dragon',

    # "dragon-2",
    "glass-of-water",
    "staircase2",
    "veach-ajar"
    ]

for scene in SCENES:
    # exr_list = sorted(glob(f'/workspace2/qpj/dataset/{scene}/*.exr'))
    # exr_list = sorted(glob(f'/nas/qpj/dataset/tianshu/dataset/{scene}/*.exr'))
    # exr_list = sorted(glob(f'/nas/qpj/dataset/tianshu/dataset/GT/{scene}/*.exr'))
    # exr_list = sorted(glob(f'/data/qpj/MC_Kernel_regression/data/{scene}/*.exr'))
    exr_list = sorted(glob(f'/nas/qpj/dataset/neuralJS_input/{scene}/*.exr'))
    print(scene, len(exr_list))
    os.makedirs(f'/data/qpj/MC_Kernel_regression/data/{scene}', exist_ok=True)
    for f in tqdm(exr_list):
        image = pyexr.open(f).get_all()
        image['default'] = np.clip(image['default'], 0, np.max(image['default']))
        if 'albedo' in image.keys():
            image['albedo'] = np.clip(image['albedo'], 0, np.max(image['albedo']))
        if 'diffuse' in image.keys():
            image['diffuse'] = np.clip(image['diffuse'], 0, np.max(image['diffuse']))
        if 'specular' in image.keys():
            image['specular'] = np.clip(image['specular'], 0, np.max(image['specular']))
        if 'colorVariance' in image.keys():
            image['colorVariance'] = np.clip(image['colorVariance'], 0, np.max(image['colorVariance']))
            cc = image['colorVariance'].shape[2]
            image['colorVariance'] = np.expand_dims(np.sum(image['colorVariance'] / cc**2, axis=2), axis=2)
        if 'albedoVariance' in image.keys():
            image['albedoVariance'] = np.clip(image['albedoVariance'], 0, np.max(image['albedoVariance']))
            cc = image['albedoVariance'].shape[2]
            image['albedoVariance'] = np.expand_dims(np.sum(image['albedoVariance'] / cc**2, axis=2), axis=2)
        if 'diffuseVariance' in image.keys():
            image['diffuseVariance'] = np.clip(image['diffuseVariance'], 0, np.max(image['diffuseVariance']))
            cc = image['diffuseVariance'].shape[2]
            image['diffuseVariance'] = np.expand_dims(np.sum(image['diffuseVariance'] / cc**2, axis=2), axis=2)
        if 'specularVariance' in image.keys():
            image['specularVariance'] = np.clip(image['specularVariance'], 0, np.max(image['specularVariance']))
            cc = image['specularVariance'].shape[2]
            image['specularVariance'] = np.expand_dims(np.sum(image['specularVariance'] / cc**2, axis=2), axis=2)
        if 'normalVariance' in image.keys():
            image['normalVariance'] = np.clip(image['normalVariance'], 0, np.max(image['normalVariance']))
            cc = image['normalVariance'].shape[2]
            image['normalVariance'] = np.expand_dims(np.sum(image['normalVariance'] / cc**2, axis=2), axis=2)
        for v in image.keys():
            image[v] = np.nan_to_num(image[v])

        # f = f'/qpj/workspace/MC_Kernel_regression/data/train/{file_name(f)}.npy'
        # f = f'/qpj/workspace/MC_Kernel_regression/data/eval/{file_name(f)}.npy'

        # view = file_name(f)[:file_name(f).rindex('-')]
        view = file_name(f)[:file_name(f).rindex('_')]
        view = view.replace('-', '_')
        # get_spp = lambda p: int(re.search(r'-(\d+).exr', os.path.split(p)[-1]).group(1))
        get_spp = lambda p: int(re.search(r'_(\d+).exr', os.path.split(p)[-1]).group(1))
        spp = get_spp(file_name(f))
        f = f'/data/qpj/MC_Kernel_regression/data/{scene}/{view}-{spp:04d}spp.exr.npy'
        np.save(f, image)
        tqdm.write(f)
