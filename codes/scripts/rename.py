from glob import glob
import os

path = 'data/neuralJS-test'

SCENES = glob(path+'/*.exr')
for old_name in SCENES:
    file_name = os.path.split(old_name)[-1]
    scene, spp_exr = file_name.split('_')
    scene = scene.replace('-', '_')
    new_name = f'{path}/{scene}-{spp_exr}'
    os.rename(old_name, new_name)