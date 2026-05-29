import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
from sklearn.decomposition import PCA
import sys
sys.path.append('codes')

from utils.options import Options
from utils.utils import *
from utils.loss import *
from model.model import *
from model.BYOL import BYOL
from model.kpcn import *
from dataset import Dataset

def fmaxf(x, y):
    return np.maximum(x, np.ones_like(x) * y)

def preprocess_radiance(x):
    x = np.nan_to_num(x)
    x = np.clip(x, 0.0, np.max(x))
    return x

def initialize_model():
    if mode == 'kpcn':
        diffNet = KPCN('diffuse')
        specNet = KPCN('specular')
        load_checkpoint('checkpoints/kpcn_diffuse/last.pth', diffNet, optim.Adam(diffNet.parameters()))
        load_checkpoint('checkpoints/kpcn_specular/last.pth', specNet, optim.Adam(specNet.parameters()))
        model = KPCN_total(diffNet, specNet)
    elif mode == 'kr':
        model = Kernel_consistent_regression(
            cfg['embedding_width'],
            cfg['feature_dimension'],
            shrink_by_spp=False,
            is_resnet=False
        )
        load_checkpoint('checkpoints/kernel_consistent_wo_shrink/last.pth', model, optim.Adam(model.parameters()), DDP=False)

    model.cuda(cfg['gpu'])

    (total_num, trainable_num) = get_parameter_number(model)
    print(model)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')

    return model


def load_checkpoint(cp_file: str, model: nn.Module, optimizer):
    state = State(model, cfg, optimizer)
    state.load(cp_file, cfg['gpu'])
    return state


if __name__ == '__main__':
    opt = Options()
    cfg = opt.opt
    print(cfg)
    device = torch.device(f"cuda:{cfg['gpu']}")
    time_s = time.strftime('%m-%d-%h-%M', time.localtime())
    if 'kpcn' in cfg['tag']:
        mode = 'kpcn'
    elif 'kr' in cfg['tag']:
        mode = 'kr'
    else:
        raise Exception('mode error')

    model = initialize_model()

    SCENE = [
        # 'bathroom2',
        # 'coffee',
        # 'glass-of-water',
        # 'kitchen',
        # 'living-room',
        # 'living-room-2',
        # 'living-room-3',
        # 'staircase2',
        # 'veach-ajar'
        # 'curly-hair'
        # 'dragon-2'
        'hair'
    ]
    OUT_PATH = '/nas/qpj/project/NeuralJS_combiner/data/test/'
    # SPP = [16, 32, 64, 128, 256, 512, 1024, 2048]
    SPP = [128]
    # GT_SPP = 16384

    for scene in SCENE:
        # gt_img = pyexr.open(f'/nas/qpj/dataset/neuralJS_input/{scene}/{scene}_{GT_SPP}.exr').get()
        for spp in SPP:
            # in_fn = f'/nas/qpj/dataset/test_tungsten_scene/{scene}/{scene}-{spp:05d}.exr'
            # in_fn = f'/nas/qpj/dataset/neuralJS_input/{scene}/{scene}_{spp}.exr'
            in_fn = f'/nas/qpj/hair-00128.exr'
            in_img = load_image(in_fn)
            x = dict_to_tensor({
                'diffuse': in_img['diffuse'],
                'diffuseVariance': in_img['diffuseVariance'],
                'albedo': in_img['albedo'],
                'normal': in_img['normal'],
                'normalVariance': in_img['normalVariance'],
                'depth': in_img['depth'],
                'depthVariance': in_img['depthVariance'],
                'specular': in_img['specular'],
                'specularVariance': in_img['specularVariance'],
            }, batch=True, device=device)
            xA = dict_to_tensor({
                'diffuse': in_img['diffuseA'],
                'diffuseVariance': in_img['diffuseVarianceA'],
                'albedo': in_img['albedoA'],
                'normal': in_img['normalA'],
                'normalVariance': in_img['normalVarianceA'],
                'depth': in_img['depthA'],
                'depthVariance': in_img['depthVarianceA'],
                'specular': in_img['specularA'],
                'specularVariance': in_img['specularVarianceA'],
                # 'diffuse': in_img['subDiffuseA'],
                # 'diffuseVariance': in_img['subDiffuseAVariance'],
                # 'albedo': in_img['albedo'],
                # 'normal': in_img['normal'],
                # 'normalVariance': in_img['normalVariance'],
                # 'depth': in_img['depth'],
                # 'depthVariance': in_img['depthVariance'],
                # 'specular': in_img['subSpecularA'],
                # 'specularVariance': in_img['subSpecularAVariance'],
            }, batch=True, device=device)
            xB = dict_to_tensor({
                'diffuse': 2.0 * in_img['diffuse'] - in_img['diffuseA'],
                'diffuseVariance': in_img['diffuseVarianceB'],
                'albedo': 2.0 * in_img['albedo'] - in_img['albedoA'],
                'normal': 2.0 * in_img['normal'] - in_img['normalA'],
                'normalVariance': in_img['normalVarianceB'],
                'depth': 2.0 * in_img['depth'] - in_img['depthA'],
                'depthVariance': in_img['depthVarianceB'],
                'specular': fmaxf(2.0 * in_img['specular'] - in_img['specularA'], 0.0),
                'specularVariance': in_img['specularVarianceB'],
                # 'diffuse': in_img['subDiffuseB'],
                # 'diffuseVariance': in_img['subDiffuseBVariance'],
                # 'albedo': in_img['albedo'],
                # 'normal': in_img['normal'],
                # 'normalVariance': in_img['normalVariance'],
                # 'depth': in_img['depth'],
                # 'depthVariance': in_img['depthVariance'],
                # 'specular': in_img['subSpecularB'],
                # 'specularVariance': in_img['subSpecularBVariance'],
            }, batch=True, device=device)


            with torch.no_grad():
                ret = model(x)
                subA = model(xA)
                subB = model(xB)
            save_image(f'{OUT_PATH}/input/{scene}/biased/{scene}_{spp}_kpcn_subA.exr', subA)
            save_image(f'{OUT_PATH}/input/{scene}/biased/{scene}_{spp}_kpcn_subB.exr', subB)
            save_image(f'{OUT_PATH}/input/{scene}/biased/{scene}_{spp}_kpcn.exr', ret)

            # save ref, sub, in_img
            in_img = pyexr.open(in_fn).get_all()
            in_img = process_img(in_img, squeeze_var=False)
            data = {
                'default': in_img['default'],
                'colorVariance': in_img['colorVariance'],
                'subColorA': in_img['colorA'],
                'albedo': in_img['albedo'],
                'albedoA': in_img['albedoA'],
                # 'subColorA': in_img['subColorA'],
                # 'albedo': in_img['albedo'],
                # 'albedoA': in_img['albedo'],

                'normal': in_img['normal'],
                'normalA': in_img['normalA'],
                'visibility': in_img['visibility'],
                'visibilityA': in_img['visibilityA'],
                'depth': in_img['depth'],
                'depthA': in_img['depthA'],
            }
            # assert np.min(2.0 * data['default'] - data['subColorA']) >= 0.0
            # assert np.min(2.0 * in_img['albedo'] - in_img['albedoA']) >= 0.0
            save_image(f'{OUT_PATH}/input/{scene}/{scene}_{spp}.exr', data)
            # save_image(f'{OUT_PATH}/target/{scene}.exr', gt_img)