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
            cfg['kernel_size'],
            shrink_by_spp=False,
            is_resnet=False
        )
        load_checkpoint('checkpoints/kernel_consistent_wo_shrink/last.pth', model, optim.Adam(model.parameters()))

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

    mkdir('/nas/qpj/dataset/myJSDataset')
    mkdir('/nas/qpj/dataset/myJSDataset/input')
    mkdir('/nas/qpj/dataset/myJSDataset/biased')
    mkdir('/nas/qpj/dataset/myJSDataset/target')
    SCENE = [
        'bathroom',
        # 'bedroom',
        # 'car2',
        # 'classroom',
        # 'dining-room',

        # 'spaceship',
        # 'staircase'
    ]
    # get_view = lambda p: file_name(p)[:file_name(p).rfind('_32.exr')]
    get_view = lambda p: file_name(p)[:file_name(p).rfind('_32-00032.exr')]
    OUT_PATH = '/nas/qpj/project/NeuralJS_combiner/data/train'

    for scene in SCENE:
        scene_fn = sorted(glob(f'/nas/qpj/dataset/new32__/{scene}/*.exr'))
        for in_fn in tqdm(scene_fn):
            view = get_view(in_fn)
            ref_fn = glob(f'/nas/qpj/dataset/tianshu/dataset/GT/{scene}/{view}*.exr')
            if len(ref_fn) > 0:
                in_img = load_image(in_fn)
                if np.min(2.0 * in_img['default'] - in_img['colorA']) < 0.0:
                    print(f'skip {in_fn}')
                    continue
                if np.min(2.0 * in_img['albedo'] - in_img['albedoA']) < 0.0:
                    print(f'skip {in_fn}')
                    continue
                gt_img = load_image(ref_fn[0], ref=True)
                # x = dict_to_tensor({
                #     'diffuse': in_img['diffuse'],
                #     'diffuseVariance': in_img['diffuseVariance'],
                #     'albedo': in_img['albedo'],
                #     'normal': in_img['normal'],
                #     'normalVariance': in_img['normalVariance'],
                #     'depth': in_img['depth'],
                #     'depthVariance': in_img['depthVariance'],
                #     'specular': in_img['specular'],
                #     'specularVariance': in_img['specularVariance'],
                # }, batch=True, device=device)
                # xA = dict_to_tensor({
                #     'diffuse': in_img['diffuseA'],
                #     'diffuseVariance': in_img['diffuseVarianceA'],
                #     'albedo': in_img['albedoA'],
                #     'normal': in_img['normalA'],
                #     'normalVariance': in_img['normalVarianceA'],
                #     'depth': in_img['depthA'],
                #     'depthVariance': in_img['depthVarianceA'],
                #     'specular': in_img['specularA'],
                #     'specularVariance': in_img['specularVarianceA'],
                # }, batch=True, device=device)
                # xB = dict_to_tensor({
                #     'diffuse': 2.0 * in_img['diffuse'] - in_img['diffuseA'],
                #     'diffuseVariance': in_img['diffuseVarianceB'],
                #     'albedo': 2.0 * in_img['albedo'] - in_img['albedoA'],
                #     'normal': 2.0 * in_img['normal'] - in_img['normalA'],
                #     'normalVariance': in_img['normalVarianceB'],
                #     'depth': 2.0 * in_img['depth'] - in_img['depthA'],
                #     'depthVariance': in_img['depthVarianceB'],
                #     'specular': fmaxf(2.0 * in_img['specular'] - in_img['specularA'], 0.0),
                #     'specularVariance': in_img['specularVarianceB'],
                # }, batch=True, device=device)
                x = dict_to_tensor({
                    'default': in_img['default'],
                    'colorVariance': in_img['colorVariance'],
                    'diffuse': in_img['diffuse'],
                    'diffuseVariance': in_img['diffuseVariance'],
                    'albedo': in_img['albedo'],
                    'albedoVariance': in_img['albedoVariance'],
                    'normal': in_img['normal'],
                    'normalVariance': in_img['normalVariance'],
                    'depth': in_img['depth'],
                    'depthVariance': in_img['depthVariance'],
                    'specular': in_img['specular'],
                    'specularVariance': in_img['specularVariance'],
                }, batch=True, device=device)
                xA = dict_to_tensor({
                    'default': in_img['colorA'],
                    'colorVariance': in_img['colorVarianceA'],
                    'diffuse': in_img['diffuseA'],
                    'diffuseVariance': in_img['diffuseVarianceA'],
                    'albedo': in_img['albedoA'],
                    'albedoVariance': in_img['albedoVarianceA'],
                    'normal': in_img['normalA'],
                    'normalVariance': in_img['normalVarianceA'],
                    'depth': in_img['depthA'],
                    'depthVariance': in_img['depthVarianceA'],
                    'specular': in_img['specularA'],
                    'specularVariance': in_img['specularVarianceA'],
                }, batch=True, device=device)
                xB = dict_to_tensor({
                    'default': 2.0 * in_img['default'] - in_img['colorA'],
                    'colorVariance': in_img['colorVarianceB'],
                    'diffuse': 2.0 * in_img['diffuse'] - in_img['diffuseA'],
                    'diffuseVariance': in_img['diffuseVarianceB'],
                    'albedo': 2.0 * in_img['albedo'] - in_img['albedoA'],
                    'albedoVariance': in_img['albedoVarianceB'],
                    'normal': 2.0 * in_img['normal'] - in_img['normalA'],
                    'normalVariance': in_img['normalVarianceB'],
                    'depth': 2.0 * in_img['depth'] - in_img['depthA'],
                    'depthVariance': in_img['depthVarianceB'],
                    'specular': fmaxf(2.0 * in_img['specular'] - in_img['specularA'], 0.0),
                    'specularVariance': in_img['specularVarianceB'],
                }, batch=True, device=device)


                with torch.no_grad():
                    ret = model(x)
                    subA = model(xA)
                    subB = model(xB)
                save_image(f'{OUT_PATH}/biased/{view}-32spp_{mode}_subA.exr', subA)
                save_image(f'{OUT_PATH}/biased/{view}-32spp_{mode}_subB.exr', subB)
                save_image(f'{OUT_PATH}/biased/{view}-32spp_{mode}.exr', ret)

                # save ref, sub, in_img
                in_img = pyexr.open(in_fn).get_all()
                in_img = process_img(in_img, squeeze_var=False)
                data = {
                    'default': in_img['default'],
                    'colorVariance': in_img['colorVariance'],
                    'subColorA': in_img['colorA'],
                    'albedo': in_img['albedo'],
                    'albedoA': in_img['albedoA'],
                    'normal': in_img['normal'],
                    'normalA': in_img['normalA'],
                    'visibility': in_img['visibility'],
                    'visibilityA': in_img['visibilityA'],
                    'depth': in_img['depth'],
                    'depthA': in_img['depthA'],
                }
                assert np.min(2.0 * in_img['default'] - in_img['colorA']) >= 0.0
                assert np.min(2.0 * in_img['albedo'] - in_img['albedoA']) >= 0.0
                save_image(f'{OUT_PATH}/input/{view}-32spp.exr', data)
                save_image(f'{OUT_PATH}/target/{view}.exr', gt_img)

    # for (in_fn, ref_fn) in tqdm(dataset.image_files_pair):
    #     spp = get_spp(in_fn)
    #     if spp != 64:
    #         continue
    #     fn = file_name_wo_suffix(in_fn)
    #     scene = fn[:fn.rfind('-')]
    #     sub_fn = join_path(path_folder(in_fn), f'{scene}-0032spp.exr.npy')
    #     # in_img = dict_to_tensor(np.load(in_fn, allow_pickle=True).item(), batch=True, device=device)
    #     # subA_img = dict_to_tensor(np.load(sub_fn, allow_pickle=True).item(), batch=True, device=device)
    #     # ref_img = np.load(ref_fn, allow_pickle=True).item()['default']
    #     # subB_img = {}
    #     # for k in in_img.keys():
    #     #     subB_img[k] = fmaxf(2.0*in_img[k] - subA_img[k], 0.0)
    #     # with torch.no_grad():
    #     #     ret = model(in_img)
    #     #     olsA = model(subA_img)
    #     #     olsB = model(subB_img)
    #     # save_image(f'/nas/qpj/dataset/biased/biased/{scene}_64_kpcn_subA.exr', olsA)
    #     # save_image(f'/nas/qpj/dataset/biased/biased/{scene}_64_kpcn_subB.exr', olsB)
    #     # save_image(f'/nas/qpj/dataset/biased/biased/{scene}_64_kpcn.exr', ret)
    #     # save_image(f'/nas/qpj/dataset/biased/input/{scene}_64.exr', in_img['default'])
    #     # save_image(f'/nas/qpj/dataset/biased/target/{scene}.exr', ref_img)

    #     in_img = np.load(in_fn, allow_pickle=True).item()
    #     subA_img = np.load(sub_fn, allow_pickle=True).item()
    #     pyexr.write(f'/nas/qpj/dataset/biased/input/{scene}_64.exr', {
    #         'default': in_img['default'],
    #         'colorVariance': in_img['colorVariance'],
    #         'albedo': in_img['albedo'],
    #         'normal': in_img['normal'],
    #         'visibility': in_img['visibility'],
    #         'depth': in_img['depth'],
    #         'subColorA': subA_img['default'],
    #         'albedoA': subA_img['albedo'],
    #         'normalA': subA_img['normal'],
    #         'visibilityA': subA_img['visibility'],
    #         'depthA': subA_img['depth'],
    #     })