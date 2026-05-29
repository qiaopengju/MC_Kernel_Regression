import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
from sklearn.decomposition import PCA

from utils.options import Options
from utils.utils import *
from utils.loss import *
from model.model import *
from utils.buffer import *
from model.kpcn import KPCN, KPCN_total
from PD.pd import PDNet, compute_sure, feature


def initialize_model():
    diffNet = KPCN('diffuse')
    specNet = KPCN('specular')
    load_checkpoint('checkpoints/kpcn_diffuse/last.pth', diffNet, optim.Adam(diffNet.parameters()))
    load_checkpoint('checkpoints/kpcn_specular/last.pth', specNet, optim.Adam(specNet.parameters()))
    denoiser = KPCN_total(diffNet, specNet)

    denoiser.cuda(cfg['gpu'])
    model = PDNet()
    model.cuda(cfg['gpu'])

    (total_num, trainable_num) = get_parameter_number(model)
    print(denoiser)
    print(model)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')

    return model, denoiser


def load_checkpoint(cp_file: str, model: nn.Module, optimizer):
    state = State(model, cfg, optimizer)
    state.load(cp_file, cfg['gpu'])
    return state


def test(scene):
    # data, spp_list = process_npy_scene(scene, device)
    scene_name = file_name(scene)
    # get_spp = lambda p: int(re.search(r'-(\d+).exr', file_name(p)).group(1))
    get_spp = lambda p: int(re.search(r'_(\d+).exr', file_name(p)).group(1))
    exr_list = sorted(list(glob(f'{scene}-*.exr')), key=get_spp)
    spp_list = sorted(list(set(get_spp(exr) for exr in exr_list)))
    data = list()
    for fn in exr_list:
        image = pyexr.open(fn).get_all()
        image = process_img(image)
        data.append(image)

    ref_img = image_to_tensor(data[-1]['default'], batch=True, device=device)

    # save ref image
    path = '/nas/qpj/Consistency_Denoising'

    # writer = SummaryWriter(f"/nas/qpj/results/log/test-{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    print(scene_name)
    for i, input_img in enumerate(data[0:-1]):
    # for i, input_img in enumerate(data):
        sure = compute_sure(denoiser, input_img, device)
        input_img = dict_to_tensor(input_img, batch=True, device=device)
        den = denoiser(input_img)
        result, alpha, alpha_t, t = model({
            'hdr': input_img['default'],
            'den': den,
            'var': input_img['colorVariance'],
            'sure': image_to_tensor(sure, batch=True, device=device)
        }, infer=True)

        # for name, cri in criterion.items():
        #     loss = cri(result, ref_img)
        #     writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss, spp_list[i])

        # save results
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/PD/{scene_name}-{spp_list[i]}.exr", image=result)
        save_image(f"{path}/{str.upper(cfg['tag'])}/{scene_name}/{scene_name}_{spp_list[i]}.exr", image=result)
        save_image(f"{path}/{str.upper(cfg['tag'])}/{scene_name}/fea/alpha-t-test_{spp_list[i]}.exr", image=alpha_t)
        save_image(f"{path}/{str.upper(cfg['tag'])}/{scene_name}/fea/alpha-wo-t_{spp_list[i]}.exr", image=alpha)
        save_image(f"{path}/{str.upper(cfg['tag'])}/{scene_name}/fea/t_{spp_list[i]}.exr", image=t)


if __name__ == '__main__':
    opt = Options()
    cfg = opt.opt
    print(cfg)
    device = torch.device(f"cuda:{cfg['gpu']}")
    time_s = time.strftime('%m-%d-%h-%M', time.localtime())

    model, denoiser = initialize_model()

    state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), model, optim.Adam(model.parameters(), lr=1e-5))
    start_epoch = state.epoch + 1
    print(f"epoch: {start_epoch}, {cfg['tag']}")

    # writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['test_loss']}-{time_s}")

    # test_scenes = get_scene_name_list(cfg['test_path'])
    test_scenes = get_scene_name_list(cfg['test_path'], suffix='exr')
    # state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)

    criterion = dict()
    for cri in cfg['test_loss']:
        criterion[cri] = get_loss_function(cri)
        
    model.eval()
    with torch.no_grad():
        # for scene in test_scenes:
            # test(scene)
        input_img = load_image('/nas/qpj/hair-00128.exr')
        sure = compute_sure(denoiser, input_img, device)
        input_img = dict_to_tensor(input_img, batch=True, device=device)
        den = denoiser(input_img)
        result, alpha, alpha_t, t = model({
            'hdr': input_img['default'],
            'den': den,
            'var': input_img['colorVariance'],
            'sure': image_to_tensor(sure, batch=True, device=device)
        }, infer=True)
        pyexr.write('/nas/qpj/PD-KPCN.exr', tensor_to_image(result))