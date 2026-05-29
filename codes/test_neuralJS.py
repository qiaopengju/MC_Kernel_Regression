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
from model.BYOL import BYOL
from model.kpcn import *
from model.neuralJS import *
from utils.buffer import *


def initialize_model():
    if mode == 'kpcn':
        diffNet = KPCN('diffuse')
        specNet = KPCN('specular')
        load_checkpoint('checkpoints/kpcn_diffuse/last.pth', diffNet, optim.Adam(diffNet.parameters()))
        load_checkpoint('checkpoints/kpcn_specular/last.pth', specNet, optim.Adam(specNet.parameters()))
        denoiser = KPCN_total(diffNet, specNet)
    elif mode == 'kr':
        denoiser = Kernel_consistent_regression(
            cfg['embedding_width'],
            cfg['feature_dimension'],
            shrink_by_spp=False,
            is_resnet=False
        )
        load_checkpoint('checkpoints/kernel_consistent_wo_shrink/last.pth', denoiser, optim.Adam(denoiser.parameters()), DDP=False)

    freeze_model(denoiser)
    denoiser.cuda(cfg['gpu'])
    model = JSNet()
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
    scene_name = file_name(scene)
    # data, spp_list = process_scene(scene, device)
    data, spp_list = process_npy_scene(scene, device)

    ref_img = data[-1]['default']

    # crop
    _, _, h, w = ref_img.shape
    if h % 16 != 0:
        h = h - h%16
    if w % 16 != 0:
        w = w - w%16
    ref_img = crop_like(ref_img, torch.ones(1, 1, h, w))

    # save ref image
    path = '/nas/qpj/results'
    if not path_exits(f"{path}/{scene_name}/ref.{mode}.exr"):
        save_image(f"{path}/{scene_name}/ref.{mode}.exr", image=ref_img, hdr=True)

    writer = SummaryWriter(f"/nas/qpj/results/log/test-{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    writer_denoiser = SummaryWriter(f"/nas/qpj/results/log/test-{mode}-{time_s}")
    pt_writer = SummaryWriter(f"/nas/qpj/results/log/test-PT-{mode}")
    # mkdir(f'results/{scene}')
    # mkdir(f"results/{scene}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    # mkdir(f"results/{scene}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/thumbs")
    print(scene_name)
    xA = data[0]
    for i, input_img in enumerate(data[0:-1]):
        # crop
        # xA = crop_like(xA, torch.ones(1, 1, h, w))
        # xB = crop_like(input_img, torch.ones(1, 1, h, w))

        # xB = {}
        # for k in input_img.keys():
        #     xB[k] = 2.0 * input_img[k] - xA[k]
        #     # xB['specular'] = 
        # with torch.no_grad():
        #     olsA = denoiser(xA)
        #     olsB = denoiser(xB)
        # xB['olsA'] = olsA
        # xB['olsB'] = olsB
        # xA = input_img
        # result, shrinkage = model(xB, DEBUG=True)
        with torch.no_grad():
            olsB = denoiser(input_img)
        result, shrinkage = model({
            'default': input_img['default'],
            'olsA': olsB,
            'colorVariance': input_img['colorVariance']
        }, DEBUG=True)

        for name, cri in criterion.items():
            loss = cri(result, ref_img)
            loss_denoiser = cri(olsB, ref_img)
            pt_loss = cri(input_img['default'], ref_img)
            writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss, spp_list[i])
            writer_denoiser.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss_denoiser, spp_list[i])
            pt_writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", pt_loss, spp_list[i])

        # save pt
        if not path_exits(f"{path}/{scene_name}/{spp_list[i]}spp.exr"):
            save_image(f"{path}/{scene_name}/{spp_list[i]}-{mode}spp.exr", image=input_img[mode], show_info=False)
        # save results
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{spp_list[i]}.den.png", image=result, hdr=True)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/{spp_list[i]}-JS.den.exr", image=result)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/{spp_list[i]}-JS.shrink.exr", image=shrinkage)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/thumbs/{cfg['tag']}-{spp_list[i]}-JS.den.png", image=result, hdr=True)
        rela_l2 = (result - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}-JS.relaL2.exr", image=rela_l2)

        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/{spp_list[i]}-{mode}.den.exr", image=olsB)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/thumbs/{cfg['tag']}-{spp_list[i]}-{mode}.den.png", image=olsB, hdr=True)
        rela_l2_denoiser = (olsB - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}-{mode}.relaL2.exr", image=rela_l2_denoiser)

        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/{spp_list[i]}-{mode}.diff.exr", image=diffB)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/{spp_list[i]}-{mode}.spec.exr", image=specB)

        # ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,model.kernel_size**2//2].unsqueeze(1)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}-{mode}.ratio.exr", image=ratio.expand(-1, 3, -1, -1))
        # ratio_err = falsecolor(ratio.squeeze(0).permute([1, 2, 0]), (0, 1))
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}-{mode}.ratio.png", image=ratio_err)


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

    model, denoiser = initialize_model()

    state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), model, optim.Adam(model.parameters(), lr=1e-5))
    start_epoch = state.epoch + 1
    print(f"epoch: {start_epoch}, {cfg['tag']}")

    # writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['test_loss']}-{time_s}")

    # test_scenes = get_scene_name_list(cfg['test_path'])
    test_scenes = get_scene_name_list(cfg['test_path'], suffix='exr.npy')
    # state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)

    criterion = dict()
    for cri in cfg['test_loss']:
        criterion[cri] = get_loss_function(cri)
        
    model.eval()
    with torch.no_grad():
        for scene in test_scenes:
            test(scene)