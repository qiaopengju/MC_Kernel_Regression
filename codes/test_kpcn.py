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
from dataset import Dataset#, Double_buffer, Load_double_buffer
from utils.buffer import *


def initialize_model():
    model = KPCN(mode)
    model.cuda(cfg['gpu'])
    # model = nn.DataParallel(model).cuda()

    # log info
    print(model)
    (total_num, trainable_num) = get_parameter_number(model)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    return model


def load_checkpoint(cp_file: str, model: nn.Module, optimizer):
    state = State(model, cfg, optimizer)
    state.load(cp_file, cfg['gpu'])
    return state


def test(scene):
    scene_name = file_name(scene)
    data, spp_list = process_scene(scene, device)
    # data, spp_list = process_npy_scene(scene, device)
    # if mode not in data[-1]:
    #     data.pop()
    #     spp_list.pop()
    # ref_img = data[-1][mode]

    # crop
    # _, _, h, w = ref_img.shape
    # if h % 16 != 0:
    #     h = h - h%16
    # if w % 16 != 0:
    #     w = w - w%16
    # ref_img = crop_like(ref_img, torch.ones(1, 1, h, w))

    # save ref image
    # path = '/nas/qpj/results'
    path = '/nas/qpj/Consistency_Denoising/KPCN/'
    # if not path_exits(f"{path}/{scene_name}/ref.{mode}.exr"):
    #     save_image(f"{path}/{scene_name}/ref.{mode}.exr", image=ref_img, hdr=True)

    writer = SummaryWriter(f"/nas/qpj/results/log/test-{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    pt_writer = SummaryWriter(f"/nas/qpj/results/log/test-PT-{mode}")
    # mkdir(f'results/{scene}')
    # mkdir(f"results/{scene}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    # mkdir(f"results/{scene}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/thumbs")
    print(scene_name)
    for i, input_img in enumerate(data[:-1]):
        # crop
        # input_img = crop_like(input_img, torch.ones(1, 1, h, w))
        result, weights = model.forward(input_img, DEBUG=True)
        if mode == 'specular':
            result = postprocess_specular(result)
        # for name, cri in criterion.items():
        #     loss = cri(result, ref_img)
        #     pt_loss = cri(input_img['default'], ref_img)
        #     writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss, spp_list[i])
        #     pt_writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", pt_loss, spp_list[i])

        # save pt
        # if not path_exits(f"{path}/{scene_name}/{spp_list[i]}spp.exr"):
        #     save_image(f"{path}/{scene_name}/{spp_list[i]}-{mode}spp.exr", image=input_img[mode], show_info=False)
        # save results
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{spp_list[i]}.den.png", image=result, hdr=True)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch/{scene_name}_{spp_list[i]}.exr", image=result)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch/thumbs/{cfg['tag']}-{spp_list[i]}-{mode}.den.png", image=result, hdr=True)
        # rela_l2 = (result - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch/fea/{spp_list[i]}-{mode}.relaL2.exr", image=rela_l2)
        ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,model.kernel_size**2//2].unsqueeze(1)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch/fea/{spp_list[i]}-{mode}.ratio.exr", image=ratio.expand(-1, 3, -1, -1))
        ratio_err = falsecolor(ratio.squeeze(0).permute([1, 2, 0]), (0, 1))
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch/fea/{spp_list[i]}-{mode}.ratio.png", image=ratio_err)


if __name__ == '__main__':
    opt = Options()
    cfg = opt.opt
    print(cfg)
    device = torch.device(f"cuda:{cfg['gpu']}")
    time_s = time.strftime('%m-%d-%h-%M', time.localtime())
    mode = 'diffuse' if 'diffuse' in cfg['tag'] else 'specular'
    assert 'diffuse' == mode or 'specular' == mode
    model = initialize_model()

    state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), model, optim.Adam(model.parameters(), lr=1e-5))
    start_epoch = state.epoch + 1
    print(f"epoch: {start_epoch}, {cfg['tag']}")

    # writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['test_loss']}-{time_s}")

    # test_scenes = get_scene_name_list(cfg['test_path'])
    # test_scenes = get_scene_name_list(cfg['test_path'], suffix='exr.npy')
    # test_scenes = get_scene_name_list(cfg['test_path'], suffix='exr')
    # state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)

    criterion = dict()
    for cri in cfg['test_loss']:
        criterion[cri] = get_loss_function(cri)
        
    model.eval()
    with torch.no_grad():
        # for scene in test_scenes:
        #     test(scene)
        input_img = dict_to_tensor(load_image(cfg['input']), True, device=device)
        result, weights = model.forward(input_img, DEBUG=True)
        if mode == 'specular':
            result = postprocess_specular(result)
        save_image('/nas/qpj/KPCN.exr', image=result)