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
from model.kernelNet import Kernel_consistent_regression, T_test, NET_FEATURE


def initialize_model(cfg):
    model = Kernel_consistent_regression(
        cfg['feature_dimension'],
        cfg['kernel_size'],
        shrink_by_spp=True
    )

    model.cuda(cfg['gpu'])
    # model = nn.DataParallel(model).cuda()


    criterion = get_loss_function(cfg['train_loss'])
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr'])
    scheduler = lr_scheduler.StepLR(optimizer, step_size=cfg['lr_step'], gamma=cfg['lr_gamma'])

    # log info
    if not CLEAN: print(model)
    (total_num, trainable_num) = get_parameter_number(model)
    if not CLEAN: print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    return model, criterion, optimizer, scheduler


def load_checkpoint(cp_file: str, device_id, model: nn.Module, optimizer, cfg: dict):
    state = State(model, cfg, optimizer)
    state.load(cp_file, device_id, show_info=False)
    return state


if __name__ == '__main__':
    opt = Options()
    cfg = opt.opt
    # print(cfg)
    CLEAN = True
    device = torch.device(f"cuda:{cfg['gpu']}")
    time_s = time.strftime('%m-%d-%h-%M', time.localtime())
    model, criterion, optimizer, scheduler = initialize_model(cfg)

    if isinstance(model, T_test):
        load_checkpoint(cfg['ckpt_denoiser'], cfg['gpu'], model.denoiser, optim.Adam(model.denoiser.parameters(), lr=cfg['lr']), cfg)
        state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)
    else:
        state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)

    criterion = dict()
    for cri in cfg['test_loss']:
        criterion[cri] = get_loss_function(cri)
        
    path = '/nas/qpj/Consistency_Denoising/t-test-new'
    model.eval()
    with torch.no_grad():
        input_img = dict_to_tensor(load_image(cfg['input']), batch=True, device=device)
        ref_img = image_to_tensor(pyexr.open(cfg['GT']).get(), batch=True, device=device)[:,:3]
        ref_img = torch.nan_to_num(ref_img)
        _, _, h, w = input_img['default'].shape
        scene_name = file_name(cfg['input'])[:file_name(cfg['input']).rfind('-')]
        spp = int(re.search(r'(\d+).exr', file_name(cfg['input'])).group(1))
        if not CLEAN: print(scene_name, spp)
        if isinstance(model, Kernel_consistent_regression) or isinstance(model, T_test):
            result, f, b, var, weights = model.forward(input_img, inferK=cfg['inferK'], DEBUG=True)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch-{spp}.exr", image=result)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.b.exr", image=b.expand(-1, 3, -1, -1))
        embedding = PCA(n_components=3).fit_transform(f.squeeze(0).permute([1, 2, 0]).view(h*w, -1).cpu().numpy()).reshape(h, w, 3)
        embedding /= (embedding.max() - embedding.min())
        embedding -= embedding.min()
        save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.f.exr", image=embedding)
        if var != None:
            save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.var.exr", image=var.expand(-1, 3, -1, -1))
        i_index = weights.shape[1]//2
        ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,i_index].unsqueeze(1)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.ratio.exr", image=ratio.expand(-1, 3, -1, -1))
        ratio_err = falsecolor(ratio.squeeze(0).permute([1, 2, 0]), (0, 1))
        save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.ratio.png", image=ratio_err)

        rmse = get_loss_function('relaL2').forward(result, ref_img)
        psnr = get_loss_function('psnr').forward(result, ref_img)
        print(rmse.item(), psnr.item())