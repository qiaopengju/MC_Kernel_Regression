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
from model.ablation import Kernel_feature_ablation
from model.BYOL import BYOL
from model.cnn import KPCN
from dataset import Dataset#, Double_buffer, Load_double_buffer
from utils.buffer import *
from utils.ssim import SSIM

def get_relMSE(input, ref):
    eps = 1e-2
    num = torch.square(torch.subtract(input, ref))
    denom = torch.square(ref) + eps
    relMse = torch.divide(num, denom)
    relMseMean = 0.5 * torch.mean(relMse)
    return relMseMean

def get_PSNR(input, ref):
    # image have range [0, 255]
    mse = torch.mean((input - ref)**2)
    return 20.0 * torch.log10(255.0 / torch.sqrt(mse))


def tone_mapping(matrix: torch.Tensor, gamma=2.2):
    return torch.clamp(matrix.clamp(0.0) ** (1.0 / gamma), 0, 1)


def initialize_model(cfg):
    if 'kernel_cc' in cfg['tag'] and 'kpcn' not in cfg['tag']:
        model = Kernel_regression(cfg['embedding_width'], 
                                cfg['feature_dimension'], cfg['kernel_size'])
    elif 'kpcn' in cfg['tag']:
        model = KPCN(20, cfg['kernel_size'])
    elif cfg['tag'] == 'byol':
        model = BYOL(
            ResNet(
                BasicBlock,
                num_block=[1,2,2,1],
                in_feat=20,
                out_feat=cfg['embedding_width'],
                layer_channels=[32, 32, 32, 64]
            ),
            image_size=(2, 20, 128, 128),
            projection_hidden_size=64,
        )
    elif cfg['tag'] == 'kernel_byol':
        model = Kernel_contrastive_regression(
            ResNet(
                BasicBlock,
                num_block=[1,2,2,1],
                in_feat=20,
                out_feat=cfg['embedding_width'],
                layer_channels=[32, 32, 32, 64]
            ),
            encoder_cc=64,
            fea_dim=cfg['feature_dimension'],
            kernel_size=cfg['kernel_size']
        )
    elif 'consistent' in cfg['tag']:
        shrink_by_spp = False
        is_resnet = False
        if 'shrink' in cfg['tag'] and 'wo_shrink' not in cfg['tag']:
            shrink_by_spp = True
        if 'resnet' in cfg['tag']:
            is_resnet = True
        model = Kernel_consistent_regression(
            cfg['embedding_width'],
            cfg['feature_dimension'],
            cfg['kernel_size'],
            shrink_by_spp=shrink_by_spp,
            is_resnet=is_resnet
        )
        if 'ablation' in cfg['tag']:
            denoiser = model
            model = Kernel_feature_ablation(denoiser, cfg['embedding_width'])
        if 't_test' in cfg['tag']:
            denoiser = model
            model = T_test(denoiser)
    elif 'kr' in cfg['tag']:
        shrink_by_spp = False
        if 'shrink' in cfg['tag'] and 'wo_shrink' not in cfg['tag']:
            shrink_by_spp = True
        model = Kernel_Net(
            cfg['feature_dimension'],
            cfg['kernel_size'],
            shrink=shrink_by_spp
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

    if isinstance(model, BYOL):
        state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model.net, optimizer, cfg)
    elif isinstance(model, T_test):
        load_checkpoint(cfg['ckpt_denoiser'], cfg['gpu'], model.denoiser, optim.Adam(model.denoiser.parameters(), lr=cfg['lr']), cfg)
        state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)
    else:
        state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)

    criterion = dict()
    for cri in cfg['test_loss']:
        criterion[cri] = get_loss_function(cri)
        
    need_ref = True if cfg['GT'] else False
    path = '/nas/qpj/Consistency_Denoising/kernel_vis'
    model.eval()
    with torch.no_grad():
        input_img = load_image(cfg['input'])
        # h, w, _ = input_img['default'].shape
        # zeros = torch.zeros((1, 1, h//128*128, w//128*128))
        input_img = dict_to_tensor(input_img, batch=True, device=device)
        # input_img = crop_like(input_img, zeros)

        # img = pyexr.open(cfg['input']).get_all()
        # img = dict_to_tensor(img, batch=True, device=device)
        # img = crop_like(img, zeros)
        # img = {k: tensor_to_image(img[k]) for k in img.keys()}
        # pyexr.write('/nas/qpj/hair_16.exr', img)

        if need_ref:
            ref_img = image_to_tensor(pyexr.open(cfg['GT']).get(), batch=True, device=device)[:,:3]
            ref_img = torch.nan_to_num(ref_img)
        _, _, h, w = input_img['default'].shape
        scene_name = file_name(cfg['input'])[:file_name(cfg['input']).rfind('-')]
        spp = int(re.search(r'(\d+).exr', file_name(cfg['input'])).group(1))
        if not CLEAN: print(scene_name, spp)
        if isinstance(model, Kernel_consistent_regression) or isinstance(model, T_test) or \
                isinstance(model, Kernel_Net) or isinstance(model, Kernel_feature_ablation):
            # result, b, f, var, shrink, b_before = model.forward(input_img, DEBUG=True, inferK=cfg['inferK'])
            result, b, f, var, weights = model.forward(input_img, DEBUG=True, inferK=cfg['inferK'])
            # result, b, f, var, weights, b_D, b_var, bR = model.forward(input_img, DEBUG=True, inferK=cfg['inferK'])
        else:
            result, weights = model.forward(input_img, DEBUG=True)
        save_image(f"{path}/{scene_name}/K{cfg['inferK']}/{scene_name}_{spp}.exr", image=result, show_info=False)
        # kernel = weights[0, :, 721, 619].view(cfg['inferK'], cfg['inferK'], 1).cpu().numpy()
        # kernel -= kernel.min()
        # kernel /= kernel.max()
        # pyexr.write(os.path.join(path, f'{scene_name}-{spp}.exr'), kernel)

        save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.b.exr", image=b.expand(-1, 3, -1, -1), show_info=False)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.b_before.exr", image=b_before.expand(-1, 3, -1, -1), show_info=False)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.bGbuffer.exr", image=b_D.expand(-1, 3, -1, -1))
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.bVar.exr", image=b_var.expand(-1, 3, -1, -1))
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.bRad.exr", image=bR.expand(-1, 3, -1, -1))
        # embedding = PCA(n_components=3).fit_transform(f.squeeze(0).permute([1, 2, 0]).view(h*w, -1).cpu().numpy()).reshape(h, w, 3)
        # embedding /= (embedding.max() - embedding.min())
        # embedding -= embedding.min()
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.f.exr", image=embedding)
        # if var != None:
        #     save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.t_or_var.exr", image=var.expand(-1, 3, -1, -1), show_info=False)
            # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.shrink.exr", image=shrink.expand(-1, 3, -1, -1), show_info=False)
        # i_index = weights.shape[1]//2
        # ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,i_index].unsqueeze(1)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.ratio.exr", image=ratio.expand(-1, 3, -1, -1))
        # ratio_err = falsecolor(ratio.squeeze(0).permute([1, 2, 0]), (0, 1))
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-K{cfg['inferK']}-{state.epoch+1:04d}epoch/fea/{spp}.ratio.png", image=ratio_err)

        if need_ref:
            tone_ret = torch.clamp(tone_mapping(result) * 255.0, 0.0, 255.0)
            tone_gt = torch.clamp(tone_mapping(ref_img) * 255.0, 0.0, 255.0)

            rmse = get_relMSE(result, ref_img)
            psnr = get_PSNR(tone_ret, tone_gt)
            ssim = 1.0 - SSIM(data_range=255.0).forward(tone_gt.cpu(), tone_ret.cpu())
            print(f'{rmse.item():.5f}\t{psnr.item():.4f}\t{ssim.item():.4f}')