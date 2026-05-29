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
from model.cnn import KPCN
from dataset import Dataset#, Double_buffer, Load_double_buffer
from utils.buffer import *


def train_epoch(
    cfg: dict,
    data_loader: DataLoader,
    model: nn.Module,
    criterion,
    optimizer: optim.Optimizer,
    device: torch.device
):
    epoch_loss = 0
    model.train()
    for (input_images, ref_images) in tqdm(data_loader):
        # set input
        input_images = send_to_device(input_images, device)
        ref_images = send_to_device(ref_images, device)
        optimizer.zero_grad(set_to_none=True)
        # if isinstance(model, BYOL):
        #     image_one = torch.cat(tuple([forward_trans(input_images[c], type=c) for c in model.feature]), dim=1)
        #     image_two = torch.cat(tuple([forward_trans(ref_images[c], type=c) for c in model.feature]), dim=1)
        #     loss = model(image_one, image_two)
        #     loss.backward()
        #     optimizer.step()
        #     model.update_moving_average()
        # elif isinstance(model, Kernel_consistent_regression):
        result, aff_f = model(input_images)
        loss = criterion(result, ref_images)# + 1e-4 * regular
        if 'wcmc' in cfg['tag']:
            fea_mse = FeatureMSE()
            loss = loss + cfg['lambda_wcmc'] * fea_mse(aff_f, ref_images)
        loss.backward()
        optimizer.step()
        # tqdm.write(f'{loss.item()}')
        # else:
        #     result = model.forward(input_images)
        #     loss = criterion(result, ref_images)
        #     loss.backward()
        #     optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss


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
        if 't_test' in cfg['tag']:
            denoiser = model
            model = T_test(denoiser)

    model.cuda(cfg['gpu'])
    # model = nn.DataParallel(model).cuda()


    criterion = get_loss_function(cfg['train_loss'])
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr'])
    scheduler = lr_scheduler.StepLR(optimizer, step_size=cfg['lr_step'], gamma=cfg['lr_gamma'])

    # log info
    print(model)
    (total_num, trainable_num) = get_parameter_number(model)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    return model, criterion, optimizer, scheduler


def initialize_dataloader(cfg):
    train_dataset = Dataset(cfg['train_path'], cfg['batch_size'])
    print(f'datasets patches num: {train_dataset.__len__()}')
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        num_workers=1,
        shuffle=False,
        pin_memory=True,
    )
    return train_loader


def load_checkpoint(cp_file: str, device_id, model: nn.Module, optimizer, cfg: dict):
    state = State(model, cfg, optimizer)
    state.load(cp_file, device_id)
    return state

def eval(scene, cri):
    scene_name = file_name(scene)
    # data, spp_list = process_npy_scene(scene, device)
    data, spp_list = process_scene(scene, device)
    ref_img = data[-1]['default']

    # crop
    _, _, h, w = ref_img.shape
    if h % 16 != 0:
        h = h - h%16
    if w % 16 != 0:
        w = w - w%16
    ref_img = crop_like(ref_img, torch.ones(1, 1, h, w))

    total_loss = 0.0
    for i, input_img in enumerate(data[:-1]):
        # crop
        input_img = crop_like(input_img, torch.ones(1, 1, h, w))

        spp = spp_list[i]
        input_img['spp'] = torch.ones_like(input_img['colorVariance'], device=device) * spp

        if isinstance(model, Kernel_consistent_regression):
            result, b, f, var, weights = model.forward(input_img, DEBUG=True)
        else:
            result = model.forward(input_img)
        loss = cri(result, ref_img)
        total_loss += loss.item()
        
        # save results
        save_image(f"results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.den.png", image=result, hdr=True)
        rela_l2 = (result - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
        save_image(f"results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.relaL2.exr", image=rela_l2.to(torch.float16))
        save_image(f"results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.b.exr", image=b.expand(-1, 3, -1, -1).to(torch.float16))
        # save_image(f"results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.f.exr", image=(f - torch.min(f, dim=1, keepdim=True).values).mean(1).unsqueeze(1).expand(-1, 3, -1, -1), hdr=True)
        # if var != None:
        #     save_image(f"results/data/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.var.exr", image=var.expand(-1, 3, -1, -1), hdr=True)
        ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,model.kernel_size**2//2].unsqueeze(1)
        save_image(f"results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.ratio.exr", image=ratio.expand(-1, 3, -1, -1).to(torch.float16))
    return total_loss


def test(scene):
    scene_name = file_name(scene)
    data, spp_list = process_scene(scene, device)
    # data, spp_list = process_npy_scene(scene, device)
    ref_img = data[-1]['default']

    # crop
    _, _, h, w = ref_img.shape
    if h % 16 != 0:
        h = h - h%16
    if w % 16 != 0:
        w = w - w%16
    ref_img = crop_like(ref_img, torch.ones(1, 1, h, w))

    # save ref image
    # path = '/nas/qpj/results'
    path = '/nas/qpj/Consistency_Denoising/t-test-old'
    if not path_exits(f"{path}/{scene_name}/ref.exr"):
        save_image(f"{path}/{scene_name}/ref.exr", image=ref_img, hdr=True)

    writer = SummaryWriter(f"/nas/qpj/results/log/test-{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    pt_writer = SummaryWriter(f"/nas/qpj/results/log/test-PT")
    # mkdir(f'results/{scene}')
    # mkdir(f"results/{scene}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}")
    # mkdir(f"results/{scene}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/thumbs")
    print(scene_name)
    for i, input_img in enumerate(data[:-1]):
        # crop
        # input_img = crop_like(input_img, h, w)

        spp = spp_list[i]
        input_img['spp'] = torch.ones_like(input_img['colorVariance'], device=device) * spp

        if isinstance(model, Kernel_consistent_regression) or isinstance(model, T_test):
            result, b, f, var, weights = model.forward(input_img, DEBUG=True, inferK=cfg['inferK'])
            # t_test
            # result, b, f, var, weights, w_blur = model.forward(input_img, DEBUG=True)
        else:
            result, weights = model.forward(input_img, DEBUG=True)
        # for name, cri in criterion.items():
        #     loss = cri(result, ref_img)
        #     pt_loss = cri(input_img['default'], ref_img)
        #     writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss, spp_list[i])
        #     pt_writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", pt_loss, spp_list[i])

        # # t_test
        # # t = model.t_test(input_img['default'], result, input_img['colorVariance'], w_blur)
        # t = var
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.t.exr", image=t)

        # save pt
        # if not path_exits(f"{path}/{scene_name}/{spp_list[i]}spp.exr"):
        #     save_image(f"{path}/{scene_name}/{spp_list[i]}spp.exr", image=input_img['default'], show_info=False)
        # save results
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{spp_list[i]}.den.png", image=result, hdr=True)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/{spp_list[i]}.den.exr", image=result)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/thumbs/{cfg['tag']}-{spp_list[i]}.den.png", image=result, hdr=True)
        # rela_l2 = (result - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.relaL2.exr", image=rela_l2)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.b.exr", image=b.expand(-1, 3, -1, -1))
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.f.exr", image=(f - torch.min(f, dim=1, keepdim=True).values).mean(1).unsqueeze(1).expand(-1, 3, -1, -1), hdr=True)
        embedding = PCA(n_components=3).fit_transform(f.squeeze(0).permute([1, 2, 0]).view(h*w, -1).cpu().numpy()).reshape(h, w, 3)
        embedding /= (embedding.max() - embedding.min())
        embedding -= embedding.min()
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.f.exr", image=embedding)
        if var != None:
            save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.var.exr", image=var.expand(-1, 3, -1, -1))
        ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,model.kernel_size**2//2].unsqueeze(1)
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.ratio.exr", image=ratio.expand(-1, 3, -1, -1))
        ratio_err = falsecolor(ratio.squeeze(0).permute([1, 2, 0]), (0, 1))
        save_image(f"{path}/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.ratio.png", image=ratio_err)

        # pyexr.write(f"{path}/{scene_name}/{cfg['tag']}-{spp_list[i]}.fea.exr", fea)
        # save_image(f"{path}/{scene_name}/{cfg['tag']}-{spp_list[i]}.fea.exr", image=rela_l2, hdr=True)


if __name__ == '__main__':
    opt = Options()
    cfg = opt.opt
    print(cfg)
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
    if cfg['mode'] == 'train':
        train_loader = initialize_dataloader(cfg)
        start_epoch = state.epoch + 1
        print(f'start from {start_epoch} epoch')

        # load byol encoder
        if (isinstance(model, Kernel_contrastive_regression) and start_epoch == 0):
            encoder_state = torch.load('checkpoints/byol/0040.pth', map_location=device)['state_dict']
            model.encoder.load_state_dict(encoder_state)
            print('model.encoder load state dict from checkpoints/byol/last.pth.')

        train_clock = Clock()
        if not cfg['debug']:
            writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['tag']}-{cfg['train_loss']}-{time_s}")

        for epoch in range(start_epoch, cfg['n_epochs']):
            model.train()
            state.epoch = epoch
            train_loader.dataset.shuffle()

            # train
            train_loss = train_epoch(cfg, train_loader, model, criterion, optimizer, device)
            if not cfg['debug']:
                writer.add_scalar('train_loss', train_loss, epoch)
            # update lr
            scheduler.step()
            if not cfg['debug']:
                writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch)
            print(f"[{epoch}/{cfg['n_epochs']}] {cfg['train_loss']} loss: {train_loss}")

            # save cp
            mkdir(join_path(cfg['checkpoints'], cfg['tag']))
            state.save(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"))
            if (epoch + 1) % opt.opt['n_save_checkpoints'] == 0:
                state.save(join_path(cfg['checkpoints'], f"{cfg['tag']}/{epoch+1:04d}.pth"))
            
            # eval
            if cfg['n_eval'] > 0 and (epoch + 1) % cfg['n_eval'] == 0:
                print('eval')
                eval_scenes = get_scene_name_list(cfg['eval_path'], suffix='exr.npy')
                eval_cri = get_loss_function(cfg['eval_loss'])
                model.eval()
                with torch.no_grad():
                    eval_loss = 0.0
                    for scene in eval_scenes:
                        eval_loss += eval(scene, eval_cri)
                writer.add_scalar('eval_loss', eval_loss, epoch)

    elif cfg['mode'] == 'test':
        # writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['test_loss']}-{time_s}")

        # test_scenes = get_scene_name_list(cfg['test_path'])
        # test_scenes = get_scene_name_list(cfg['test_path'], suffix='exr.npy')
        test_scenes = get_scene_name_list(cfg['test_path'], suffix='exr')
        # state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), cfg['gpu'], model, optimizer, cfg)

        criterion = dict()
        for cri in cfg['test_loss']:
            criterion[cri] = get_loss_function(cri)
            
        model.eval()
        with torch.no_grad():
            for scene in test_scenes:
                test(scene)