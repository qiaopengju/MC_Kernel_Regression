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
from utils.buffer import *

import random


class Dataset(torch.utils.data.Dataset):
    def __init__(self, path='/nas/qpj/dataset/new32/npy') -> None:
        super().__init__()
        self.patches_per_image = 128
        self.patch_size = 128
        self.imgs = list()
        self.path = path
        files = glob(os.path.join(self.path, '*.npy'))
        print('loading dataset...')
        for fn in tqdm(files[:500]):
            img = np.load(fn, allow_pickle=True).item()
            self.imgs.append(img)
    

    def shuffle(self):
        random.shuffle(self.imgs)


    def __len__(self):
        return len(self.imgs) * self.patches_per_image
    
    
    def __getitem__(self, index):
        img_idx = index // self.patches_per_image
        patches_pos = sample_patches_strided(self.imgs[img_idx]['gt'].shape[:-1], self.patch_size, self.patches_per_image)
        in_img = self.imgs[img_idx]
        pat_idx = index % self.patches_per_image
        patches = crop(in_img, patches_pos[pat_idx], self.patch_size)
        return dict_to_tensor(patches), image_to_tensor(patches['gt'])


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
        result, aff_f = model(input_images)
        loss = criterion(result, ref_images)# + 1e-4 * regular
        loss.backward()
        optimizer.step()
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
    train_dataset = Dataset()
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