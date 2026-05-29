import torch
import torch.distributed as dist
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from tqdm import tqdm

from utils.options import Options
from utils.utils import *
from utils.loss import *
from model.model import *
from model.kpcn import *
from PD.pd import PDNet, compute_sure, feature


class Dataset(torch.utils.data.Dataset):
    def __init__(self, path='/nas/qpj/dataset/new32/pd_npy') -> None:
        super().__init__()
        self.patches_per_image = 128
        self.patch_size = 128
        self.imgs = list()
        self.path = path
        files = glob(os.path.join(self.path, '*.npy'))
        if len(files) == 0:
            print('generate data...')
            # init denoiser
            diffNet = KPCN('diffuse').to(device)
            specNet = KPCN('specular').to(device)
            load_checkpoint('checkpoints/kpcn_diffuse/last.pth', diffNet, optim.Adam(diffNet.parameters()))
            load_checkpoint('checkpoints/kpcn_specular/last.pth', specNet, optim.Adam(specNet.parameters()))
            denoiser = KPCN_total(diffNet, specNet)

            raw_path = '/nas/qpj/dataset/new32/npy'
            files = glob(os.path.join(raw_path, '*.npy'))
            for fn in tqdm(files):
                img = np.load(fn, allow_pickle=True).item()
                sure = compute_sure(denoiser, img, device)
                image = {fea: img[fea].copy() for fea in feature}
                den = tensor_to_image(denoiser(dict_to_tensor(image, batch=True, device=device)))
                data = {
                    'hdr': img['default'],
                    'den': den,
                    'sure': sure,
                    'var': img['colorVariance'],
                    'gt': img['gt']
                }
                self.imgs.append(data)
                np.save(os.path.join(self.path, file_name(fn)), data, allow_pickle=True)
            denoiser.diffNet.to('cpu')
            denoiser.specNet.to('cpu')
        else:
            print('loading dataset...')
            for fn in tqdm(files):
                img = np.load(fn, allow_pickle=True).item()
                self.imgs.append(img)


    def __len__(self):
        return len(self.imgs) * self.patches_per_image
    
    
    def __getitem__(self, index):
        img_idx = index // self.patches_per_image
        patches_pos = sample_patches_strided(self.imgs[img_idx]['gt'].shape[:-1], self.patch_size, self.patches_per_image)
        in_img = self.imgs[img_idx]
        pat_idx = index % self.patches_per_image
        patches = crop(in_img, patches_pos[pat_idx], self.patch_size)
        return dict_to_tensor(patches), image_to_tensor(patches['gt'])


def initialize_model():
    # consistent
    model = PDNet()
    model = model.to(cfg['gpu'])
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr'])
    criterion = get_loss_function(cfg['train_loss'])

    (total_num, trainable_num) = get_parameter_number(model)
    if cfg['gpu'] == 0:
        print(model)
        print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')

    return model, criterion, optimizer


def initialize_dataloader():
    train_dataset = Dataset()
    if cfg['gpu'] == 0:
        print(f'datasets patches num: {train_dataset.__len__()}')
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        num_workers=1,
        shuffle=True,
        pin_memory=True
    )
    return train_loader

    
def load_checkpoint(cp_file, model, optimizer, DDP=True):
    state = State(model, cfg, optimizer)
    state.load(cp_file, cfg['gpu'])
    return state



if __name__ == '__main__':
    opt = Options()
    cfg = opt.opt
    device = torch.device(f"cuda:{cfg['gpu']}")

    model, criterion, optimizer = initialize_model()
    train_loader = initialize_dataloader()

    state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), model, optimizer)
    start_epoch = state.epoch + 1
    time_s = time.strftime('%m-%d-%H-%M', time.localtime())
    writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['tag']}-{cfg['train_loss']}-{time_s}")
    print(f'start from {start_epoch} epoch')
        
    for epoch in range(start_epoch, cfg['n_epochs']):
        model.train()
        state.epoch = epoch

        epoch_loss = 0.0
        st = time.time()
        for i, (input_images, ref_images) in enumerate(train_loader):
            iter_st = time.time()
            input_images = send_to_device(input_images, device)
            ref_images = send_to_device(ref_images, device)
            optimizer.zero_grad(set_to_none=True)
            ret = model(input_images)
            loss = criterion(ret, ref_images)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            print(f'[epoch{epoch} | {i:04d}/{len(train_loader):04d}]: {time.time()-iter_st:04.3e}s')
        print('loss:', epoch_loss)
        # save cp
        mkdir(join_path(cfg['checkpoints'], cfg['tag']))
        state.save(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"))
        if (epoch + 1) % opt.opt['n_save_checkpoints'] == 0:
            state.save(join_path(cfg['checkpoints'], f"{cfg['tag']}/{epoch+1:04d}.pth"))
        # log
        writer.add_scalar('train_loss', epoch_loss, epoch)