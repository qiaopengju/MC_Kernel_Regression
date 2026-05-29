from typing import Iterator, Optional
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.distributed import DistributedSampler

from torch.utils.data import DataLoader, Dataset
from torch.optim import lr_scheduler
from tqdm import tqdm
from sklearn.decomposition import PCA

from utils.options import Options
from utils.utils import *
from utils.loss import *
from model.model import *
import math
import random

# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
os.environ['CUDA_VISIBLE_DEVICES'] = '4,5,6,7'

class Dataset(torch.utils.data.Dataset):
    def __init__(
        self, path,
        batch_size,
        ) -> None:
        super().__init__()

        self.path = path
        self.batch_size = batch_size
        self.patches_per_image = 256
        self.patch_size = 128
        self.imgs = glob(os.path.join('/nas/qpj/dataset/new32/npy/*.npy'))
    

    def shuffle(self):
        random.shuffle(self.imgs)


    def __len__(self):
        return len(self.imgs) * self.patches_per_image
    
    
    def __getitem__(self, index):
        img_idx = index // self.patches_per_image
        pat_idx = index % self.patches_per_image
        if (pat_idx == 0):
            self.samples = []
            fn = self.imgs[img_idx]
            img = np.load(fn, allow_pickle=True).item()
            gt_data = img['gt']
            patches = sample_patches_strided(gt_data.shape[:-1], self.patch_size, self.patches_per_image)
            assert len(patches) == self.patches_per_image
            for pos in patches:
                self.samples.append((crop(img, pos, self.patch_size), crop(gt_data, pos, self.patch_size)))
        
        in_image, gt_image = self.samples[pat_idx]
        return dict_to_tensor(in_image), image_to_tensor(gt_image)


class MyDDPSampler(DistributedSampler):
    def __init__(self, dataset: Dataset, num_replicas: Optional[int] = None,
                 rank: Optional[int] = None, shuffle: bool = False,
                 seed: int = 0, drop_last: bool = False) -> None:
        super().__init__(dataset, num_replicas, rank, shuffle, seed, drop_last)

    def __iter__(self) -> Iterator:
        indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        # add extra samples to make it evenly divisible
        padding_size = self.total_size - len(indices)
        if padding_size <= len(indices):
            indices += indices[:padding_size]
        else:
            indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]
        assert len(indices) == self.total_size

        # subsample
        # indices = indices[self.rank:self.total_size:self.num_replicas]
        sampler_per_dev = self.total_size // self.num_replicas
        st = self.rank*sampler_per_dev
        indices = indices[st:st+sampler_per_dev]
        assert len(indices) == self.num_samples
        return iter(indices)


def initialize_model():
    # consistent
    shrink_by_spp = False
    is_resnet = False
    if 'shrink' in cfg['tag'] and 'wo_shrink' not in cfg['tag']:
        shrink_by_spp = True
    if 'resnet' in cfg['tag']:
        is_resnet = True
    if 'kr' in cfg['tag']:
        model = Kernel_Net(
            cfg['feature_dimension'],
            cfg['kernel_size'],
            shrink=shrink_by_spp
        )
    else:
        model = Kernel_consistent_regression(
            cfg['embedding_width'],
            cfg['feature_dimension'],
            cfg['kernel_size'],
            shrink_by_spp=shrink_by_spp,
            is_resnet=is_resnet
        )
    if is_ttest:
        denoiser = model
        load_checkpoint(cfg['ckpt_denoiser'], denoiser, optim.Adam(denoiser.parameters()), DDP=False)
        model = T_test(denoiser)
    model = model.to(local_rank)
    # optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr']*word_size)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr'])
    scheduler = lr_scheduler.StepLR(optimizer, step_size=int(np.ceil(cfg['lr_step']/word_size)), gamma=cfg['lr_gamma'])
    # scheduler = lr_scheduler.StepLR(optimizer, step_size=int(np.ceil(cfg['lr_step'])), gamma=cfg['lr_gamma'])
    criterion = get_loss_function(cfg['train_loss'])

    (total_num, trainable_num) = get_parameter_number(model)
    if local_rank == 0:
        print(model)
        print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')

    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=total_num != trainable_num)
    return model, criterion, optimizer, scheduler


def initialize_dataloader():
    train_dataset = Dataset(cfg['train_path'], cfg['batch_size'])
    total_files = len(train_dataset.imgs)
    train_dataset.imgs = train_dataset.imgs[:total_files//8*8]
    if local_rank == 0:
        print(f'datasets patches num: {train_dataset.__len__()}')
    # sampler = DistributedSampler(train_dataset, shuffle=False)
    sampler = MyDDPSampler(train_dataset, shuffle=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        num_workers=1,
        shuffle=False,
        pin_memory=True,
        sampler=sampler,
    )
    return train_loader, sampler

    
def load_checkpoint(cp_file, model, optimizer, DDP=True):
    state = State(model, cfg, optimizer)
    state.load(cp_file, local_rank, distributed=DDP and word_size>1, show_info=local_rank==0)
    return state


if __name__ == '__main__':
    dist.init_process_group('nccl')

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    local_rank = dist.get_rank()
    word_size = dist.get_world_size()
    print(f'Starting DDP on rank {local_rank}.')
    device = torch.device(f'cuda:{local_rank}')

    opt = Options()
    cfg = opt.opt

    is_ttest = 't_test' in cfg['tag']
    model, criterion, optimizer, scheduler = initialize_model()
    shrink = isinstance(model.module, Kernel_consistent_regression) and 'wo_shrink' not in cfg['tag']
    train_loader, sampler = initialize_dataloader()

    state = load_checkpoint(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"), model, optimizer)
    # start_epoch = state.epoch + 1
    start_epoch = 0
    if local_rank == 0:
        print(cfg)
        time_s = time.strftime('%m-%d-%H-%M', time.localtime())
        writer = SummaryWriter(f"/nas/qpj/results/log/{cfg['tag']}-{cfg['train_loss']}-{time_s}")
        print(f'start from {start_epoch} epoch')
        
    for epoch in range(start_epoch, cfg['n_epochs']):
        model.train()
        state.epoch = epoch
        sampler.set_epoch(epoch)
        train_loader.dataset.shuffle()

        epoch_loss = torch.tensor([0.0], dtype=torch.float32, device=device)
        st = time.time()
        for i, (input_images, ref_images) in enumerate(train_loader):
            iter_st = time.time()
            input_images = send_to_device(input_images, device)
            ref_images = send_to_device(ref_images, device)
            optimizer.zero_grad(set_to_none=True)
            ret, f = model(input_images)
            loss = criterion(ret, ref_images)
            loss.backward()
            optimizer.step()
            epoch_loss += torch.tensor([loss.item()], dtype=torch.float32, device=device)
            if local_rank == 0:
                print(f'[epoch{epoch} | {i:04d}/{len(train_loader):04d}]: {time.time()-iter_st:04.3e}s')
        # update lr        
        # if scheduler.get_last_lr()[0] >= 5e-5:
        #     scheduler.step()
        # synchronize loss
        dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
        if local_rank == 0:
            print(f'TIME: {time.time()-st}s, total loss: {epoch_loss.item()}')
            st = time.time()
            # save cp
            mkdir(join_path(cfg['checkpoints'], cfg['tag']))
            state.save(join_path(cfg['checkpoints'], f"{cfg['tag']}/last.pth"))
            if (epoch + 1) % opt.opt['n_save_checkpoints'] == 0:
                state.save(join_path(cfg['checkpoints'], f"{cfg['tag']}/{epoch+1:04d}.pth"))
            # log
            writer.add_scalar('train_loss', epoch_loss, epoch)
            writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch)

    dist.destroy_process_group()