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
from model.cnn import KPCN
from dataset import Dataset
import math
import random

# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
# os.environ['CUDA_VISIBLE_DEVICES'] = '3,4,5,6'
# os.environ['CUDA_VISIBLE_DEVICES'] = '4,5,6,7'
# os.environ['CUDA_VISIBLE_DEVICES'] = '6,7'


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
    # scheduler = lr_scheduler.StepLR(optimizer, step_size=int(np.ceil(cfg['lr_step']/word_size)), gamma=cfg['lr_gamma'])
    scheduler = lr_scheduler.StepLR(optimizer, step_size=int(np.ceil(cfg['lr_step'])), gamma=cfg['lr_gamma'])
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
    total_files = len(train_dataset.image_files_pair)
    train_dataset.image_files_pair = train_dataset.image_files_pair[:total_files//8*8]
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


def evaluation(scene, cri, save_ret=False):
    scene_name = file_name(scene)
    data, spp_list = process_npy_scene(scene, device)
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

        result, b, f, var, weights = model.forward(input_img, DEBUG=True)
        loss = cri(result, ref_img)
        total_loss += loss.item()
        
        # save results
        if save_ret:
            save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.den.png", image=result, hdr=True)
            rela_l2 = (result - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
            save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.relaL2.exr", image=rela_l2.to(torch.float16))
            if shrink:
                save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.b.exr", image=b.expand(-1, 3, -1, -1).to(torch.float16))
                # save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.f.exr", image=(f - torch.min(f, dim=1, keepdim=True).values).mean(1).unsqueeze(1).expand(-1, 3, -1, -1), hdr=True)
                embedding = PCA(n_components=3).fit_transform(f.squeeze(0).permute([1, 2, 0]).view(h*w, -1).cpu().numpy()).reshape(h, w, 3)
                embedding /= (embedding.max() - embedding.min())
                embedding -= embedding.min()
                save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.f.exr", embedding)
                # save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.var.exr", image=var.expand(-1, 3, -1, -1))
                ratio = (weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8))[:,model.module.kernel_size**2//2].unsqueeze(1)
                save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{time_s}/{state.epoch+1:04d}/{spp_list[i]}.ratio.exr", image=ratio.expand(-1, 3, -1, -1).to(torch.float16))
                ratio_err = falsecolor(ratio.squeeze(0).permute([1, 2, 0]), (0, 1))
                save_image(f"/nas/qpj/results/data/eval/{scene_name}/{cfg['tag']}-{state.epoch+1:04d}epoch-{time_s}/fea/{spp_list[i]}.ratio.png", image=ratio_err)
    return total_loss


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
    start_epoch = state.epoch + 1
    # start_epoch = 0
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
                print(f'[epoch{epoch} | {i:04d}/{len(train_loader):04d}]:\t {loss.item()} \t {time.time()-iter_st:04.3e}s')
        # update lr        
        # if scheduler.get_last_lr()[0] >= 5e-5:
        #     scheduler.step()
        scheduler.step()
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
            # # eval
            # # if cfg['n_eval'] > 0 and (epoch + 1) % cfg['n_eval'] == 0:
            # print('eval')
            # eval_scenes = get_scene_name_list(cfg['eval_path'], suffix='exr.npy')
            # eval_cri = get_loss_function(cfg['eval_loss'])
            # model.eval()
            # eval_loss = 0.0
            # with torch.no_grad():
            #     for scene in tqdm(eval_scenes):
            #         eval_loss += evaluation(scene, eval_cri, save_ret=(cfg['n_eval'] > 0 and (epoch + 1) % cfg['n_eval'] == 0))
            # writer.add_scalar('eval_loss', eval_loss, epoch)

    dist.destroy_process_group()