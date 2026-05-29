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
from dataset import Dataset
from model.kpcn import *

class Dataset(torch.utils.data.Dataset):
    def __init__(self, mode='default', path='/nas/qpj/dataset/new32/kpcn_npy') -> None:
        super().__init__()
        self.patches_per_image = 256
        self.patch_size = 128
        self.samples = list()
        self.path = path
        self.mode = mode
        files = glob(os.path.join(self.path, '*.npy'))
        if len(files) == 0:
            self.create_dataset()
        files = glob(os.path.join(self.path, '*.npy'))
        print('loading dataset...')
        for fn in tqdm(files):
            img = np.load(fn, allow_pickle=True).item()
            patches = sample_patches_strided(img['ref_diffuse'].shape[:-1], self.patch_size, self.patches_per_image)
            for pos in patches:
                self.samples.append(crop(img, pos, self.patch_size))


    def create_dataset(self):
        SCENES = ['bathroom', 'bedroom', 'car2', 'classroom', 'dining-room', 'spaceship']
        FEATURE = ['albedo', 'depth', 'normal', 'diffuse', 'specular']
        gt_path = '/nas/qpj/dataset/tianshu/dataset/'
        in_path = '/nas/qpj/dataset/new32/'
        for scene in SCENES:
            VIEWS = set(file_name(p).split('-')[0] for p in glob(os.path.join(gt_path, f'{scene}/*.exr')))
            print(f'loading {scene} ({len(VIEWS)})...')
            samples = list()
            for view in tqdm(VIEWS):
                # tqdm.write(view)
                in_fn = os.path.join(in_path, f'{scene}/{view}_32.exr')
                gt_fn = os.path.join(gt_path, f'{scene}/{view}-04096.exr')
                if not os.path.exists(in_fn):
                    tqdm.write(f'image {in_fn} not find, skip.')
                    continue
                if not os.path.exists(gt_fn):
                    tqdm.write(f'image {gt_fn} not find, skip.')
                    continue
                in_img = pyexr.open(in_fn).get_all()
                gt_data = np.nan_to_num(pyexr.open(gt_fn).get_dict(['default', 'diffuse', 'specular']))
                patches = sample_patches_strided(gt_data['diffuse'].shape[:-1], self.patch_size, self.patches_per_image)
                in_img['default'] = np.nan_to_num(in_img['default'])
                in_img['colorVariance'] = np.nan_to_num(in_img['colorVariance'])
                in_data = {
                    'ref_diffuse': np.clip(gt_data['diffuse'], 0.0, np.max(gt_data['diffuse'])),
                    'ref_specular': np.clip(gt_data['specular'], 0.0, np.max(gt_data['specular']))
                }
                for fea in FEATURE:
                    in_data[fea] = np.nan_to_num(in_img[fea])
                    if fea in ['albedo', 'diffuse', 'specular']:
                        in_data[fea] = np.clip(in_data[fea], 0.0, np.max(in_data[fea]))
                    in_data[fea+'Variance'] = np.nan_to_num(in_img[fea+'Variance'])
                    in_data[fea+'Variance'] = np.expand_dims(in_data[fea+'Variance'].mean(2), 2) / 9.0
                np.save(os.path.join(self.path, f'{scene}-{view}-32.npy'), in_data, allow_pickle=True)
            #     for pos in patches:
            #         samples.append((crop(in_data, pos, self.patch_size), crop(gt_data, pos, self.patch_size)))
            # self.samples += samples
            # save_path = os.path.join(self.pt_path, f'{scene}.pth')
            # torch.save(samples, save_path)
            # print(f'save at {save_path}, done.')
                
                
    def __len__(self):
        return len(self.samples)
    
    
    def __getitem__(self, index):
        in_img = self.samples[index]
        return dict_to_tensor(in_img), image_to_tensor(in_img['ref_'+self.mode])




def initialize_model():
    # consistent
    model = KPCN(mode)
    model = model.to(cfg['gpu'])
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr'])
    criterion = get_loss_function(cfg['train_loss'])

    (total_num, trainable_num) = get_parameter_number(model)
    if cfg['gpu'] == 0:
        print(model)
        print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')

    return model, criterion, optimizer


def initialize_dataloader():
    train_dataset = Dataset(mode=mode)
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

    mode = 'diffuse' if 'diffuse' in cfg['tag'] else 'specular'
    assert 'diffuse' == mode or 'specular' == mode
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
            if mode == 'specular':
                ref_images = preprocess_specular(ref_images)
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