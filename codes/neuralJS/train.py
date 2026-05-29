import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
import argparse
import sys
from neuralJS.js import *

sys.path.append('./codes')

from model.model import *
from utils.loss import *
from utils.utils import *
from model.kpcn import *
import torch.utils.data
from tqdm import tqdm


class Dataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        super().__init__()
        self.patches_per_image = 256
        self.patch_size = 128
        train_files = glob("/nas/qpj/project/NeuralJS_combiner/data/train/input/npy/*.npy")
        self.samples = list()
        
        for fn in tqdm(train_files):
            img = np.load(fn)
            patches = sample_patches_strided(img.shape[:-1], self.patch_size, self.patches_per_image)
            assert(len(patches) == self.patches_per_image)
            for pos in patches:
                self.samples.append(crop(img, pos, self.patch_size))
    

    def __len__(self):
        return len(self.samples)
    
    
    def __getitem__(self, index):
        image = torch.from_numpy(self.samples[index]).permute([2, 0, 1])
        image = torch.nan_to_num(image)
        return image[:10,:,:], image[10:,:,:]


def load_checkpoint(cp_file: str, device_id, model: nn.Module, optimizer, cfg: dict):
    state = State(model, cfg, optimizer)
    state.load(cp_file, device_id)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    opt = vars(parser.parse_args())
    device = torch.device(f"cuda:{opt['gpu']}")

    js_net = JSNet().cuda(device)

    criterion = get_loss_function('relaL2')
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, js_net.parameters()), lr=1e-4)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    print(js_net)
    (total_num, trainable_num) = get_parameter_number(js_net)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    state = load_checkpoint('checkpoints/NeuralJS/last.pth', opt['gpu'], js_net, optimizer, opt)

    time_s = time.strftime('%m-%d-%h-%M', time.localtime())

    dataset = Dataset()
    dataloader = DataLoader(dataset, opt['batch_size'], num_workers=4, shuffle=True)
    start_epoch = state.epoch + 1
    print(f'start from {start_epoch} epoch')

    writer = SummaryWriter(f"/nas/qpj/results/log/NeuralJS-{time_s}")
    for epoch in range(start_epoch, 50):
        state.epoch = epoch

        # train
        epoch_loss = 0
        js_net.train()
        for (input_images, ref_images) in tqdm(dataloader):
            input_images = send_to_device(input_images, device)
            ref_images = send_to_device(ref_images, device)
            optimizer.zero_grad(set_to_none=True)
            result = js_net(input_images)
            loss = criterion(result, ref_images)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        print(epoch_loss)
        writer.add_scalar('loss', epoch_loss, epoch)

        # save cp
        mkdir('checkpoints/NeuralJS')
        state.save('checkpoints/NeuralJS/last.pth')
        if (epoch + 1) % 5 == 0:
            state.save(f'checkpoints/NeuralJS/{epoch+1:04d}.pth')
