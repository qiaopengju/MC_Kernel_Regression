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

sys.path.append('./codes')

from utils.loss import *
from utils.utils import *
from model.kpcn import *
import torch.utils.data
from tqdm import tqdm
from neuralJS.js import*

def fmaxf(x, y):
    return torch.maximum(x, torch.ones_like(x) * y)


def load_checkpoint(cp_file: str, device_id, model: nn.Module, optimizer, cfg: dict):
    state = State(model, cfg, optimizer)
    state.load(cp_file, device_id)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    opt = vars(parser.parse_args())
    device = torch.device(f"cuda:{opt['gpu']}")

    js_net = JSNet().cuda(device)

    criterion = {
        'rmse': get_loss_function('rmse'),
        'psnr': get_loss_function('psnr')
    }
    (total_num, trainable_num) = get_parameter_number(js_net)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    state = torch.load('checkpoints/NeuralJS/last.pth')['state_dict']
    js_net.load_state_dict(state)

    time_s = time.strftime('%m-%d-%h-%M', time.localtime())
    writer = SummaryWriter(f"/nas/qpj/results/log/test-NeuralJS-{time_s}")
    writer_PT = SummaryWriter(f"/nas/qpj/results/log/test-PT-{time_s}")

    get_spp = lambda p: int(os.path.split(p)[-1].split('.')[0].split('-')[-1])
    # SCENES = ["curly-hair", "36442883", "41764916", "49699600", "dragon", "glass-of-water", "staircase2", "veach-ajar"]
    SCENES = ["curly-hair","dragon", "glass-of-water", "staircase2", "veach-ajar"]
    for scene in SCENES:
        test_files = sorted(glob(f'/nas/qpj/project/NeuralJS_combiner/data/npy/{scene}/{scene}*.npy'), key=get_spp)
        for fn in test_files:
            image = np.load(fn)
            image = np.nan_to_num(image)
            image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
            [inputs, ref] = torch.split(image, [10, 3], dim=1)
            [radiance, _] = torch.split(inputs, [3, 7], dim=1)

            spp = get_spp(fn)
            outImg = js_net(inputs)
            for name, cri in criterion.items():
                loss = cri(outImg, ref)
                print(scene, spp, name, loss.item())
                writer.add_scalar(f"test/{name}-{scene.replace('-', '_')}", loss.item(), spp)
                pt_loss = cri(radiance, ref)
                writer_PT.add_scalar(f"test/{name}-{scene.replace('-', '_')}", pt_loss.item(), spp)
            save_image(f"/nas/qpj/results/{scene.replace('-', '_')}/NeuralJS/{spp}.exr", outImg, show_info=False)