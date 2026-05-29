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

from model.model import *
from utils.loss import *
from utils.utils import *
from dataset import *
from model.kpcn import *

def fmaxf(x, y):
    return torch.maximum(x, torch.ones_like(x) * y)

class JSNet(nn.Module):
    def __init__(self, denoiser) -> None:
        super().__init__()
        self.p = 15
        self.denoiser = denoiser
        self.model = nn.Sequential(
            # encoder
            nn.Conv2d(7, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # UNet
            UNet(32, [32, 64, 128]),
            # decoder
            nn.ConvTranspose2d(32, 32, 2, 2),
            nn.Conv2d(32, self.p**2, 3, 1, 1),
        )


    def JSCombiner(self, X, Y, sigma2):
        return Y + fmaxf(1 - (self.p - 2)*sigma2/fmaxf((X - Y)**2, 1e-5), 0.0) * (X - Y)


    def forward(self, img):
        X = img['default']
        variance = img['colorVariance']
        _, _, h, w = variance.shape
        with torch.no_grad():
            Y, _ = self.denoiser(img)
        T = LogTransferFunction()
        X_input = torch.cat((T.forward(X), T.forward(Y), T.forward(variance)), dim=1)
        # X_input = torch.cat((X, Y, variance), dim=1)
        weights = self.model(X_input)
        weights = F.softmax(weights, dim=1).view(-1, self.p**2, h, w)
        # weights = weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-4)
        variance = F.unfold(variance, kernel_size=self.p, padding=self.p//2).view(-1, self.p**2, h, w)
        variance = (weights * variance).sum(1).view(-1, 1, h, w)
        ret = self.JSCombiner(X, Y, variance)
        return ret


def load_checkpoint(cp_file: str, device_id, model: nn.Module, optimizer, cfg: dict):
    state = State(model, cfg, optimizer)
    state.load(cp_file, device_id)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--test', action='store_true')
    opt = vars(parser.parse_args())
    device = torch.device(f"cuda:{opt['gpu']}")

    # model
    # denoiser = Kernel_consistent_regression(
    #     embedding_width=64,
    #     fea_dim=12,
    #     kernel_size=11,
    #     shrink_by_spp=False
    # ).cuda(device)
    # denoiser_cp = '/home/qpj/project/MC_kernel_regression/checkpoints/kernel_consistent_wo_shrink_l1/0150.pth'
    # denoiser.load_state_dict(denoiser_state)
    diffNet = KPCN('diffuse')
    specNet = KPCN('specular')
    diff_cp = torch.load('checkpoints/kpcn_diffuse/last.pth', map_location=device)['state_dict']
    spec_cp = torch.load('checkpoints/kpcn_specular/last.pth', map_location=device)['state_dict']
    diffNet.load_state_dict(diff_cp)
    specNet.load_state_dict(spec_cp)
    denoiser = KPCN_total(diffNet, specNet)
    freeze_model(denoiser)

    js_net = JSNet(denoiser).cuda(device)

    criterion = get_loss_function('relaL2')
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, js_net.parameters()), lr=1e-4)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    print(js_net)
    (total_num, trainable_num) = get_parameter_number(js_net)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    state = load_checkpoint('checkpoints/NeuralJS/last.pth', opt['gpu'], js_net, optimizer, opt)

    time_s = time.strftime('%m-%d-%h-%M', time.localtime())

    if not opt['test']: # train
        # dataset = Dataset('/ssd1/qpj/dataset', opt['batch_size'])
        # dataset = Dataset('/ssd1/qpj/dataset/curly_hair', opt['batch_size'])
        dataset = Dataset
        dataloader = DataLoader(dataset, opt['batch_size'], num_workers=1, shuffle=False, pin_memory=False)
        start_epoch = state.epoch + 1
        print(f'start from {start_epoch} epoch')

        writer = SummaryWriter(f"/nas/qpj/results/log/NeuralJS-{time_s}")
        for epoch in range(start_epoch, 200):
            state.epoch = epoch
            dataloader.dataset.shuffle()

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
            if (epoch + 1) % 10 == 0:
                state.save(f'checkpoints/NeuralJS/{epoch+1:04d}.pth')

    else: # test
        # test_scenes = get_scene_name_list('data/test')
        test_scenes = get_scene_name_list('data/curly_hair')
        js_net.eval()
        with torch.no_grad():
            for scene in test_scenes:
                scene_name = file_name(scene)
                data, spp_list = process_scene(scene, device)
                ref_img = data[-1]['default']

                # crop
                _, _, h, w = ref_img.shape
                if h % 16 != 0:
                    h = h - h%16
                if w % 16 != 0:
                    w = w - w%16
                ref_img = crop_like(ref_img, torch.ones(1, 1, h, w))

                # save ref image
                if not path_exits(f"/nas/qpj/results/{scene_name}/ref.exr"):
                    # save_image(f"/nas/qpj/results/{scene_name}/ref.png", image=ref_img, hdr=True)
                    save_image(f"/nas/qpj/results/{scene_name}/ref.exr", image=ref_img, hdr=True)

                writer = SummaryWriter(f"/nas/qpj/results/log/test-NeuralJS-{state.epoch+1:04d}epoch-{time_s}")
                pt_writer = SummaryWriter(f"/nas/qpj/results/log/test-PT")
                mkdir(f'results/{scene}')
                print(scene_name)
                criterion = {'rmse': get_loss_function('rmse'), 'psnr': get_loss_function('psnr')}
                for i, input_img in enumerate(data[:-1]):
                    # crop
                    input_img = crop_like(input_img, torch.ones(1, 1, h, w))

                    spp = spp_list[i]
                    input_img['spp'] = torch.ones_like(input_img['colorVariance'], device=device) * spp

                    result = js_net.forward(input_img)
                    for name, cri in criterion.items():
                        loss = cri(result, ref_img)
                        pt_loss = cri(input_img['default'], ref_img)
                        writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss, spp_list[i])
                        pt_writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", pt_loss, spp_list[i])
                    # save pt
                    if not path_exits(f"/nas/qpj/results/{scene_name}/{spp_list[i]}spp.exr"):
                        save_image(f"/nas/qpj/results/{scene_name}/{spp_list[i]}spp.exr", image=input_img['default'], hdr=True, show_info=False)
                    # save results
                    # save_image(f"/nas/qpj/results/{scene_name}/{cfg['tag']}-{spp_list[i]}.den.png", image=result, hdr=True)
                    save_image(f"/nas/qpj/results/{scene_name}/NeuralJS/{spp_list[i]}.den.exr", image=result, hdr=True)
                    rela_l2 = (result - ref_img)**2 / (torch.mean(ref_img, dim=1, keepdims=True)**2 + 0.01)
                    save_image(f"/nas/qpj/results/{scene_name}/NeuralJS/{spp_list[i]}.relaL2.exr", image=rela_l2, hdr=True)