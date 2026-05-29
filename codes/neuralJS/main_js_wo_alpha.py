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

from neuralJS.js import *
from model.model import *
from utils.loss import *
from utils.utils import *
from model.kpcn import *
import torch.utils.data
from tqdm import tqdm
import copy


class Dataset(torch.utils.data.Dataset):
    def __init__(self, input_spp) -> None:
        super().__init__()
        self.patches_per_image = 256
        self.patch_size = 128
        self.samples = list()
        SCENES = [
            'bathroom',
            'bedroom',
            'car2',
            'classroom',
            'dining-room',
            'spaceship',
            'staircase'
        ]
        for scene in SCENES:
            fn_list = get_scene_name_list(f'/nas/qpj/tianshu/{scene}/', suffix='npy')
            print(f'loading {scene} ...')
            for VIEWS in tqdm(fn_list):
                view_list = sorted(glob(f'{VIEWS}*.npy'), key=get_spp)
                img = np.load(f"{VIEWS}-{opt['spp']:04d}spp.exr.npy", allow_pickle=True).item()
                ref = np.load(view_list[-1], allow_pickle=True).item()['default']
                img = process_img(img)
                ref = np.nan_to_num(ref)
                ref = np.clip(ref, 0, np.max(ref))

                # get Y
                x = copy.deepcopy(img)
                with torch.no_grad():
                    yImg = denoiser(dict_to_tensor(x, batch=True, device=device))
                yImg = yImg.squeeze(0).permute(1, 2, 0).cpu().numpy()

                xImg = np.concatenate([img['default'], img['colorVariance'], yImg, ref], axis=2)

                # crop
                patches = sample_patches_strided(yImg.shape[:-1], self.patch_size, self.patches_per_image, )
                for pos in patches:
                    self.samples.append(crop(xImg, pos, self.patch_size))
                
                
    def __len__(self):
        return len(self.samples)
    
    
    def __getitem__(self, index):
        image = torch.from_numpy(self.samples[index]).permute([2, 0, 1])
        image = torch.nan_to_num(image)
        return image[:7,:,:], image[7:,:,:]


def load_checkpoint(cp_file: str, model: nn.Module, optimizer):
    state = State(model, opt, optimizer)
    state.load(cp_file, opt['gpu'])
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--denoiser', '-D', type=str, choices=['kpcn', 'kr'], required=True)
    parser.add_argument('--mode', '-m', type=str, choices=['train', 'test'], required=True)
    parser.add_argument('--spp', type=int, required=True)
    opt = vars(parser.parse_args())
    device = torch.device(f"cuda:{opt['gpu']}")


    # initialize model
    if opt['denoiser'] == 'kpcn':
        diffNet = KPCN('diffuse')
        specNet = KPCN('specular')
        load_checkpoint('checkpoints/kpcn_diffuse/last.pth', diffNet, optim.Adam(diffNet.parameters()))
        load_checkpoint('checkpoints/kpcn_specular/last.pth', specNet, optim.Adam(specNet.parameters()))
        denoiser = KPCN_total(diffNet, specNet)
    elif opt['denoiser'] == 'kr':
        denoiser = Kernel_consistent_regression(
            embedding_width=64,
            fea_dim=12,
            shrink_by_spp=False,
            is_resnet=False
        )
        load_checkpoint('checkpoints/kernel_consistent_wo_shrink/last.pth', denoiser, optim.Adam(denoiser.parameters()), DDP=False)
    denoiser = denoiser.cuda(device)
    js_net = JS_wo_alpha_Net().cuda(device)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, js_net.parameters()), lr=1e-4)
    print(js_net)
    (total_num, trainable_num) = get_parameter_number(js_net)
    print(f'Total parameters: {total_num};\t Trainable parameters: {trainable_num}')
    state = load_checkpoint(f"checkpoints/NeuralJS_wo_alpha-{opt['spp']}/last.pth", js_net, optimizer)

    time_s = time.strftime('%m-%d-%h-%M', time.localtime())

    if opt['mode'] == 'train':
        criterion = get_loss_function('relaL2')
        scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
        dataset = Dataset(opt['spp'])
        dataloader = DataLoader(dataset, opt['batch_size'], num_workers=4, shuffle=True)
        start_epoch = state.epoch + 1
        print(f'start from {start_epoch} epoch')

        writer = SummaryWriter(f"/nas/qpj/results/log/NeuralJS-{opt['spp']}-{time_s}")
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
            mkdir(f"checkpoints/NeuralJS_wo_alpha-{opt['spp']}")
            state.save(f"checkpoints/NeuralJS_wo_alpha-{opt['spp']}/last.pth")
            if (epoch + 1) % 5 == 0:
                state.save(f"checkpoints/NeuralJS_wo_alpha-{opt['spp']}/{epoch+1:04d}.pth")
    elif opt['mode'] == 'test':
        test_scenes = get_scene_name_list('data/test/', suffix='exr.npy')
        criterion = {
            'rmse': get_loss_function('rmse'),
            'psnr': get_loss_function('psnr')
        }

        js_net.eval()
        with torch.no_grad():
            for scene in test_scenes:
                scene_name = file_name(scene)
                # if scene_name != 'curly_hair':
                #     continue
                data, spp_list = process_npy_scene(scene, device)
                ref_img = data[-1]['default']

                # save ref image
                path = '/nas/qpj/results'
                if not path_exits(f"{path}/{scene_name}/ref.exr"):
                    save_image(f"{path}/{scene_name}/ref.exr", image=ref_img, hdr=True)

                writer = SummaryWriter(f"/nas/qpj/results/log/test-js{opt['spp']}-{state.epoch+1:04d}epoch-{time_s}")
                pt_writer = SummaryWriter(f"/nas/qpj/results/log/test-PT")
                print(scene_name)
                for i, input_img in enumerate(data[:-1]):
                    spp = spp_list[i]
                    # get Y
                    yImg = denoiser(input_img)
                    xImg = torch.cat((input_img['default'], input_img['colorVariance'], yImg), dim=1)

                    ret, shrinkage, var, sse, r = js_net(xImg, DEBUG=True)

                    for name, cri in criterion.items():
                        loss = cri(ret, ref_img)
                        pt_loss = cri(input_img['default'], ref_img)
                        writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", loss, spp_list[i])
                        pt_writer.add_scalar(f"test/{name}-{scene_name.replace('-', '_')}", pt_loss, spp_list[i])

                    # save pt
                    if not path_exits(f"{path}/{scene_name}/{spp_list[i]}spp.exr"):
                        save_image(f"{path}/{scene_name}/{spp_list[i]}spp.exr", image=input_img['default'], show_info=False)
                    # save results
                    save_image(f"{path}/{scene_name}/js{opt['spp']}/{spp_list[i]}.den.exr", image=ret)
                    save_image(f"{path}/{scene_name}/js{opt['spp']}/thumbs/{spp_list[i]}.den.png", image=ret, hdr=True)
                    save_image(f"{path}/{scene_name}/js{opt['spp']}/thumbs/{spp_list[i]}.shrinkage.exr", image=shrinkage, hdr=True)
                    save_image(f"{path}/{scene_name}/js{opt['spp']}/thumbs/{spp_list[i]}.var.exr", image=var, hdr=True)
                    save_image(f"{path}/{scene_name}/js{opt['spp']}/thumbs/{spp_list[i]}.sse.exr", image=sse, hdr=True)
                    save_image(f"{path}/{scene_name}/js{opt['spp']}/thumbs/{spp_list[i]}.r.exr", image=r, hdr=True)