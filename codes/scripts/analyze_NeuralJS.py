from torch.utils.tensorboard import SummaryWriter
from glob import glob
import re
import sys
sys.path.append('./codes')
from utils.utils import *
from utils.loss import *
import time

LOG_PATH = '/home/qpj/project/MC_kernel_regression/results/log'
RET_PATH = '/ssd0/qpj/NeuralJS_combiner/results/test_out'
GT_PATH = '/ssd0/qpj/NeuralJS_combiner/data/test/target'
SCENES=["curly-hair", "glass-of-water","veach-ajar", "staircase2", "dragon-2"]
get_spp = lambda p: int(re.search(r'_(\d+)', file_name(p)).group(1))
get_psnr = PSNRLoss()
get_rmse = RMSELoss()

for scene in SCENES:
    gt = image_to_tensor(load_image(GT_PATH+f'/{scene}.exr')['default'])
    scene_dir = f'{RET_PATH}/{scene}'
    img_list = list(glob(scene_dir+'/*.exr'))
    for img in img_list:
        if 'gt' in img:
            img_list.remove(img)
    img_list = sorted(img_list, key=get_spp)
    for img in img_list:
        spp = get_spp(img)
        data = image_to_tensor(load_image(img)['default'])
        if 'afgsa_js' in img:
            tag = 'afgsa_js'
        elif 'afgsa' in img:
            tag = 'afgsa'
        elif 'kpcn_js' in img:
            tag = 'kpcn_js'
        elif 'kpcn' in img:
            tag = 'kpcn'
        else:
            tag = 'pt'
        loss_psnr = get_psnr(data, gt)
        loss_rmse = get_rmse(data, gt)
        writer = SummaryWriter(f'{LOG_PATH}/NeuralJS-{tag}')
        scene_name = scene.replace('-', '_')
        writer.add_scalar(f'test/psnr-{scene_name}', loss_psnr, spp)
        writer.add_scalar(f'test/rmse-{scene_name}', loss_rmse, spp)
        # print(img, loss_psnr, loss_rmse)
        # print(img, spp)
