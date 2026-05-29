import yaml
import argparse


def load_yaml(file):
    with open(file) as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    return data


class Options():
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()

        # self.parser.add_argument('--gpu')
        self.parser.add_argument('--n_epochs', type=int, default=100)
        self.parser.add_argument('--n_eval', type=int, default=10)
        self.parser.add_argument('--n_save_checkpoints', type=int, default=10)
        self.parser.add_argument('--train_loss', type=str, default='l1')
        self.parser.add_argument('--eval_loss', type=str, default='rmse')
        self.parser.add_argument('--test_loss', type=str, nargs='+', default=['rmse', 'psnr'])
        self.parser.add_argument('--mode', type=str, default='train')
        self.parser.add_argument('--gpu', type=int, default=0)
        # tag for debug
        self.parser.add_argument('--tag', type=str)
        self.parser.add_argument('--debug', action='store_true')

        self.parser.add_argument('--save_path', type=str, default='data/train/')
        self.parser.add_argument('--train_path', type=str, default='data/train/')
        self.parser.add_argument('--eval_path', type=str, default='data/eval/')
        self.parser.add_argument('--test_path', type=str, default='data/test')
        self.parser.add_argument('--checkpoints', type=str, default='checkpoints/')
        self.parser.add_argument('--ckpt_denoiser', type=str)
        self.parser.add_argument('--num_buffers', type=int, default=10)

        self.parser.add_argument('--lr', type=float, default=1e-4)
        self.parser.add_argument('--lr_scheduler', type=str, default='step')
        self.parser.add_argument('--lr_step', type=int, default=10)
        self.parser.add_argument('--lr_gamma', type=float, default=0.8)
        self.parser.add_argument('--batch_size', type=int, default=32)
        # self.parser.add_argument('--num_workers', type=int, default=1)
        self.parser.add_argument('--lambda_reg', type=float, default=1e-6)
        self.parser.add_argument('--lambda_wcmc', type=float, default=0.1)

        # network info
        # self.parser.add_argument('--in_channels', type=int, default=8)
        self.parser.add_argument('--embedding_width', type=int, default=64)
        self.parser.add_argument('-F', '--feature_dimension', type=int, default=12)
        self.parser.add_argument('--kernel_size', type=int, default=11)
        self.parser.add_argument('--inferK', type=int, default=11)

        self.parser.add_argument('-I', '--input', type=str)
        self.parser.add_argument('--GT', type=str, default=None)

        self.parser.add_argument('--feature', type=str, nargs='+', default=[
            'default',              #3
            'colorVariance',        #1
            'albedo',               #3 
            'albedoVariance',       #1
            # 'depth',                #1
            # 'depthVariance',        #1
            'diffuse',              #3
            'diffuseVariance',      #1
            'normal',               #3
            'normalVariance',       #1
            'specular',             #3
            'specularVariance',     #1
            # 'visibility',           #1
            # 'visibilityVariance'    #1
            ])

        self.opt = vars(self.parser.parse_args())

        # load yaml
        # self.opt['test_config'] = load_yaml('config/test.yaml')
        # print(self.opt)