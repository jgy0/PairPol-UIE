import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import argparse

# from thop import profile
# from net.net import net
from net.lformer import net
from data import get_eval_set
from torchvision import transforms
from torch.utils.data import DataLoader
from utils import *
from torchsummary import summary


# Examples:
# python eval_merged.py --U2000s
# python eval_merged.py --RGBP_UIE
# python eval_merged.py --UCPD
# python eval_merged.py --RGBP_UIE --data_test /path/to/I/ --output_folder results/RGBP_UIE/


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_tensor_img(tensor, save_path):
    img = transforms.ToPILImage()(tensor.squeeze(0).cpu())
    img.save(save_path)


def eval(model, testing_data_loader, output_folder,
         use_input_post=False,
         print_corr=False):
    torch.set_grad_enabled(False)
    model.eval()
    print(count_parameters(model))

    mkdir(output_folder)
    mkdir(os.path.join(output_folder, 'J'))
    mkdir(os.path.join(output_folder, 'T'))
    mkdir(os.path.join(output_folder, 'A'))

    print('\nEvaluation:')
    for batch in testing_data_loader:
        with torch.no_grad():
            input, dop, name = batch[0], batch[1], batch[2]


            if use_input_post:
                input = post_process_for_metrics(input)

            input = input.cuda()
            dop = dop.cuda()
            print(name)

            J, Jraw, T, A, g, _ = model(input)  # , dop

            # J_phys = (input - (1.0 - T) * A) / (T + 1e-6)
            # J_phys = torch.clamp(J_phys, 0, 1)
            J = torch.clamp(J, 0, 1)
            T = torch.clamp(T, 0, 1)
            A = torch.clamp(A, 0, 1)
            # Jraw = torch.clamp(Jraw, 0, 1)

            if print_corr:
                I = J * T + (1.0 - T) * A
                gray = 0.299 * I[:, 0:1] + 0.587 * I[:, 1:2] + 0.114 * I[:, 2:3]
                corr = torch.mean((T - T.mean()) * (gray - gray.mean())) / (T.std() * gray.std() + 1e-6)
                print(corr)

        save_tensor_img(J, os.path.join(output_folder, 'J', name[0]))
        save_tensor_img(T, os.path.join(output_folder, 'T', name[0]))
        save_tensor_img(A, os.path.join(output_folder, 'A', name[0]))

        torch.cuda.empty_cache()

    print('===> End evaluation')
    torch.set_grad_enabled(True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Eval')
    parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
    parser.add_argument('--gpu_mode', type=bool, default=True)
    parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
    parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')

    parser.add_argument('--U2000s', action='store_true', help='output U2000s dataset')
    parser.add_argument('--RGBP_UIE', action='store_true', help='output RGBP-UIE dataset')
    parser.add_argument('--UCPD', action='store_true', help='output UCPD dataset')

    parser.add_argument('--data_test', type=str, default=None, help='custom test image folder')
    parser.add_argument('--model', type=str,
                        default='/home/guangyao/code/unsupervised/4.13/weights/U2100_5-11/epoch_50.pth',
                        help='Pretrained base model')
    parser.add_argument('--output_folder', type=str, default="results/U2100_5-27-U2000/", help='custom output folder')
    parser.add_argument('--strict', action='store_true', help='load model with strict=True')

    opt = parser.parse_args()

    cuda = True
    if cuda and not torch.cuda.is_available():
        raise Exception('No GPU found, or need to change CUDA_VISIBLE_DEVICES number')

    print('===> Loading datasets')

    use_input_post = False
    print_corr = False
    strict_load = opt.strict

    if opt.U2000s:
        data_test = opt.data_test or '/home/guangyao/datasets/U2100/test/I/'
        output_folder = opt.output_folder or 'results/U2100_5-27/'
        strict_load = opt.strict if opt.strict else False

    elif opt.RGBP_UIE:
        data_test = opt.data_test or '/home/guangyao/datasets/real_underwater/I/'
        output_folder = opt.output_folder or 'results/RGBP_UIE_5-27/'
        use_input_post = True
        print_corr = True
        strict_load = True if not opt.strict else opt.strict

    elif opt.UCPD:
        data_test = opt.data_test or '/home/guangyao/datasets/UCPD/I/'
        output_folder = opt.output_folder or 'results/UCPD_5-27/'
        use_input_post = True
        print_corr = True
        strict_load = True if not opt.strict else opt.strict

    else:
        # 默认跑 U2000s，避免忘记传数据集参数时报错
        data_test = opt.data_test or '/home/guangyao/datasets/U2100/test/I/'
        output_folder = opt.output_folder or 'results/U2100_5-27/'
        strict_load = False

    test_set = get_eval_set(data_test)
    testing_data_loader = DataLoader(dataset=test_set,
                                     num_workers=opt.threads,
                                     batch_size=opt.testBatchSize,
                                     shuffle=False)

    print('===> Building model')
    model = net().cuda()
    model.load_state_dict(torch.load(opt.model, map_location=lambda storage, loc: storage), strict=strict_load)
    print('Pre-trained model is loaded.')

    eval(model, testing_data_loader, output_folder,
         use_input_post=use_input_post,
         print_corr=print_corr)
