import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import time
import argparse
#from thop import profile
#from net.net import net
from net.lformer import net
from data import get_eval_set
from torchvision import transforms
from torch.utils.data import DataLoader
from utils import *
from torchsummary import summary

#python eval.py --data_test /data2/lhq/dataset/pair_lie_dataset/PairLIE-testing-dataset/MEF --output_folder /data2/lhq/PairLIE/results/MEF

parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
# parser.add_argument('--data_test', type=str, default='../dataset/LIE/LOL-test/raw')
# parser.add_argument('--data_test', type=str, default='../dataset/LIE/SICE-test/image')
parser.add_argument('--data_test', type=str, default='/home/guangyao/datasets/U2100/test/I/')
parser.add_argument('--model', default='/home/guangyao/code/unsupervised/4.13/weights/local_8/epoch_50.pth', help='Pretrained base model')  #
parser.add_argument('--output_folder', type=str, default='results/local8') # /home/guangyao/code/unsupervised/DENet_method2/weights/U2100_3-12/epoch_100.pth
opt = parser.parse_args()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
print('===> Loading datasets')
test_set = get_eval_set(opt.data_test)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

print('===> Building model')
model = net().cuda()
model.load_state_dict(torch.load(opt.model, map_location=lambda storage, loc: storage))  # ,strict=False
print('Pre-trained model is loaded.')
# if 'U2000' in opt.model:
#     model.J_net.set_delta_scale(0.15, 0.04)
# else:
#     model.J_net.set_delta_scale(0.6, 0.3)

def eval():
    torch.set_grad_enabled(False)
    model.eval()
    print(count_parameters(model))






    print('\nEvaluation:')
    for batch in testing_data_loader:
        with torch.no_grad():
            input, name = batch[0], batch[1]
        #input = gamma_correction(input)
        input = input.cuda()
        print(name)

        with torch.no_grad():
            #print(input)
            J, Jraw,T, A,g,_= model(input) # ,dop

            # J_phys = (input - (1.0 - T) * A) / (T + 1e-6)
            # J_phys = torch.clamp(J_phys, 0, 1)
            J = torch.clamp(J, 0, 1)
            T = torch.clamp(T, 0, 1)
            A = torch.clamp(A, 0, 1)
            # Jraw=torch.clamp(Jraw, 0, 1)

            #
            # J_for_metric = post_process_for_metrics(J)  # 专门用于测试指标的后处理

            # mu = J.mean(dim=[1, 2, 3], keepdim=True)
            # scale = torch.where(mu < 0.42, torch.tensor(1.05, device=J.device), torch.tensor(1.0, device=J.device))
            # J = torch.clamp(J * scale, 0, 1)
            # J = J * 1.05 + 0.02
            # J = torch.clamp(J, 0, 1)


        if not os.path.exists(opt.output_folder):
            os.mkdir(opt.output_folder)

            # os.mkdir(opt.output_folder + '/Jraw/')
            os.mkdir(opt.output_folder + '/J/')
            os.mkdir(opt.output_folder + '/T/')
            os.mkdir(opt.output_folder + '/A/')
            # os.mkdir(opt.output_folder + '/J_phys/')


        J = J.cpu()
        T = T.cpu()
        A = A.cpu()
        # Jraw = Jraw.cpu()
        # J_phys= J_phys.cpu()



        J_img = transforms.ToPILImage()(J.squeeze(0))
        # J_img = transforms.ToPILImage()(J_for_metric.squeeze(0))  # 使用处理后的图保存
        # J_img.save(opt.output_folder + '/J/' + name[0])
        T_img = transforms.ToPILImage()(T.squeeze(0))
        A_img = transforms.ToPILImage()(A.squeeze(0))
        # Jraw_img=transforms.ToPILImage()(Jraw.squeeze(0))
        # J_phys_img=transforms.ToPILImage()(J_phys.squeeze(0))



        J_img.save(opt.output_folder + '/J/' + name[0])
        T_img.save(opt.output_folder + '/T/' + name[0])
        A_img.save(opt.output_folder + '/A/' + name[0])
        # Jraw_img.save(opt.output_folder + '/Jraw/' + name[0])
        # J_phys_img.save(opt.output_folder + '/J_phys/' + name[0])


    torch.set_grad_enabled(True)

eval()


