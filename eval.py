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



parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
# parser.add_argument('--data_test', type=str, default='../dataset/LIE/LOL-test/raw')
# parser.add_argument('--data_test', type=str, default='../dataset/LIE/SICE-test/image')
parser.add_argument('--data_test', type=str, default='/home/guangyao/datasets/U2100/test/I/')
parser.add_argument('--model', default='/home/guangyao/code/unsupervised/4.13/weights/local_8/epoch_50.pth', help='Pretrained base model')  #
parser.add_argument('--output_folder', type=str, default='results/local8') 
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


        if not os.path.exists(opt.output_folder):
            os.mkdir(opt.output_folder)


            os.mkdir(opt.output_folder + '/J/')
            os.mkdir(opt.output_folder + '/T/')
            os.mkdir(opt.output_folder + '/A/')



        J = J.cpu()
        T = T.cpu()
        A = A.cpu()



        J_img = transforms.ToPILImage()(J.squeeze(0))
        T_img = transforms.ToPILImage()(T.squeeze(0))
        A_img = transforms.ToPILImage()(A.squeeze(0))




        J_img.save(opt.output_folder + '/J/' + name[0])
        T_img.save(opt.output_folder + '/T/' + name[0])
        A_img.save(opt.output_folder + '/A/' + name[0])



    torch.set_grad_enabled(True)

eval()


