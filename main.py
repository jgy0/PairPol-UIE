import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
from torchvision.transforms import Resize
import argparse
import torchvision.utils as vutils
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.optim.lr_scheduler as lrs
from torch.utils.data import DataLoader
from net.lformer import net
from data import get_training_set, get_eval_set
from utils import *
from torch.utils.tensorboard import SummaryWriter
import pyiqa
from math import exp
import pyiqa

#python main.py --data_train /data2/lhq/dataset/pair_lie_dataset/PairLIE-training-dataset/ --save_folder weights/prior0.4
# Training settings
parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--sampling_mode', choices=['local2', 'local4', 'local8', 'global'],
                    default='local2', help='Paired sampling; all modes output H/2 x W/2')
parser.add_argument('--batchSize', type=int, default=1, help='training batch size')
parser.add_argument('--nEpochs', type=int, default=50, help='number of epochs to train for')
parser.add_argument('--snapshots', type=int, default=1, help='Snapshots')
parser.add_argument('--start_iter', type=int, default=1, help='Starting Epoch')
parser.add_argument('--lr', type=float, default=1e-5, help='Learning Rate. Default=1e-4')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=8, help='number of threads for data loader to use')
parser.add_argument('--decay', type=int, default=100, help='learning rate decay type')
parser.add_argument('--gamma', type=float, default=0.5, help='learning rate decay factor for step decay')
parser.add_argument('--seed', type=int, default=32, help='random seed to use. Default=32')
parser.add_argument('--data_train', type=str, default='/home/guangyao/datasets/U2100/train/I/') # 3090        /home/guangyao/code/data/U2100/train/I/
parser.add_argument('--data_val', type=str, default='/home/guangyao/datasets/U2100/train/I/')   # 3090       /home/guangyao/code/data/U2100/test/I/
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
parser.add_argument('--save_folder', default='weights/local_8/', help='Location to save checkpoint models')
parser.add_argument('--logroot', default='logs/local8', help='Location to save logs')
parser.add_argument('--output_folder', default='results/local_8', help='Location to save checkpoint models')
opt = parser.parse_args()
print('Sampling mode:', opt.sampling_mode)

def seed_torch(seed=opt.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
seed_torch()
cudnn.benchmark = True



def train():
    model.train()
    loss_print = 0
    """ CLIP, preprocess = clip.load("RN50", device=device)
    torch_resize = Resize([224,224])

    text1 = clip.tokenize(["low light image", "high light image"]).to(device)
    text2 = clip.tokenize(["noisy", "noiseless"]).to(device) """
    #text3 = clip.tokenize(["noisy", "noiseless"]).to(device)
    """ I_clip_pool = ImagePool(50)
    real_B=np.array([[0., 1.]])
    real_B=torch.Tensor(real_B).to(device) """

    l_e = L_exp(48,0.5)
    # l_color = L_color()
    l_spa = L_spa()
    l_tv = L_TV()
    mse_loss = torch.nn.MSELoss().cuda()
    #criterionCycle = torch.nn.L1Loss()
    accumulation_steps = 8
    for iteration, batch in enumerate(training_data_loader, 1):

        input,dop, file1 = batch[0], batch[1],batch[2]
        input = input.cuda()
        dop= dop.cuda()

        mask1, mask2 = generate_mask_pair(input, mode=opt.sampling_mode)
        im1 = generate_subimages(input, mask1)
        im2 = generate_subimages(input, mask2)

        dop1=generate_subimages(dop,mask1)
        dop2=generate_subimages(dop,mask2)

        # im2 = gamma_correction(im2)
        #print(im1)
        im1 = im1.cuda()
        im2 = im2.cuda()


        J1,Jraw1, T1, A1,g1,pt1= model(im1)  # dop1,
        J2,Jraw2, T2, A2,g2,pt2 = model(im2)  # dop2,
        J3,_,_,_,_ ,_= model(input)  # dop,
        sub_r1 = generate_subimages(J3,mask1)
        sub_r2 = generate_subimages(J3,mask2)


        J1 = torch.clamp(J1, 0, 1)
        J2 = torch.clamp(J2, 0, 1)
        T1 = torch.clamp(T1, 0, 1)
        T2 = torch.clamp(T2, 0, 1)
        A1 = torch.clamp(A1, 0, 1)    #A1 = torch.clamp(A1, 0.5, 1)
        A2 = torch.clamp(A2, 0, 1)


        # -----------------------------
        # 1) J 主损失
        # -----------------------------
        Jt1, gt1 = awb_teacher_torch(im1)
        y1, u1, v1 = rgb_to_yuv(J1)
        yt, ut, vt = rgb_to_yuv(Jt1)
        loss_teacher_chroma = (u1 - ut).abs().mean() + (v1 - vt).abs().mean()
        #  平滑暗区 Mask   不然颜色发紫
        with torch.no_grad():
            y_in = 0.299 * im1[:, 0:1] + 0.587 * im1[:, 1:2] + 0.114 * im1[:, 2:3]
            m = (y_in > 0.05).float().clamp(0.1, 1.0)  # 给一个 0.1 的保底权重
            m = m.mean(dim=(2, 3), keepdim=False).clamp(0, 1)
        loss_teacher_g = ((g1 - gt1).abs().mean(dim=1, keepdim=True) * m).mean()
        loss_exp = exposure_loss_global(J1, target=0.52)

        loss_wb = gray_world_loss(J1)
        loss_std = torch.abs(J1.std() - 0.18)
        loss_cr = channel_ratio_loss(J1)

        loss_J = (
                0.5 * loss_teacher_chroma
                + 0.2*loss_teacher_g
                + 0.5 * loss_exp
                + 0.02 * loss_wb +
                0.05 * loss_std +
                0.05 * loss_cr
        )

        # -----------------------------
        # 2) 物理一致性：J/T/A 回解释输入
        # -----------------------------
        I_rec = J1 * T1 + (1.0 - T1) * A1
        loss_phy = mse_loss(I_rec, im1)
        # 下面这个重退化损失加了没啥区别
        # lam = np.random.uniform(0, 1)
        # img1_mix = lam * im1 + (1 - lam) * J1
        # J1_mix,_,T1_mix, A1_mix, _ ,_= model(img1_mix)
        # loss_rec = mse_loss(J1_mix, J1.detach())

        # T 平滑：用 edge-aware，而不是固定均值先验
        loss_t_smooth = edge_aware_tv_loss(T1, J1.detach())


        B1 = (1.0 - T1) * A1

        def grad_mag(x):
            dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
            dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
            return dx.mean() + dy.mean()

        loss_B = grad_mag(B1)

        loss_phy_all = loss_phy#  + loss_rec  # + 0.2 * loss_t_smooth +0.05 * loss_B

        # -----------------------------
        # 3) DOP consistency
        # -----------------------------
        D_hat = J1 * T1  # target/direct term
        B_hat = (1.0 - T1) * A1  # backscatter term
        I_hat = D_hat + B_hat + 1e-6
        #  估计 散射偏振度
        Pb = estimate_rho_b_v2(dop1, im1).clamp(0, 0.5)  # [B]
        ps = Pb[:, None, None, None]

        # 先把 D_hat / B_hat 从 RGB 变成单通道亮度
        D_y = 0.299 * D_hat[:, 0:1] + 0.587 * D_hat[:, 1:2] + 0.114 * D_hat[:, 2:3]
        B_y = 0.299 * B_hat[:, 0:1] + 0.587 * B_hat[:, 1:2] + 0.114 * B_hat[:, 2:3]
        I_y = D_y + B_y + 1e-6
        # 直接算单通道 dop_pred
        # pt1 = torch.full_like(ps, 0.05)
        # pt1 = torch.sigmoid(model.ptar_logit)
        dop_pred = (pt1 * D_y + ps * B_y) / I_y  # [B,1,H,W]

        with torch.no_grad():
            y_in = 0.299 * im1[:, 0:1] + 0.587 * im1[:, 1:2] + 0.114 * im1[:, 2:3]
            mask_id = (y_in > 0.08).float()  # 0.05~0.15 可调
        loss_dop = ((dop_pred - dop1).abs() * mask_id).sum() / (mask_id.sum() + 1e-6)


        # -----------------------------
        # 5) J1/J2：改成低频 + 统计一致性
        # -----------------------------
        loss_J_cons = low_freq_consistency_loss(J1, J2, kernel_size=9, mode='l1') \
                      + 0.2 * color_stat_consistency_loss(J1, J2)

        # -----------------------------
        # 7) 总损失
        # -----------------------------
        if epoch <= 10:
            w_dop = 0.0
        elif epoch <= 20:
            w_dop = 0.005
        else:
            w_dop = 0.01

        # 强迫子图 J1/J2 经过重组后，与完整输入得到的 J3 的对应部分保持一致
        # loss_consis = (sub_r1 - J1).abs().mean() + (sub_r2 - J2).abs().mean()
        #


        gray = 0.299 * im1[:, 0:1] + 0.587 * im1[:, 1:2] + 0.114 * im1[:, 2:3]
        local_mean = F.avg_pool2d(gray, 9, 1, 4)
        local_var = F.avg_pool2d((gray - local_mean) ** 2, 9, 1, 4)

        # 低方差区更可能是散射 veil 主导区
        mask_bs = (local_var < 0.002).float()

        loss_t_bs = ((T1 - 0.4).abs() * mask_bs).sum() / (mask_bs.sum() + 1e-6)



        loss = (
                + 1.0 * loss_J
                + 1.0 * loss_phy_all
                + 0.02 * loss_t_bs
                # +0.02 * loss_dop
                + 0.1 * loss_J_cons
                # + loss_consis
                # + w_dop * loss_dop
        )
        #print(loss4)
        # 将 loss 除以累加步数
        loss = loss / accumulation_steps
        loss.backward()
        if iteration % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        # optimizer.zero_grad()
        # loss.backward()
        # optimizer.step()
        loss_print = loss_print + loss.item()
        # -----------------------------
        # 【新增】保存 AWB Teacher 和 模型的恢复结果
        # -----------------------------
        if iteration % 100 == 0:
            print("loss_J:", loss_J.item(),
                  "loss_phy:", loss_phy_all.item(),
                  "loss_Jcons:", loss_J_cons.item(),
                  # "loss_consis:", loss_consis.item(),
                  "loss_dop:",loss_dop.item(),
                  )

            # 创建保存图片的文件夹
            debug_dir = os.path.join(opt.output_folder, "train_debug")
            os.makedirs(debug_dir, exist_ok=True)

            # 拼接图片进行对比: [原图 | AWB Teacher结果 | 模型最终输出J1]
            # 把这三者在宽度的维度(dim=3)拼起来，方便直观对比
            with torch.no_grad():
                vis_img = torch.cat([im1, Jt1, J1], dim=3)
                save_path = os.path.join(debug_dir, f"epoch_{epoch}_iter_{iteration}.jpg")
                # 保存为图片
                vutils.save_image(vis_img, save_path, nrow=1, normalize=False)

        if iteration % 100 == 0:
            print("===> Epoch[{}]({}/{}): Loss: {:.4f} || Learning rate: lr={}.".format(epoch,
                iteration, len(training_data_loader), loss_print, optimizer.param_groups[0]['lr']))
            loss_print = 0

def checkpoint(epoch):
    model_out_path = opt.save_folder+"epoch_{}.pth".format(epoch)
    torch.save(model.state_dict(), model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))
def ssim(prediction, target):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(target, ref):
    '''
    calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    psnr = 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(diff)))
    return psnr

cuda = opt.gpu_mode
if cuda and not torch.cuda.is_available():
    raise Exception("No GPU found, please run without --cuda")
device = "cuda" if torch.cuda.is_available() else "cpu"

print('===> Loading datasets')
train_set = get_training_set(opt.data_train)
training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=True)
test_set = get_eval_set(opt.data_val)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

print('===> Building model ')
model= net().cuda()
optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)

writer = SummaryWriter(opt.logroot)
milestones = []
for i in range(1, opt.nEpochs+1):
    if i % opt.decay == 0:
        milestones.append(i)

scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)
label_dir = '/home/guangyao/datasets/U2100/test/I/'
score_best = 0
# shutil.rmtree(opt.save_folder)
# os.mkdir(opt.save_folder)
if not os.path.exists(opt.save_folder):
    os.mkdir(opt.save_folder)




for epoch in range(opt.start_iter, opt.nEpochs + 1):
    train()
    scheduler.step()
    # if epoch == 61:
    #     for param_group in optimizer.param_groups:
    #         param_group['lr'] *= 0.5
    #     print("Switch to joint finetuning, lr reduced to:", optimizer.param_groups[0]['lr'])
    if epoch % opt.snapshots == 0:
    #if epoch == 0:
        checkpoint(epoch)

