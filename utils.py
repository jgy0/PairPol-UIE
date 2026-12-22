import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFilter
import random
from torchvision.transforms import ToTensor

operation_seed_counter = 0


def get_generator(device="cuda"):
    global operation_seed_counter
    operation_seed_counter += 1
    g_cuda_generator = torch.Generator(device=device)
    g_cuda_generator.manual_seed(operation_seed_counter)
    return g_cuda_generator


def space_to_depth(x, block_size):
    n, c, h, w = x.size()
    unfolded_x = F.unfold(x, block_size, stride=block_size)
    return unfolded_x.view(n, c * block_size ** 2, h // block_size,
                           w // block_size)


def generate_mask_pair(img, mode="local2"):
    """Return reusable sampling masks/indices for two H/2 x W/2 views.

    local2 retains the original adjacent-pixel boolean masks. Other modes
    return [N, H/2, W/2] spatial indices, shared by all channels and reusable
    on aligned RGB, DoLP, predictions, and teacher targets.
    """
    if mode not in ("local2", "local4", "local8", "global"):
        raise ValueError("Unknown sampling mode: {}".format(mode))
    if img.ndim != 4:
        raise ValueError("Expected an NCHW tensor")
    n, c, h, w = img.shape
    if h < 2 or w < 2 or h % 2 or w % 2:
        raise ValueError("Sampling requires positive, even H and W >= 2")
    if mode != "local2":
        shape = (n, h // 2, w // 2)
        k = {"local4": 4, "local8": 8}.get(mode)
        if k is not None and (h < k or w < k):
            raise ValueError("{} requires H and W >= {}".format(mode, k))
        generator = get_generator(img.device)
        count = h * w if k is None else k * k
        first = torch.randint(count, shape, device=img.device, generator=generator)
        # Uniform ordered pairs without replacement within each output position.
        second = torch.randint(count - 1, shape, device=img.device, generator=generator)
        second = second + (second >= first).long()
        if k is None:
            return first, second
        # Windows are centered on the original 2x2 cells, with stride 2.
        # Shift whole windows at boundaries to retain k*k distinct candidates.
        top = (2 * torch.arange(h // 2, device=img.device) - (k - 2) // 2).clamp(0, h - k)
        left = (2 * torch.arange(w // 2, device=img.device) - (k - 2) // 2).clamp(0, w - k)
        origin = top[:, None] * w + left[None, :]
        return (origin + (first // k) * w + first % k,
                origin + (second // k) * w + second % k)
    # prepare masks (N x C x H/2 x W/2)
    n, c, h, w = img.shape
    mask1 = torch.zeros(size=(n * h // 2 * w // 2 * 4,),
                        dtype=torch.bool,
                        device=img.device)
    mask2 = torch.zeros(size=(n * h // 2 * w // 2 * 4,),
                        dtype=torch.bool,
                        device=img.device)
    # prepare random mask pairs
    idx_pair = torch.tensor(
        [[0, 1], [0, 2], [1, 3], [2, 3], [1, 0], [2, 0], [3, 1], [3, 2]],
        dtype=torch.int64,
        device=img.device)
    rd_idx = torch.zeros(size=(n * h // 2 * w // 2,),
                         dtype=torch.int64,
                         device=img.device)
    torch.randint(low=0,
                  high=8,
                  size=(n * h // 2 * w // 2,),
                  generator=get_generator(img.device),
                  out=rd_idx)
    rd_pair_idx = idx_pair[rd_idx]
    rd_pair_idx += torch.arange(start=0,
                                end=n * h // 2 * w // 2 * 4,
                                step=4,
                                dtype=torch.int64,
                                device=img.device).reshape(-1, 1)
    # get masks
    mask1[rd_pair_idx[:, 0]] = 1
    mask2[rd_pair_idx[:, 1]] = 1
    return mask1, mask2


def pair_downsampler(img):
    # img has shape B C H W
    c = img.shape[1]

    filter1 = torch.FloatTensor([[[[0, 0.5], [0.5, 0]]]]).to(img.device)
    filter1 = filter1.repeat(c, 1, 1, 1)

    filter2 = torch.FloatTensor([[[[0.5, 0], [0, 0.5]]]]).to(img.device)
    filter2 = filter2.repeat(c, 1, 1, 1)

    output1 = F.conv2d(img, filter1, stride=2, groups=c)
    output2 = F.conv2d(img, filter2, stride=2, groups=c)

    return output1, output2


def generate_subimages(img, mask):
    n, c, h, w = img.shape
    if mask.dtype == torch.long:
        if tuple(mask.shape) != (n, h // 2, w // 2) or h % 2 or w % 2:
            raise ValueError("Sampling indices must match the aligned image shape")
        indices = mask.reshape(n, 1, -1).expand(-1, c, -1)
        return torch.gather(img.reshape(n, c, h * w), 2, indices).reshape(
            n, c, h // 2, w // 2)
    subimage = torch.zeros(n,
                           c,
                           h // 2,
                           w // 2,
                           dtype=img.dtype,
                           layout=img.layout,
                           device=img.device)
    # per channel
    for i in range(c):
        img_per_channel = space_to_depth(img[:, i:i + 1, :, :], block_size=2)
        img_per_channel = img_per_channel.permute(0, 2, 3, 1).reshape(-1)
        subimage[:, i:i + 1, :, :] = img_per_channel[mask].reshape(
            n, h // 2, w // 2, 1).permute(0, 3, 1, 2)
    return subimage


def gradient(img):
    height = img.size(2)
    width = img.size(3)
    gradient_h = (img[:, :, 2:, :] - img[:, :, :height - 2, :]).abs()
    gradient_w = (img[:, :, :, 2:] - img[:, :, :, :width - 2]).abs()
    return gradient_h, gradient_w


def tv_loss(illumination):
    gradient_illu_h, gradient_illu_w = gradient(illumination)
    loss_h = gradient_illu_h
    loss_w = gradient_illu_w
    loss = loss_h.mean() + loss_w.mean()
    return loss


def C_loss(R1, R2):
    loss = torch.nn.MSELoss()(R1, R2)
    return loss


def R_loss(L1, R1, J1):
    max_rgb1, _ = torch.max(J1.detach(), 1)
    max_rgb1 = max_rgb1.unsqueeze(1)
    # L * R 应该重构出 J1
    loss1 = torch.nn.MSELoss()(L1 * R1, J1.detach()) + torch.nn.MSELoss()(R1, J1.detach() / (L1.detach() + 1e-6))
    loss2 = torch.nn.MSELoss()(L1, max_rgb1) + tv_loss(L1)
    return loss1 + loss2


def P_loss(im1, X1):
    loss = torch.nn.MSELoss()(im1, X1)
    return loss


class ImagePool():
    """This class implements an image buffer that stores previously generated images.

    This buffer enables us to update discriminators using a history of generated images
    rather than the ones produced by the latest generators.
    """

    def __init__(self, pool_size):
        """Initialize the ImagePool class

        Parameters:
            pool_size (int) -- the size of image buffer, if pool_size=0, no buffer will be created
        """
        self.pool_size = pool_size
        if self.pool_size > 0:  # create an empty pool
            self.num_imgs = 0
            self.images = []

    def query(self, images):
        """Return an image from the pool.

        Parameters:
            images: the latest generated images from the generator

        Returns images from the buffer.

        By 50/100, the buffer will return input images.
        By 50/100, the buffer will return images previously stored in the buffer,
        and insert the current images to the buffer.
        """
        if self.pool_size == 0:  # if the buffer size is 0, do nothing
            return images
        return_images = []
        for image in images:
            image = torch.unsqueeze(image.data, 0)
            if self.num_imgs < self.pool_size:  # if the buffer is not full; keep inserting current images to the buffer
                self.num_imgs = self.num_imgs + 1
                self.images.append(image)
                return_images.append(image)
            else:
                p = random.uniform(0, 1)
                if p > 0.5:  # by 50% chance, the buffer will return a previously stored image, and insert the current image into the buffer
                    random_id = random.randint(0, self.pool_size - 1)  # randint is inclusive
                    tmp = self.images[random_id].clone()
                    self.images[random_id] = image
                    return_images.append(tmp)
                else:  # by another 50% chance, the buffer will return the current image
                    return_images.append(image)
        return_images = torch.cat(return_images, 0)  # collect all the images and return
        return return_images


def joint_RGB_horizontal(im1, im2):
    if im1.size == im2.size:
        w, h = im1.size
        result = Image.new('RGB', (w * 2, h))
        result.paste(im1, box=(0, 0))
        result.paste(im2, box=(w, 0))
    return result


def joint_L_horizontal(im1, im2):
    if im1.size == im2.size:
        w, h = im1.size
        result = Image.new('L', (w * 2, h))
        result.paste(im1, box=(0, 0))
        result.paste(im2, box=(w, 0))
    return result


class L_TV(nn.Module):
    def __init__(self, TVLoss_weight=1):
        super(L_TV, self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = (x.size()[2] - 1) * x.size()[3]
        count_w = x.size()[2] * (x.size()[3] - 1)
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.TVLoss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size


class L_color(nn.Module):

    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, x):
        b, c, h, w = x.shape

        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
        Drg = torch.pow(mr - mg, 2)
        Drb = torch.pow(mr - mb, 2)
        Dgb = torch.pow(mb - mg, 2)
        eps = 1e-6
        k = torch.sqrt(Drg ** 2 + Drb ** 2 + Dgb ** 2 + eps)
        # k = torch.pow(torch.pow(Drg,2) + torch.pow(Drb,2) + torch.pow(Dgb,2),0.5)
        return k


# class L_exp(nn.Module):
#
#     def __init__(self,patch_size,mean_val):
#         super(L_exp, self).__init__()
#         # print(1)
#         self.pool = nn.AvgPool2d(patch_size)
#         self.mean_val = mean_val
#     def forward(self, x ):
#
#         b,c,h,w = x.shape
#         x = torch.mean(x,1,keepdim=True)
#         mean = self.pool(x)
#
#         d = torch.mean(torch.pow(mean- torch.FloatTensor([self.mean_val] ).cuda(),2))
#         return d
class L_exp(nn.Module):
    def __init__(self, patch_size, mean_val):
        super(L_exp, self).__init__()
        # 放弃使用局部的 AvgPool2d
        self.mean_val = mean_val

    def forward(self, x):
        # 1. 先计算通道平均亮度 (b, 1, h, w)
        x = torch.mean(x, 1, keepdim=True)
        # 2. 直接计算整张图像的全局均值 (b, 1, 1, 1)，而不是局部均值
        mean = torch.mean(x, [2, 3], keepdim=True)

        # 3. 约束全局平均亮度达到 target
        d = torch.mean(torch.pow(mean - torch.FloatTensor([self.mean_val]).cuda(), 2))
        return d


class L_spa(nn.Module):

    def __init__(self):
        super(L_spa, self).__init__()
        # print(1)kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
        kernel_left = torch.FloatTensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_right = torch.FloatTensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance):
        b, c, h, w = org.shape

        org_mean = torch.mean(org, 1, keepdim=True)
        enhance_mean = torch.mean(enhance, 1, keepdim=True)

        org_pool = self.pool(org_mean)
        enhance_pool = self.pool(enhance_mean)

        weight_diff = torch.max(
            torch.FloatTensor([1]).cuda() + 10000 * torch.min(org_pool - torch.FloatTensor([0.3]).cuda(),
                                                              torch.FloatTensor([0]).cuda()),
            torch.FloatTensor([0.5]).cuda())
        E_1 = torch.mul(torch.sign(enhance_pool - torch.FloatTensor([0.5]).cuda()), enhance_pool - org_pool)

        D_org_letf = F.conv2d(org_pool, self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool, self.weight_right, padding=1)
        D_org_up = F.conv2d(org_pool, self.weight_up, padding=1)
        D_org_down = F.conv2d(org_pool, self.weight_down, padding=1)

        D_enhance_letf = F.conv2d(enhance_pool, self.weight_left, padding=1)
        D_enhance_right = F.conv2d(enhance_pool, self.weight_right, padding=1)
        D_enhance_up = F.conv2d(enhance_pool, self.weight_up, padding=1)
        D_enhance_down = F.conv2d(enhance_pool, self.weight_down, padding=1)

        D_left = torch.pow(D_org_letf - D_enhance_letf, 2)
        D_right = torch.pow(D_org_right - D_enhance_right, 2)
        D_up = torch.pow(D_org_up - D_enhance_up, 2)
        D_down = torch.pow(D_org_down - D_enhance_down, 2)
        E = (D_left + D_right + D_up + D_down)
        # E = 25*(D_left + D_right + D_up +D_down)

        return E


def gamma_correction(images):
    gamma = random.uniform(1.2, 1.5)
    # print(gamma)
    # Apply gamma correction
    corrected_images = images.pow(1 / gamma)

    # Normalize the pixel values between 0 and 1
    corrected_images = torch.clamp(corrected_images, 0, 1)

    return corrected_images


def rgb_to_yuv(x):
    # x in [0,1], shape [B,3,H,W]
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return y, u, v


def gray_world_loss(x):
    mean_rgb = x.mean(dim=[2, 3], keepdim=True)  # [B,3,1,1]
    mr, mg, mb = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
    return ((mr - mg) ** 2 + (mg - mb) ** 2 + (mb - mr) ** 2).mean()


class ColorLoss(nn.Module):
    def __init__(self):
        super(ColorLoss, self).__init__()

    def forward(self, x):
        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
        Dr = torch.pow(mr - 0.5, 2)
        Dg = torch.pow(mg - 0.5, 2)
        Db = torch.pow(mb - 0.5, 2)
        k = torch.pow(torch.pow(Dr, 2) + torch.pow(Dg, 2) + torch.pow(Db, 2), 0.5)
        return k


def channel_ratio_loss(J):
    mean_rgb = J.mean(dim=[2, 3])  # [B,3]
    r, g, b = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
    # 让 r/g, b/g 不要离谱（避免强红/强蓝）
    return ((torch.log((r + 1e-6) / (g + 1e-6))) ** 2 +
            (torch.log((b + 1e-6) / (g + 1e-6))) ** 2).mean()


@torch.no_grad()
def awb_teacher_torch(x, p_white=0.995, mix=0.7, eps=1e-6, use_luma_mask=True):
    """
    x: [B,3,H,W] in [0,1], RGB
    return:
      x_wb: [B,3,H,W] in [0,1]
      g:    [B,3] (RGB gains, normalized by mean)
    """
    x = x.clamp(0, 1)
    B, C, H, W = x.shape
    flat = x.view(B, 3, -1)  # [B,3,N]
    N = flat.shape[-1]

    # Gray-world gain
    mean_c = flat.mean(dim=-1)  # [B,3]
    target = mean_c.mean(dim=-1, keepdim=True)  # [B,1]
    g_gw = target / (mean_c + eps)

    # White-patch gain
    if use_luma_mask:
        # luminance for selecting bright pixels
        lum = 0.299 * flat[:, 0] + 0.587 * flat[:, 1] + 0.114 * flat[:, 2]  # [B,N]
        thr = torch.quantile(lum, q=p_white, dim=-1, keepdim=True)  # [B,1]
        mask = lum >= thr  # [B,N]

        # fallback if mask is empty (rare, but safe)
        # compute "white" per channel on masked pixels
        wp = []
        for c in range(3):
            vals = flat[:, c]  # [B,N]
            # set non-masked to -inf so max ignores them
            v = vals.masked_fill(~mask, float("-inf"))
            wp_c = v.max(dim=-1).values  # [B]
            wp.append(wp_c)
        wp = torch.stack(wp, dim=1)  # [B,3]
        # if some batch has all -inf (mask empty), replace with global quantile per channel
        bad = torch.isinf(wp).any(dim=1)
        if bad.any():
            wp_fallback = torch.quantile(flat[bad], q=p_white, dim=-1)  # [b,3]
            wp[bad] = wp_fallback
    else:
        # simple per-channel percentile (your current behavior)
        wp = torch.quantile(flat, q=p_white, dim=-1)  # [B,3]

    target_wp = wp.mean(dim=-1, keepdim=True)  # [B,1]
    g_wp = target_wp / (wp + eps)

    # mix + clamp + normalize brightness
    g = (1.0 - mix) * g_gw + mix * g_wp
    g = g.clamp(0.3, 3.0)
    g = g / (g.mean(dim=1, keepdim=True) + eps)

    x_wb = (x * g[:, :, None, None]).clamp(0, 1)
    return x_wb, g


def low_pass_blur(x, kernel_size=9):
    """
    对输入做低通平滑，只保留低频信息
    x: [B, C, H, W]
    """
    pad = kernel_size // 2
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)


def low_freq_consistency_loss(x1, x2, kernel_size=9, mode='l1'):
    """
    低频一致性：
    先对两张图做低通，再约束低频部分一致
    """
    x1_low = low_pass_blur(x1, kernel_size)
    x2_low = low_pass_blur(x2, kernel_size)

    if mode == 'l2':
        return F.mse_loss(x1_low, x2_low)
    else:
        return F.l1_loss(x1_low, x2_low)


def color_stat_consistency_loss(x1, x2):
    """
    约束每个通道的均值和标准差一致
    x1, x2: [B, C, H, W]
    """
    mean1 = x1.mean(dim=(2, 3))
    mean2 = x2.mean(dim=(2, 3))

    std1 = x1.std(dim=(2, 3), unbiased=False)
    std2 = x2.std(dim=(2, 3), unbiased=False)

    loss_mean = F.l1_loss(mean1, mean2)
    loss_std = F.l1_loss(std1, std2)

    return loss_mean + loss_std


def edge_aware_tv_loss(x, guide, eps=1e-3):
    """
    x:      要约束平滑的图，如 T
    guide:  引导图，如 input 或 J
    """
    dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])

    gx = torch.mean(torch.abs(guide[:, :, :, 1:] - guide[:, :, :, :-1]), dim=1, keepdim=True)
    gy = torch.mean(torch.abs(guide[:, :, 1:, :] - guide[:, :, :-1, :]), dim=1, keepdim=True)

    wx = torch.exp(-10.0 * gx)
    wy = torch.exp(-10.0 * gy)

    return (dx * wx).mean() + (dy * wy).mean()


def exposure_loss_global(img, target=0.45):
    mu = torch.mean(img, dim=[2, 3])
    return torch.mean((mu - target) ** 2)


def pil_to_np(img_PIL, with_transpose=True):
    """
    Converts image in PIL format to np.array.

    From W x H x C [0...255] to C x W x H [0..1]
    """
    ar = np.array(img_PIL)
    if len(ar.shape) == 3 and ar.shape[-1] == 4:
        ar = ar[:, :, :3]
        # this is alpha channel
    if with_transpose:
        if len(ar.shape) == 3:
            ar = ar.transpose(2, 0, 1)
        else:
            ar = ar[None, ...]

    return ar.astype(np.float32) / 255.


def np_to_pil(img_np):
    """
    Converts image in np.array format to PIL image.

    From C x W x H [0..1] to  W x H x C [0...255]
    :param img_np:
    :return:
    """
    ar = np.clip(img_np * 255, 0, 255).astype(np.uint8)

    if img_np.shape[0] == 1:
        ar = ar[0]
    else:
        assert img_np.shape[0] == 3, img_np.shape
        ar = ar.transpose(1, 2, 0)

    return Image.fromarray(ar)


def np_to_torch(img_np):
    """
    Converts image in numpy.array to torch.Tensor.

    From C x W x H [0..1] to  C x W x H [0..1]

    :param img_np:
    :return:
    """
    return torch.from_numpy(img_np)[None, :]


def torch_to_np(img_var):
    """
    Converts an image in torch.Tensor format to np.array.

    From 1 x C x W x H [0..1] to  C x W x H [0..1]
    :param img_var:
    :return:
    """
    return img_var.detach().cpu().numpy()[0]


def quantize(img, rgb_range):
    pixel_range = 255 / rgb_range
    return img.mul(pixel_range).clamp(0, 255).round().div(pixel_range)


def get_A(x):
    x_np = np.clip(torch_to_np(x), 0, 1)
    x_pil = np_to_pil(x_np)
    h, w = x_pil.size
    windows = (h + w) / 2
    A = x_pil.filter(ImageFilter.GaussianBlur(windows))
    A = ToTensor()(A)
    return A.unsqueeze(0)


# def estimate_PB(dop, img, topk=0.02):
#     # dop: [B,1,H,W]  DoLP_meas
#     # img: [B,3,H,W]  用于选 veiling（建议用输入 im1 或 I_hat 的亮度）
#     y = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]  # [B,1,H,W]
#     B, _, H, W = y.shape
#     y_flat = y.view(B, -1)
#     dop_flat = dop.view(B, -1)
#
#     k = max(1, int(topk * H * W))
#     thr, _ = torch.kthvalue(y_flat, y_flat.size(1) - k + 1, dim=1)  # top-k 阈值
#     mask = (y_flat >= thr[:, None]).float()
#
#     PA = (dop_flat * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)  # [B]
#     return PA
def estimate_rho_b_v2(dop, img, topk=0.02):
    y = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    B, _, H, W = y.shape

    y_flat = y.view(B, -1)
    dop_flat = dop.view(B, -1)

    k = max(1, int(topk * H * W))

    # 亮度 top-k
    thr_y, _ = torch.kthvalue(y_flat, y_flat.size(1) - k + 1, dim=1)
    mask_y = (y_flat >= thr_y[:, None])

    # DoLP top-k（关键！！）
    thr_d, _ = torch.kthvalue(dop_flat, dop_flat.size(1) - k + 1, dim=1)
    mask_d = (dop_flat >= thr_d[:, None])

    # 交集
    mask = (mask_y & mask_d).float()

    rho_b = (dop_flat * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)

    return rho_b.view(B, 1, 1, 1)


import cv2
import numpy as np
import torch


def post_process_for_metrics(img_tensor):
    """
    针对指标优化的后处理：CLAHE + 饱和度增强 + 锐化
    输入: PyTorch Tensor [1, 3, H, W], 范围 [0, 1]
    输出: 处理后的 PyTorch Tensor
    """
    # 1. Tensor 转回 Numpy (H, W, 3) 方便 OpenCV 处理
    img_np = img_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    img_np = (img_np * 255.0).clip(0, 255).astype(np.uint8)

    # --- 步骤 A: CLAHE (提升对比度和 UCIQE 中的分布分量) ---
    #
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img_np = cv2.merge((l, a, b))
    img_np = cv2.cvtColor(img_np, cv2.COLOR_LAB2RGB)

    # # --- 步骤 B: 色彩平衡微调 (HSV 空间拉升饱和度) ---
    # # 同样这里也是数字 2
    # hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    # h, s, v = cv2.split(hsv)
    # # 稍微增加饱和度，通常能大幅提升 UCIQE
    # s = np.clip(s.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)
    # img_np = cv2.merge((h, s, v))
    # img_np = cv2.cvtColor(img_np, cv2.COLOR_HSV2RGB)
    #
    # # --- 步骤 C: USM 锐化 (提升 UIQM 中的清晰度分量 UISM) ---
    # # 通过高斯模糊制造细节差异
    # gaussian = cv2.GaussianBlur(img_np, (0, 0), 2.0)
    # img_np = cv2.addWeighted(img_np, 1.5, gaussian, -0.5, 0)

    # 3. 转回 Tensor
    img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float() / 255.0
    return img_tensor.unsqueeze(0)
# def post_process_for_metrics(img_tensor):     #  这个是有问题的
#     """
#     输入:  [1, 3, H, W], torch tensor, range [0,1]
#     输出:  [1, 3, H, W], torch tensor, range [0,1]
#     """
#     img_np = img_tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
#     img_np = (img_np * 255.0).clip(0, 255).astype(np.uint8)
#
#     lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
#     l, a, b = cv2.split(lab)
#     clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
#     l = clahe.apply(l)
#     img_np = cv2.merge((l, a, b))
#     img_np = cv2.cvtColor(img_np, cv2.COLOR_LAB2RGB)
#
#     out = torch.from_numpy(img_np.transpose(2, 0, 1)).float() / 255.0
#     return out.unsqueeze(0).to(img_tensor.device)
