
import os
import random
import torch
from os.path import join
from typing import Optional, List
import torch.utils.data as data
import numpy as np
from os.path import join, isfile, isdir
from os import listdir
from PIL import Image, ImageOps
from random import randrange
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomCrop, ToTensor

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".png", ".jpg", ".bmp", ".JPG", ".jpeg"])

def load_img(filepath):
    img = Image.open(filepath).convert('RGB')
    return img

def load_dop(filepath):
    """
    读取 DoLP（DOP_gray），支持 8bit / 16bit 灰度 PNG
    返回：torch.FloatTensor [1,H,W]，范围 [0,1]
    """
    dop = Image.open(filepath)

    # 只有 RGB 才转灰度；16-bit (I;16/I;16B) 绝对不要 convert('L')
    if dop.mode in ("RGB", "RGBA"):
        dop = dop.convert("L")

    dop_np = np.array(dop)  # 这里会保留 uint16 或 uint8
    # print(dop_np.dtype, dop_np.min(), dop_np.max())
    maxv = dop_np.max()
    # 根据动态范围判断
    if maxv > 255.0:
        dop_np = dop_np / 65535.0
    else:
        dop_np = dop_np / 255.0

    return torch.from_numpy(dop_np).float().unsqueeze(0)  # [1,H,W]


def load_dop_rgb(filepath):
    """
    读取 3 通道 DoP 图像，支持 8bit / 16bit
    返回：torch.FloatTensor [3, H, W]，范围 [0, 1]
    """
    img = Image.open(filepath).convert('RGB')
    img_np = np.array(img)

    # 自动处理 16-bit 或 8-bit 的归一化
    maxv = img_np.max()
    if maxv > 255.0:
        img_np = img_np.astype(np.float32) / 65535.0
    else:
        img_np = img_np.astype(np.float32) / 255.0

    # 转为 [C, H, W]
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
    return img_tensor

def get_images(data_dir):
    image_files = []
    for dir_name in listdir(data_dir):
        sub_dir = join(data_dir, dir_name)
        if isdir(sub_dir):
            for file in listdir(sub_dir):
                file_path = join(sub_dir, file)
                if isfile(file_path) and is_image_file(file_path):
                    image_files.append(file_path)
    return image_files

def augment(img, hflip=True, vflip = True, rot=True):

    # horizontal flip OR rotate

    hflip = hflip and random.random() < 0.5
    vflip = vflip and random.random() < 0.5
    rot90 = rot and random.random() < 0.5
    #print(hflip)

    if hflip: img = torch.flip(img,[1])
    if vflip: img = torch.flip(img,[2])
    if rot90: img = torch.rot90(img, 1, dims=(1,2))
    return img




class DatasetFromFolder(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(DatasetFromFolder, self).__init__()
        self.data_dir = data_dir
        self.transform = transform

    def __getitem__(self, index):
        index = index
        data_filenames = [join(join(self.data_dir, str(index+1)), x) for x in listdir(join(self.data_dir, str(index+1))) if is_image_file(x)]
        num = len(data_filenames)
        index1 = random.randint(1,num)
        index2 = random.randint(1,num)
        while abs(index1 - index2) == 0:
            index2 = random.randint(1,num)

        im1 = load_img(data_filenames[index1-1])
        im2 = load_img(data_filenames[index2-1])

        _, file1 = os.path.split(data_filenames[index1-1])
        _, file2 = os.path.split(data_filenames[index2-1])

        seed = np.random.randint(123456789) # make a seed with numpy generator
        if self.transform:
            random.seed(seed) # apply this seed to img tranfsorms
            torch.manual_seed(seed) # needed for torchvision 0.7
            im1 = self.transform(im1)
            print(im1.shape)
            random.seed(seed)
            torch.manual_seed(seed)
            im2 = self.transform(im2)
        return im1, im2, file1, file2

    def __len__(self):
        return 324 # for custom datasets, please check the dataset size and modify this number

class Train_data(data.Dataset):
    def __init__(self, data_dir,dop_dir, transform=None):
        super(Train_data, self).__init__()
        self.transform = transform
        data_filenames = get_images(data_dir)
        self.data_filenames = data_filenames
        self.dop_files = [join(dop_dir, os.path.basename(x)) for x in self.rgb_files]
        #print(data_filenames)

    def __getitem__(self, index):
        index = index
        input = load_img(self.data_filenames[index])
        dop = load_dop(self.dop_files[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            input = self.transform(input)
            #print(input.shape)
            dop = dop
            input = augment(input)
            dop = augment(dop)
            input = torch.clamp(input, 0, 1)
        dop = dop.repeat(3, 1, 1)

        return input, dop,file

    def __len__(self):
        return len(self.data_filenames)

class DatasetFromFolderEval(data.Dataset):
    def __init__(self, data_dir, transform=None, crop_size=(256, 256), do_crop=False):
        super(DatasetFromFolderEval, self).__init__()
        data_filenames = [join(data_dir, x) for x in listdir(data_dir) if is_image_file(x)]
        data_filenames.sort()
        dop_filenames=[join(data_dir[:-2]+'DOP_gray', x) for x in listdir(data_dir) if is_image_file(x)]
        dop_filenames.sort()
        self.data_filenames = data_filenames
        self.dop_filenames = dop_filenames
        self.transform = transform
        self.crop_size = crop_size
        self.do_crop = do_crop

    def __getitem__(self, index):
        input_img = load_img(self.data_filenames[index])
        dop = load_dop(self.dop_filenames[index])

        _, file = os.path.split(self.data_filenames[index])

        if self.transform:
            input_img = self.transform(input_img)
            input_img = torch.clamp(input_img, 0, 1)

        if self.do_crop:
            crop_h, crop_w = self.crop_size
            _, img_h, img_w = input_img.shape

            # 尺寸不足时先等比例放大
            if img_h < crop_h or img_w < crop_w:
                scale = max(crop_h / img_h, crop_w / img_w)

                new_h = max(crop_h, int(round(img_h * scale)))
                new_w = max(crop_w, int(round(img_w * scale)))

                input_img = TF.resize(
                    input_img,
                    [new_h, new_w],
                    antialias=True
                )

                dop = TF.resize(
                    dop,
                    [new_h, new_w],
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    antialias=True
                )

            # 对 RGB 和 DoLP 进行同步随机裁剪
            i, j, h, w = RandomCrop.get_params(
                input_img,
                output_size=self.crop_size
            )

            input_img = TF.crop(input_img, i, j, h, w)
            dop = TF.crop(dop, i, j, h, w)

        return input_img, dop, file

    def __len__(self):
        return len(self.data_filenames)

class DatasetFromFolderTest(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(DatasetFromFolderTest, self).__init__()

        data_filenames = [
            join(data_dir, x)
            for x in listdir(data_dir)
            if is_image_file(x)
        ]

        data_filenames.sort()

        self.data_filenames = data_filenames
        self.transform = transform


    def __getitem__(self, index):

        input_img = load_img(self.data_filenames[index])

        _, file = os.path.split(self.data_filenames[index])


        if self.transform:
            input_img = self.transform(input_img)
            input_img = torch.clamp(input_img, 0, 1)


        return input_img, file


    def __len__(self):
        return len(self.data_filenames)