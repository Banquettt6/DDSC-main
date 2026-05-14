"""
Adapted for 3D LAHeart dataset, using 3D VNet and completely 3D-compatible tensor operations.
"""

import os
import sys
import time
import random
import shutil
import argparse
import logging
import numpy as np
from tqdm import tqdm
import warnings



warnings.filterwarnings("ignore", message=".*Using TorchIO images without a torchio.SubjectsLoader.*")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from torchvision import transforms
from skimage.measure import label

# --- 引入 LAHeart 的 Dataloader 和 3D 网络 ---
from networks.vnet import VNet
from dataloaders.la_heart import LAHeart, RandomCrop, RandomRotFlip, ToTensor
from test_util import test_all_case
from utils import ramps

# ==================================================================================
# 参数配置
# ==================================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='/home/xuxf/MISCode/DDSC-main/data/LA/data/2018LA_Seg_Training_Set/', help='Dataset Path')
parser.add_argument('--exp', type=str, default='DDSC_LAHeart', help='experiment_name')
parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to pre-train')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu (3D needs small batch)')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--afce_lr', type=float, default=1e-4, help='AFCE network learning rate')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=2, help='output channel of network (Bg + LA)')
parser.add_argument('--label_num', type=int, default=8, help='labeled data num for LAHeart')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--disagreement_weight', type=float, default=0.2, help='Weight for the disagreement loss') 
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')

args = parser.parse_args()

PATCH_SIZE = (112, 112, 80)
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

# ==================================================================================
# Step 1: 3D 自适应频率成分交换网络 (AFCE_Net3D)
# ==================================================================================
class AFCE_Net3D(nn.Module):
    """
    Adaptive Frequency Component Exchange Network. (3D Version)
    Takes the magnitude of two 3D frequency spectra and learns a mask for interpolation.
    """
    def __init__(self, in_channels=2, out_channels=1):
        super(AFCE_Net3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.conv3 = nn.Conv3d(64, 32, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(32)
        self.conv4 = nn.Conv3d(32, out_channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, mag_spec_cat):
        x = self.relu(self.bn1(self.conv1(mag_spec_cat)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        mask = self.sigmoid(x)
        return mask

def adaptive_frequency_exchange_3d(image_batch_1, image_batch_2, afce_net):
    # Perform 3D FFT over spatial dimensions (D, H, W) -> dim=(-3, -2, -1)
    fft1 = torch.fft.fftn(image_batch_1, dim=(-3, -2, -1))
    fft2 = torch.fft.fftn(image_batch_2, dim=(-3, -2, -1))
    
    fft1_shifted = torch.fft.fftshift(fft1, dim=(-3, -2, -1))
    fft2_shifted = torch.fft.fftshift(fft2, dim=(-3, -2, -1))

    mag1 = torch.abs(fft1_shifted)
    mag2 = torch.abs(fft2_shifted)
    mag_concat = torch.cat([mag1, mag2], dim=1)

    mask = afce_net(mag_concat)
    fft_mixed_shifted = mask * fft2_shifted + (1 - mask) * fft1_shifted

    fft_mixed = torch.fft.ifftshift(fft_mixed_shifted, dim=(-3, -2, -1))
    image_mixed = torch.fft.ifftn(fft_mixed, dim=(-3, -2, -1)).real

    return image_mixed

# ==================================================================================
# Step 2: JSD Disagreement Loss Function (Fully compatible with 3D/5D tensors)
# ==================================================================================
def jsd_loss(pred1_softmax, pred2_softmax, reduction='none'):
    pred1_softmax = torch.clamp(pred1_softmax, min=1e-7, max=1.0)
    pred2_softmax = torch.clamp(pred2_softmax, min=1e-7, max=1.0)
    
    mean_pred = 0.5 * (pred1_softmax + pred2_softmax)
    
    kl1 = F.kl_div(mean_pred.log(), pred1_softmax, reduction='none').sum(dim=1)
    kl2 = F.kl_div(mean_pred.log(), pred2_softmax, reduction='none').sum(dim=1)
    
    jsd = 0.5 * (kl1 + kl2)

    if reduction == 'mean': return jsd.mean()
    elif reduction == 'sum': return jsd.sum()
    else: return jsd

# ==================================================================================
# 3D 专属 Loss 及 Helper Functions
# ==================================================================================
def dice_loss_3d(score, target, ignore=None):
    """
    3D Dice Loss.
    score: (B, X, Y, Z) - usually softmax[:, 1, ...]
    target: (B, X, Y, Z) - boolean/float mask
    """
    target = target.float()
    smooth = 1e-5
    if ignore is not None:
        score = score * (1 - ignore)
        target = target * (1 - ignore)
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    return 1 - loss

def mix_loss_3d(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.long(), patch_l.long()
    output_soft = F.softmax(output, dim=1)
    
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
        
    patch_mask = 1 - mask
    
    # 针对类别 1 (左心房) 计算 Dice
    loss_dice = dice_loss_3d(output_soft[:, 1, ...]*mask, (img_l == 1).float()*mask) * image_weight
    loss_dice += dice_loss_3d(output_soft[:, 1, ...]*patch_mask, (patch_l == 1).float()*patch_mask) * patch_weight
    
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16) 
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)
    
    return loss_dice, loss_ce

def generate_mask_3d(img):
    batch_size, channel, img_x, img_y, img_z = img.shape
    loss_mask = torch.ones(batch_size, img_x, img_y, img_z).cuda()
    mask = torch.ones(img_x, img_y, img_z).cuda()
    patch_x, patch_y, patch_z = int(img_x*3/5), int(img_y*3/5), int(img_z*3/5)
    
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    d = np.random.randint(0, img_z - patch_z)
    
    mask[w:w+patch_x, h:h+patch_y, d:d+patch_z] = 0
    loss_mask[:, w:w+patch_x, h:h+patch_y, d:d+patch_z] = 0
    return mask.long(), loss_mask.long()

def get_current_consistency_weight(epoch: int) -> float:
    return 5 * args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_model_ema(model: nn.Module, ema_model: nn.Module, alpha: float) -> None:
    model_state = model.state_dict()
    model_ema_state = ema_model.state_dict()
    new_dict = {}
    for key in model_state:
        new_dict[key] = alpha * model_ema_state[key] + (1 - alpha) * model_state[key]
    ema_model.load_state_dict(new_dict)

# ==================================================================================
# Pre-training (3D)
# ==================================================================================
def pre_train(args, snapshot_path):
    base_lr = args.base_lr
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
     
    # 切换为 VNet
    model = VNet(n_channels=1, n_classes=args.num_classes, normalization="batchnorm", has_dropout=True).cuda()
    
    def worker_init_fn(worker_id): random.seed(args.seed + worker_id)

    # LAHeart 数据集
    trainset_l = LAHeart(base_dir=args.root_path, mode="train_l", num=80 - args.label_num,
                         transform=transforms.Compose([RandomRotFlip(), RandomCrop(PATCH_SIZE), ToTensor()]),
                         id_path=f"{args.root_path}/train_{args.label_num}_label.list")
    
    trainloader_l = DataLoader(trainset_l, batch_size=args.labeled_bs, pin_memory=True, 
                               num_workers=4, drop_last=True, worker_init_fn=worker_init_fn)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    ce_loss = nn.CrossEntropyLoss()
    
    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start pre_training using VNet (3D)")
    model.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader_l) + 1
    
    best_performance = -1.0

    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for i_batch, (img_x, mask_x) in enumerate(trainloader_l):
            img_x, mask_x = img_x.cuda(), mask_x.cuda()

            out = model(img_x)
            out_soft = torch.softmax(out, dim=1)
            
            # 计算交叉熵和 Dice 损失
            loss_ce = ce_loss(out, mask_x.long())
            loss_dice = dice_loss_3d(out_soft[:, 1, ...], mask_x == 1)
            loss = 0.5 * (loss_ce + loss_dice)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_num += 1
            writer.add_scalar('pretrain/total_loss', loss, iter_num)
            
            if iter_num % 50 == 0:
                logging.info('Pretrain Iter %d: loss: %f, dice_loss: %f, ce_loss: %f'%(iter_num, loss.item(), loss_dice.item(), loss_ce.item()))

            # 评估逻辑
            if iter_num > 0 and iter_num % 500 == 0:
                model.eval()
                with torch.no_grad():
                    with open(args.root_path + "/test.list", "r") as f:
                        image_list = [args.root_path + item.replace("\n", "") + "/mri_norm2.h5" for item in f.readlines()]
                    
                    dice, jc, hd, asd = test_all_case(model, image_list, num_classes=args.num_classes, patch_size=PATCH_SIZE, stride_xy=18, stride_z=4, save_result=False, test_save_path=None)
                
                performance = dice
                writer.add_scalar('pretrain/val_mean_dice', performance, iter_num)
                if performance >= best_performance:
                    best_performance = performance
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.exp))
                    torch.save({'net': model.state_dict(), 'opt': optimizer.state_dict()}, save_best_path)
                    logging.info('iteration %d : best mean_dice : %f' % (iter_num, performance))
                
                model.train()

            if iter_num >= max_iterations: break
        if iter_num >= max_iterations:
            iterator.close()
            break
    print("dataset size:", len(trainset_l))
    print("loader size:", len(trainloader_l))
    writer.close()


# ==================================================================================
# Self-training (3D)
# ==================================================================================
def self_train(args, pre_snapshot_path, snapshot_path):
    base_lr = args.base_lr
    max_iterations = args.max_iterations
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.exp))
    
    unlabeled_bs = args.batch_size - args.labeled_bs
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int(unlabeled_bs/2)
     
    model_1 = VNet(n_channels=1, n_classes=args.num_classes, normalization="batchnorm", has_dropout=True).cuda()
    model_2 = VNet(n_channels=1, n_classes=args.num_classes, normalization="batchnorm", has_dropout=True).cuda()
    ema_model = VNet(n_channels=1, n_classes=args.num_classes, normalization="batchnorm", has_dropout=True).cuda()
    afce_net = AFCE_Net3D(in_channels=2, out_channels=1).cuda()

    def worker_init_fn(worker_id): random.seed(args.seed + worker_id)

    trainset_l = LAHeart(base_dir=args.root_path, mode="train_l", num=80 - args.label_num,
                         transform=transforms.Compose([RandomRotFlip(), RandomCrop(PATCH_SIZE), ToTensor()]),
                         id_path=f"{args.root_path}/train_{args.label_num}_label.list")
    trainloader_l = DataLoader(trainset_l, batch_size=args.labeled_bs, pin_memory=True, 
                               num_workers=4, drop_last=True, worker_init_fn=worker_init_fn)

    trainset_u = LAHeart(base_dir=args.root_path, mode="train_u", num=80 - args.label_num,
                         transform=transforms.Compose([RandomRotFlip(), RandomCrop(PATCH_SIZE), ToTensor()]),
                         id_path=f"{args.root_path}/train_{args.label_num}_unlabel.list")
    trainloader_u = DataLoader(trainset_u, batch_size=unlabeled_bs, pin_memory=True, 
                               num_workers=4, drop_last=True, worker_init_fn=worker_init_fn)

    optimizer1 = optim.SGD(model_1.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer2 = optim.SGD(model_2.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer_afce = optim.Adam(afce_net.parameters(), lr=args.afce_lr)
    ce_loss = nn.CrossEntropyLoss()

    # Load Weights
    state = torch.load(pre_trained_model)
    model_1.load_state_dict(state['net'])
    model_2.load_state_dict(state['net'])
    ema_model.load_state_dict(state['net'])

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start self_training with VNet (3D)")

    model_1.train()
    model_2.train()
    ema_model.train()
    afce_net.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader_l) + 1
    best_performance1, best_performance2 = 0.0, 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    
    for _ in iterator:
        # 解包 LAHeart dataloader 输出
        for i_batch, ((img_x, mask_x), (img_u_w, img_u_s1, img_u_s2, _, _)) in enumerate(zip(trainloader_l, trainloader_u)):
            
            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w, img_u_s1 = img_u_w.cuda(), img_u_s1.cuda()

            # 1. 拆分 labeled (Weak)
            img_a, img_b = img_x[:labeled_sub_bs], img_x[labeled_sub_bs:args.labeled_bs]
            lab_a, lab_b = mask_x[:labeled_sub_bs], mask_x[labeled_sub_bs:args.labeled_bs]

            # 2. 补齐缺失的 Strong 分支（因为 LAHeart 有标签没有强增强，所以用弱增强平替）
            img_a_s, img_b_s = img_a, img_b
            lab_a_s, lab_b_s = lab_a, lab_b

            # 3. 拆分 unlabeled weak & strong
            uimg_a, uimg_b = img_u_w[:unlabeled_sub_bs], img_u_w[unlabeled_sub_bs:]
            uimg_a_s, uimg_b_s = img_u_s1[:unlabeled_sub_bs], img_u_s1[unlabeled_sub_bs:]

            with torch.no_grad():
                pre_a, pre_b = ema_model(uimg_a), ema_model(uimg_b)
                plab_a, plab_b = torch.argmax(pre_a.softmax(dim=1), dim=1), torch.argmax(pre_b.softmax(dim=1), dim=1)
                
                pre_a_s, pre_b_s = ema_model(uimg_a_s), ema_model(uimg_b_s)
                plab_a_s, plab_b_s = torch.argmax(pre_a_s.softmax(dim=1), dim=1), torch.argmax(pre_b_s.softmax(dim=1), dim=1)
                
                img_mask, loss_mask = generate_mask_3d(img_a)

            consistency_weight = get_current_consistency_weight(iter_num//150)

            # 数据混合 Mix
            net_input_unl_1 = uimg_a * img_mask + img_a * (1 - img_mask)
            net_input_l_1 = img_b * img_mask + uimg_b * (1 - img_mask)
            net_input_1 = torch.cat([net_input_unl_1, net_input_l_1], dim=0) 

            # 修复这里的变量调用，让它干净整洁地使用 img_a_s 和 img_b_s
            net_input_unl_2 = uimg_a_s * img_mask + img_a_s * (1 - img_mask)
            net_input_l_2 = img_b_s * img_mask + uimg_b_s * (1 - img_mask)
            net_input_2 = torch.cat([net_input_unl_2, net_input_l_2], dim=0)

            # --- Model1 Loss ---
            out_unl_1, out_l_1 = model_1(net_input_unl_1), model_1(net_input_l_1)
            out_1 = torch.cat([out_unl_1, out_l_1], dim=0)
            out_soft_1 = torch.softmax(out_1, dim=1)
            out_pseudo_1 = torch.argmax(out_soft_1.detach(), dim=1, keepdim=False) 
            
            unl_dice_1, unl_ce_1 = mix_loss_3d(out_unl_1, plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            l_dice_1, l_ce_1 = mix_loss_3d(out_l_1, lab_b, plab_b, loss_mask, u_weight=args.u_weight)
            loss_ce_1, loss_dice_1 = unl_ce_1 + l_ce_1, unl_dice_1 + l_dice_1

            # --- Model2 Loss ---
            out_unl_2, out_l_2 = model_2(net_input_unl_2), model_2(net_input_l_2)
            out_2 = torch.cat([out_unl_2, out_l_2], dim=0)
            out_soft_2 = torch.softmax(out_2, dim=1)
            out_pseudo_2 = torch.argmax(out_soft_2.detach(), dim=1, keepdim=False) 
            
            # 使用正确的 lab_a_s 和 lab_b_s
            unl_dice_2, unl_ce_2 = mix_loss_3d(out_unl_2, plab_a_s, lab_a_s, loss_mask, u_weight=args.u_weight, unlab=True)
            l_dice_2, l_ce_2 = mix_loss_3d(out_l_2, lab_b_s, plab_b_s, loss_mask, u_weight=args.u_weight)
            loss_ce_2, loss_dice_2 = unl_ce_2 + l_ce_2, unl_dice_2 + l_dice_2
            
            # ... (接下去的代码保持不变，直接从 Cross Pseudo Supervision 继续即可) ...

            # --- Cross Pseudo Supervision ---
            pseudo_supervision1 = dice_loss_3d(out_soft_1[:, 1, ...], out_pseudo_2 == 1)  
            pseudo_supervision2 = dice_loss_3d(out_soft_2[:, 1, ...], out_pseudo_1 == 1)  

            # --- Mixup 3D Shape = (B, 1, 1, 1, 1) ---
            mix_factors = torch.tensor(np.random.beta(0.1, 0.1, size=(labeled_sub_bs, 1, 1, 1, 1)), dtype=torch.float).cuda()
            batch_ux_mixed = uimg_a * (1.0 - mix_factors) + uimg_b * mix_factors
            input_volume_batch = torch.cat([img_x, batch_ux_mixed], dim=0)
            
            outputs = model_1(input_volume_batch)
            outputs_soft = torch.softmax(outputs, dim=1)
            with torch.no_grad():
                ema_output_ux0, ema_output_ux1 = torch.softmax(pre_a, dim=1), torch.softmax(pre_b, dim=1)
                batch_pred_mixed = ema_output_ux0 * (1.0 - mix_factors) + ema_output_ux1 * mix_factors
            
            loss_ce_mix = ce_loss(outputs[:args.labeled_bs], mask_x.long())
            loss_dice_mix = dice_loss_3d(outputs_soft[:args.labeled_bs, 1, ...], mask_x == 1)
            supervised_loss_mix = 0.5 * (loss_dice_mix + loss_ce_mix)
            consistency_loss = torch.mean((outputs_soft[args.labeled_bs:] - batch_pred_mixed) ** 2) * consistency_weight
            
            # --- Mixup Strong 3D ---
            mix_factors_s = torch.tensor(np.random.beta(0.1, 0.1, size=(labeled_sub_bs, 1, 1, 1, 1)), dtype=torch.float).cuda()
            batch_ux_mixed_s = uimg_a_s * (1.0 - mix_factors_s) + uimg_b_s * mix_factors_s
            input_volume_batch_s = torch.cat([img_x, batch_ux_mixed_s], dim=0)
            
            outputs_s = model_1(input_volume_batch_s)
            outputs_soft_s = torch.softmax(outputs_s, dim=1)
            with torch.no_grad():
                ema_output_ux0_s, ema_output_ux1_s = torch.softmax(pre_a_s, dim=1), torch.softmax(pre_b_s, dim=1)
                batch_pred_mixed_s = ema_output_ux0_s * (1.0 - mix_factors_s) + ema_output_ux1_s * mix_factors_s
            
            loss_ce_mix_s = ce_loss(outputs_s[:args.labeled_bs], mask_x.long())
            loss_dice_mix_s = dice_loss_3d(outputs_soft_s[:args.labeled_bs, 1, ...], mask_x == 1)
            supervised_loss_mix_s = 0.5 * (loss_dice_mix_s + loss_ce_mix_s)
            consistency_loss_s = torch.mean((outputs_soft_s[args.labeled_bs:] - batch_pred_mixed_s) ** 2) * consistency_weight
            
            # --- 3D AFCE ---
            image_patch_last_FFT_AFCE = adaptive_frequency_exchange_3d(net_input_1, net_input_2, afce_net)
            
            image_output_1_FFT = model_1(image_patch_last_FFT_AFCE)
            image_output_soft_1_FFT = torch.softmax(image_output_1_FFT, dim=1)
            pseudo_image_output_1_FFT = torch.argmax(image_output_soft_1_FFT.detach(), dim=1, keepdim=False)
            
            image_output_2_FFT = model_2(image_patch_last_FFT_AFCE)
            image_output_soft_2_FFT = torch.softmax(image_output_2_FFT, dim=1)
            pseudo_image_output_2_FFT = torch.argmax(image_output_soft_2_FFT.detach(), dim=1, keepdim=False)
            
            pseudo_supervision5 = dice_loss_3d(image_output_soft_1_FFT[:, 1, ...], pseudo_image_output_2_FFT == 1)
            pseudo_supervision6 = dice_loss_3d(image_output_soft_2_FFT[:, 1, ...], pseudo_image_output_1_FFT == 1)

            # ======================================================================
            # Uncertainty-Guided Disagreement Regularization (3D Compatible)
            # ======================================================================
            unlabeled_preds_m1 = model_1(img_u_w)
            unlabeled_preds_m2 = model_2(img_u_w)
            unlabeled_softmax_m1 = torch.softmax(unlabeled_preds_m1, dim=1)
            unlabeled_softmax_m2 = torch.softmax(unlabeled_preds_m2, dim=1)
            
            disagreement_map = jsd_loss(unlabeled_softmax_m1, unlabeled_softmax_m2)

            with torch.no_grad():
                ema_preds_unlabeled = ema_model(img_u_w)
                ema_softmax_unlabeled = torch.softmax(ema_preds_unlabeled, dim=1)
                uncertainty_map = -torch.sum(ema_softmax_unlabeled * torch.log(ema_softmax_unlabeled + 1e-10), dim=1)

            loss_disagreement = torch.mean(uncertainty_map.detach() * disagreement_map) * args.disagreement_weight
            
            # ======================================================================
            # Final Loss Calculation
            # ======================================================================
            loss_1 = (loss_dice_1 + loss_ce_1) / 2 + pseudo_supervision1 + pseudo_supervision5
            loss_2 = (loss_dice_2 + loss_ce_2) / 2 + pseudo_supervision2 + pseudo_supervision6
            
            loss = loss_1 + loss_2 + consistency_loss + supervised_loss_mix + \
                   consistency_loss_s + supervised_loss_mix_s + loss_disagreement

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer_afce.zero_grad()

            loss.backward()

            optimizer1.step()
            optimizer2.step()
            optimizer_afce.step()

            iter_num += 1
            update_model_ema(model_1, ema_model, 0.99)

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/disagreement_loss', loss_disagreement, iter_num)
            writer.add_scalar('info/model1_loss', loss_1, iter_num)
            writer.add_scalar('info/model2_loss', loss_2, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)     

            if iter_num % 50 == 0:
                logging.info('iter %d: loss: %f, model1_loss: %f, model2_loss: %f, disagreement: %f' % (iter_num, loss, loss_1, loss_2, loss_disagreement))

            # 3D 测试评估逻辑
            if iter_num > 0 and iter_num % 500 == 0:
                with open(args.root_path + "/test.list", "r") as f:
                    image_list = [args.root_path + item.replace("\n", "") + "/mri_norm2.h5" for item in f.readlines()]
                
                # Test Model 1
                model_1.eval()
                with torch.no_grad():
                    dice1, jc1, hd1, asd1 = test_all_case(model_1, image_list, num_classes=args.num_classes, patch_size=PATCH_SIZE, stride_xy=18, stride_z=4, save_result=False, test_save_path=None)
                
                performance1 = dice1
                writer.add_scalar('info/model1_val_mean_dice', performance1, iter_num)

                if performance1 > best_performance1:
                    best_performance1 = performance1
                    save_best_path = os.path.join(snapshot_path,'{}_best_model1.pth'.format(args.exp))
                    torch.save(model_1.state_dict(), save_best_path)
                    logging.info('iteration %d : model1_mean_dice : %f' % (iter_num, performance1))
                model_1.train()

                # Test Model 2
                model_2.eval()
                with torch.no_grad():
                    dice2, jc2, hd2, asd2 = test_all_case(model_2, image_list, num_classes=args.num_classes, patch_size=PATCH_SIZE, stride_xy=18, stride_z=4, save_result=False, test_save_path=None)
                
                performance2 = dice2
                writer.add_scalar('info/model2_val_mean_dice', performance2, iter_num)

                if performance2 > best_performance2:
                    best_performance2 = performance2
                    save_best_path = os.path.join(snapshot_path, '{}_best_model2.pth'.format(args.exp))
                    torch.save(model_2.state_dict(), save_best_path)
                    logging.info('iteration %d : model2_mean_dice : %f' % (iter_num, performance2))
                model_2.train()
                afce_net.train()

            if iter_num >= max_iterations: break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


def main():
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
 
    
    pre_snapshot_path = f"./Pre_model/vnet_laheart_label{args.label_num}"
    self_snapshot_path = f"./ddsc_LAHeart/LA_{args.exp}_label{args.label_num}"
    
    for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
        if not os.path.exists(snapshot_path):
            os.makedirs(snapshot_path)
    
    shutil.copy(__file__, self_snapshot_path)
    
    # #执行Pre_train
    logging.basicConfig(filename=pre_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info("================ START PRE-TRAINING (3D VNet) ================")
    logging.info(str(args))
    pre_train(args, pre_snapshot_path)

    # 执行 Self_train
    logging.basicConfig(filename=self_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info("================ START SELF-TRAINING (3D VNet) ================")
    logging.info(str(args))
    self_train(args, pre_snapshot_path, self_snapshot_path)
    
if __name__ == "__main__":
    main()