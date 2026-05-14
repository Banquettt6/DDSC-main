"""
Medical Image Segmentation with FFT-based Semi-supervised Learning.

This module implements a semi-supervised learning approach for medical image segmentation
using Fast Fourier Transform (FFT) and consistency regularization techniques.
"""

# Standard library imports
import argparse
import logging
import os
import random
import shutil
import sys
from typing import Dict, List, Tuple, Optional

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from skimage.measure import label

# Local imports
# from utils.displacement import process_image_batches # 我们将用AFCE替换这个函数
from dataloaders.dataset import BaseDataSets, TwoStreamBatchSampler, WeakStrongAugment
from networks.net_factory import BCP_net
from utils import ramps, losses
from val_2D import test_single_volume
from torch.nn.modules.loss import CrossEntropyLoss

# Constants
DEFAULT_SEED = 1337
DEFAULT_BATCH_SIZE = 24
DEFAULT_LABELED_BS = 12
DEFAULT_BASE_LR = 0.01
DEFAULT_IMAGE_SIZE = [256, 256]
DEFAULT_NUM_CLASSES = 4


# ##################################################################################
# step 1: 自适应频率成分交换网络 (AFCE_Net)

class AFCE_Net(nn.Module):
    """
    Adaptive Frequency Component Exchange Network.
    Takes the magnitude of two frequency spectra and learns a mask for interpolation.
    """
    def __init__(self, in_channels=2, out_channels=1):
        super(AFCE_Net, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(32)
        self.conv4 = nn.Conv2d(32, out_channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, mag_spec_cat):
        x = self.relu(self.bn1(self.conv1(mag_spec_cat)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        mask = self.sigmoid(x)  
        return mask

def adaptive_frequency_exchange(image_batch_1, image_batch_2, afce_net):
    fft1 = torch.fft.fft2(image_batch_1, dim=(-2, -1))
    fft2 = torch.fft.fft2(image_batch_2, dim=(-2, -1))
    fft1_shifted = torch.fft.fftshift(fft1, dim=(-2, -1))
    fft2_shifted = torch.fft.fftshift(fft2, dim=(-2, -1))

    mag1 = torch.abs(fft1_shifted)
    mag2 = torch.abs(fft2_shifted)
    mag_concat = torch.cat([mag1, mag2], dim=1)

    mask = afce_net(mag_concat)
    fft_mixed_shifted = mask * fft2_shifted + (1 - mask) * fft1_shifted

    fft_mixed = torch.fft.ifftshift(fft_mixed_shifted, dim=(-2, -1))
    image_mixed = torch.fft.ifft2(fft_mixed, dim=(-2, -1)).real

    return image_mixed

# ##################################################################################
# step 2: JSD Disagreement Loss Function
# ##################################################################################
def jsd_loss(pred1_softmax, pred2_softmax, reduction='none'):
    """
    Calculates the Jensen-Shannon Divergence loss between two softmax predictions.
    Args:
        pred1_softmax (torch.Tensor): Softmax output of model 1. Shape [B, C, H, W]
        pred2_softmax (torch.Tensor): Softmax output of model 2. Shape [B, C, H, W]
        reduction (str): 'none', 'mean', 'sum'.
    Returns:
        torch.Tensor: The JSD loss.
    """
    # Clamp predictions to avoid log(0)
    pred1_softmax = torch.clamp(pred1_softmax, min=1e-7, max=1.0)
    pred2_softmax = torch.clamp(pred2_softmax, min=1e-7, max=1.0)
    
    mean_pred = 0.5 * (pred1_softmax + pred2_softmax)
    
    kl1 = F.kl_div(mean_pred.log(), pred1_softmax, reduction='none').sum(dim=1)
    kl2 = F.kl_div(mean_pred.log(), pred2_softmax, reduction='none').sum(dim=1)
    
    jsd = 0.5 * (kl1 + kl2)

    if reduction == 'mean':
        return jsd.mean()
    elif reduction == 'sum':
        return jsd.sum()
    else:
        return jsd # Shape: [B, H, W]


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='BCP', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--afce_lr', type=float,  default=1e-4, help='AFCE network learning rate')
parser.add_argument('--image_size', type=list,  default=[256, 256], help='patch size of network input')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--num_classes', type=int,  default=4, help='output channel of network')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=12, help='labeled_batch_size per gpu')
parser.add_argument('--labelnum', type=int, default=7, help='labeled data')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# costs
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--disagreement_weight', type=float, default=0.2, help='Weight for the disagreement loss') 
parser.add_argument('--magnitude', type=float,  default='6.0', help='magnitude')
parser.add_argument('--s_param', type=int,  default=6, help='multinum of random masks')
# patch size
parser.add_argument('--patch_size', type=int, default=64, help='patch_size')
parser.add_argument('--h_size', type=int, default=4, help='h_size')
parser.add_argument('--w_size', type=int, default=4, help='w_size')
# top num
parser.add_argument('--top_num', type=int, default=4, help='top_num')
args = parser.parse_args()
dice_loss = losses.DiceLoss(n_classes=4)
ce_loss = CrossEntropyLoss()
# Initialize loss functions
dice_loss = losses.DiceLoss(n_classes=DEFAULT_NUM_CLASSES)
ce_loss = nn.CrossEntropyLoss()

# ... (All helper functions like load_net, save_net_opt, etc. remain unchanged) ...
def load_net(net: nn.Module, path: str) -> None:
    """Load model weights from a checkpoint file.
    
    Args:
        net: Neural network model
        path: Path to the checkpoint file
    """
    state = torch.load(str(path))
    net.load_state_dict(state['net'])

def load_net_opt(net: nn.Module, optimizer: optim.Optimizer, path: str) -> None:
    """Load model weights and optimizer state from a checkpoint file.
    
    Args:
        net: Neural network model
        optimizer: Optimizer instance
        path: Path to the checkpoint file
    """
    state = torch.load(str(path))
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['opt'])

def save_net_opt(net: nn.Module, optimizer: optim.Optimizer, path: str) -> None:
    """Save model weights and optimizer state to a checkpoint file.
    
    Args:
        net: Neural network model
        optimizer: Optimizer instance
        path: Path to save the checkpoint file
    """
    state = {
        'net': net.state_dict(),
        'opt': optimizer.state_dict(),
    }
    torch.save(state, str(path))

def get_ACDC_LargestCC(segmentation: torch.Tensor) -> torch.Tensor:
    """Get the largest connected component for each class in ACDC segmentation.
    
    Args:
        segmentation: Segmentation tensor of shape [B, H, W]
        
    Returns:
        torch.Tensor: Tensor containing largest connected components
    """
    class_list = []
    for i in range(1, 4):
        temp_prob = segmentation == i * torch.ones_like(segmentation)
        temp_prob = temp_prob.detach().cpu().numpy()
        labels = label(temp_prob)
        assert(labels.max() != 0)  # assume at least 1 CC
        largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
        class_list.append(largestCC * i)
    acdc_largestCC = class_list[0] + class_list[1] + class_list[2]
    return torch.from_numpy(acdc_largestCC).cuda()

def get_ACDC_2DLargestCC(segmentation: torch.Tensor) -> torch.Tensor:
    """Get the largest connected component for each class in 2D ACDC segmentation.
    
    Args:
        segmentation: Segmentation tensor of shape [B, H, W]
        
    Returns:
        torch.Tensor: Tensor containing largest connected components
    """
    batch_list = []
    N = segmentation.shape[0]
    for i in range(0, N):
        class_list = []
        for c in range(1, 4):
            temp_seg = segmentation[i]
            temp_prob = torch.zeros_like(temp_seg)
            temp_prob[temp_seg == c] = 1
            temp_prob = temp_prob.detach().cpu().numpy()
            labels = label(temp_prob)          
            if labels.max() != 0:
                largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
                class_list.append(largestCC * c)
            else:
                class_list.append(temp_prob)
        
        n_batch = class_list[0] + class_list[1] + class_list[2]
        batch_list.append(n_batch)

    return torch.Tensor(batch_list).cuda()
    

def get_ACDC_masks(output: torch.Tensor, nms: int = 0) -> torch.Tensor:
    """Get segmentation masks from model output.
    
    Args:
        output: Model output tensor
        nms: Whether to apply non-maximum suppression
        
    Returns:
        torch.Tensor: Segmentation masks
    """
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = get_ACDC_2DLargestCC(probs)      
    return probs

def get_current_consistency_weight(epoch: int) -> float:
    """Calculate consistency weight using sigmoid ramp-up.
    
    Args:
        epoch: Current epoch number
        
    Returns:
        float: Consistency weight
    """
    return 5 * args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_model_ema(model: nn.Module, ema_model: nn.Module, alpha: float) -> None:
    """Update EMA model weights.
    
    Args:
        model: Current model
        ema_model: EMA model
        alpha: EMA decay rate
    """
    model_state = model.state_dict()
    model_ema_state = ema_model.state_dict()
    new_dict = {}
    for key in model_state:
        new_dict[key] = alpha * model_ema_state[key] + (1 - alpha) * model_state[key]
    ema_model.load_state_dict(new_dict)

def generate_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_x, patch_y = int(img_x*3/5), int(img_y*3/5)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    mask[w:w+patch_x, h:h+patch_y] = 0
    loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def random_mask(img, shrink_param=3):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    x_split, y_split = int(img_x / shrink_param), int(img_y / shrink_param)
    patch_x, patch_y = int(img_x*2/(3*shrink_param)), int(img_y*2/(3*shrink_param))
    mask = torch.ones(img_x, img_y).cuda()
    for x_s in range(shrink_param):
        for y_s in range(shrink_param):
            w = np.random.randint(x_s*x_split, (x_s+1)*x_split-patch_x)
            h = np.random.randint(y_s*y_split, (y_s+1)*y_split-patch_y)
            mask[w:w+patch_x, h:h+patch_y] = 0
            loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def contact_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_y = int(img_y *4/9)
    h = np.random.randint(0, img_y-patch_y)
    mask[h:h+patch_y, :] = 0
    loss_mask[:, h:h+patch_y, :] = 0
    return mask.long(), loss_mask.long()


def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
    patch_mask = 1 - mask
    loss_dice = dice_loss(output_soft, img_l.unsqueeze(1), mask.unsqueeze(1)) * image_weight
    loss_dice += dice_loss(output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1)) * patch_weight
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16) 
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)  # loss = loss_ce
    return loss_dice, loss_ce

def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"1": 32, "3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "70": 1312}
    elif "Prostate":
        ref_dict = {"2": 27, "4": 53, "8": 120,
                    "12": 179, "16": 256, "21": 312, "42": 623}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]


def pre_train(args, snapshot_path):
    # ... (pre_train function remains unchanged) ...
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     
    model = BCP_net(in_chns=1, class_num=num_classes)
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([WeakStrongAugment(args.image_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start pre_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    best_hd = 100
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]
            img_mask, loss_mask = generate_mask(img_a)
            gt_mixl = lab_a * img_mask + lab_b * (1 - img_mask)

            #-- original
            net_input = img_a * img_mask + img_b * (1 - img_mask)
            out_mixl = model(net_input)
            loss_dice, loss_ce = mix_loss(out_mixl, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)

            loss = (loss_dice + loss_ce) / 2            

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_num += 1

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)     

            logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f'%(iter_num, loss, loss_dice, loss_ce))
                
            if iter_num % 20 == 0:
                image = net_input[1, 0:1, :, :]
                writer.add_image('pre_train/Mixed_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_mixl, dim=1), dim=1, keepdim=True)
                writer.add_image('pre_train/Mixed_Prediction', outputs[1, ...] * 50, iter_num)
                labs = gt_mixl[1, ...].unsqueeze(0) * 50
                writer.add_image('pre_train/Mixed_GroundTruth', labs, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best_path)

                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


def self_train(args, pre_snapshot_path, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.max_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     
    model_1 = BCP_net(in_chns=1, class_num=num_classes)
    model_2 = BCP_net(in_chns=1, class_num=num_classes)
    ema_model = BCP_net(in_chns=1, class_num=num_classes, ema=True)
    
    # step 3
    afce_net = AFCE_Net(in_channels=2, out_channels=1).cuda()


    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([WeakStrongAugment(args.image_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    db_test = BaseDataSets(base_dir=args.root_path, split="test")
    
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path,args.labelnum)
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=16, pin_memory=True, worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)

    optimizer1 = optim.SGD(model_1.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer2 = optim.SGD(model_2.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer_afce = optim.Adam(afce_net.parameters(), lr=args.afce_lr)


    load_net(ema_model, pre_trained_model)
    load_net_opt(model_1, optimizer1, pre_trained_model)
    load_net_opt(model_2, optimizer2, pre_trained_model)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start self_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model_1.train()
    model_2.train()
    ema_model.train()
    afce_net.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance1 = 0.0
    best_performance2 = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            volume_batch_strong, label_batch_strong = sampled_batch['image_strong'], sampled_batch['label_strong']
            volume_batch_strong, label_batch_strong = volume_batch_strong.cuda(), label_batch_strong.cuda()
            
            # Prepare batches
            labeled_volume_batch = volume_batch[:args.labeled_bs]
            labeled_volume_batch_s = volume_batch_strong[:args.labeled_bs]

            unlabeled_volume_batch = volume_batch[args.labeled_bs:] # Full unlabeled batch (weak)
            unlabeled_volume_batch_s = volume_batch_strong[args.labeled_bs:] # Full unlabeled batch (strong)

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            uimg_a, uimg_b = volume_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch[args.labeled_bs + unlabeled_sub_bs:]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]

            img_a_s, img_b_s = volume_batch_strong[:labeled_sub_bs], volume_batch_strong[labeled_sub_bs:args.labeled_bs]
            uimg_a_s, uimg_b_s = volume_batch_strong[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch_strong[args.labeled_bs + unlabeled_sub_bs:]
            lab_a_s, lab_b_s = label_batch_strong[:labeled_sub_bs], label_batch_strong[labeled_sub_bs:args.labeled_bs]

            with torch.no_grad():
                pre_a = ema_model(uimg_a)
                pre_b = ema_model(uimg_b)
                plab_a = get_ACDC_masks(pre_a, nms=1)
                plab_b = get_ACDC_masks(pre_b, nms=1)
                pre_a_s = ema_model(uimg_a_s)
                pre_b_s = ema_model(uimg_b_s)
                plab_a_s = get_ACDC_masks(pre_a_s, nms=1)
                plab_b_s = get_ACDC_masks(pre_b_s, nms=1)
                img_mask, loss_mask = generate_mask(img_a)

            consistency_weight = get_current_consistency_weight(iter_num//150)

            net_input_unl_1 = uimg_a * img_mask + img_a * (1 - img_mask)
            net_input_l_1 = img_b * img_mask + uimg_b * (1 - img_mask)
            net_input_1 = torch.cat([net_input_unl_1, net_input_l_1], dim=0) 

            net_input_unl_2 = uimg_a_s * img_mask + img_a_s * (1 - img_mask)
            net_input_l_2 = img_b_s * img_mask + uimg_b_s * (1 - img_mask)
            net_input_2 = torch.cat([net_input_unl_2, net_input_l_2], dim=0)

            # Model1 Loss
            out_unl_1 = model_1(net_input_unl_1)
            out_l_1 = model_1(net_input_l_1)
            out_1 = torch.cat([out_unl_1, out_l_1], dim=0)
            out_soft_1 = torch.softmax(out_1, dim=1)
            out_pseudo_1 = torch.argmax(out_soft_1.detach(), dim=1, keepdim=False) 
            unl_dice_1, unl_ce_1 = mix_loss(out_unl_1, plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            l_dice_1, l_ce_1 = mix_loss(out_l_1, lab_b, plab_b, loss_mask, u_weight=args.u_weight)
            loss_ce_1 = unl_ce_1 + l_ce_1
            loss_dice_1 = unl_dice_1 + l_dice_1

            # Model2 Loss
            out_unl_2 = model_2(net_input_unl_2)
            out_l_2 = model_2(net_input_l_2)
            out_2 = torch.cat([out_unl_2, out_l_2], dim=0)
            out_soft_2 = torch.softmax(out_2, dim=1)
            out_pseudo_2 = torch.argmax(out_soft_2.detach(), dim=1, keepdim=False) 
            unl_dice_2, unl_ce_2 = mix_loss(out_unl_2, plab_a_s, lab_a_s, loss_mask, u_weight=args.u_weight, unlab=True)
            l_dice_2, l_ce_2 = mix_loss(out_l_2, lab_b_s, plab_b_s, loss_mask, u_weight=args.u_weight)
            loss_ce_2 = unl_ce_2 + l_ce_2
            loss_dice_2 = unl_dice_2 + l_dice_2

            # Cross Pseudo Supervision
            pseudo_supervision1 = dice_loss(out_soft_1, out_pseudo_2.unsqueeze(1))  
            pseudo_supervision2 = dice_loss(out_soft_2, out_pseudo_1.unsqueeze(1))  

            # ... (Original LICR / Diff-1 and Diff-2 sections remain unchanged) ...
            mix_factors = np.random.beta(0.1, 0.1, size=(args.labeled_bs//2, 1, 1, 1))
            mix_factors = torch.tensor(mix_factors, dtype=torch.float).cuda()
            batch_ux_mixed = uimg_a * (1.0 - mix_factors) + uimg_b * mix_factors
            input_volume_batch = torch.cat([labeled_volume_batch, batch_ux_mixed], dim=0)
            outputs = model_1(input_volume_batch)
            outputs_soft = torch.softmax(outputs, dim=1)
            with torch.no_grad():
                ema_output_ux0 = torch.softmax(pre_a, dim=1)
                ema_output_ux1 = torch.softmax(pre_b, dim=1)
                batch_pred_mixed = ema_output_ux0 * (1.0 - mix_factors) + ema_output_ux1 * mix_factors
            loss_ce_mix = ce_loss(outputs[:args.labeled_bs], label_batch[:args.labeled_bs][:].long())
            loss_dice_mix = dice_loss(outputs_soft[:args.labeled_bs], label_batch[:args.labeled_bs].unsqueeze(1))
            supervised_loss_mix = 0.5 * (loss_dice_mix + loss_ce_mix)
            consistency_loss = torch.mean((outputs_soft[args.labeled_bs:] - batch_pred_mixed) ** 2) * consistency_weight
            
            mix_factors_s = np.random.beta(0.1, 0.1, size=(args.labeled_bs//2, 1, 1, 1))
            mix_factors_s = torch.tensor(mix_factors_s, dtype=torch.float).cuda()
            batch_ux_mixed_s = uimg_a_s * (1.0 - mix_factors_s) + uimg_b_s * mix_factors_s
            input_volume_batch_s = torch.cat([labeled_volume_batch_s, batch_ux_mixed_s], dim=0)
            outputs_s = model_1(input_volume_batch_s)
            outputs_soft_s = torch.softmax(outputs_s, dim=1)
            with torch.no_grad():
                ema_output_ux0_s = torch.softmax(pre_a_s, dim=1)
                ema_output_ux1_s = torch.softmax(pre_b_s, dim=1)
                batch_pred_mixed_s = ema_output_ux0_s * (1.0 - mix_factors_s) + ema_output_ux1_s * mix_factors_s
            loss_ce_mix_s = ce_loss(outputs_s[:args.labeled_bs], label_batch_strong[:args.labeled_bs][:].long())
            loss_dice_mix_s = dice_loss(outputs_soft_s[:args.labeled_bs], label_batch_strong[:args.labeled_bs].unsqueeze(1))
            supervised_loss_mix_s = 0.5 * (loss_dice_mix_s + loss_ce_mix_s)
            consistency_loss_s = torch.mean((outputs_soft_s[args.labeled_bs:] - batch_pred_mixed_s) ** 2) * consistency_weight
            
            
            #  AFCE
            image_patch_last_FFT_AFCE = adaptive_frequency_exchange(net_input_1, net_input_2, afce_net)
            image_output_1_FFT = model_1(image_patch_last_FFT_AFCE)
            image_output_soft_1_FFT = torch.softmax(image_output_1_FFT, dim=1)
            pseudo_image_output_1_FFT = torch.argmax(image_output_soft_1_FFT.detach(), dim=1, keepdim=False)
            image_output_2_FFT = model_2(image_patch_last_FFT_AFCE)
            image_output_soft_2_FFT = torch.softmax(image_output_2_FFT, dim=1)
            pseudo_image_output_2_FFT = torch.argmax(image_output_soft_2_FFT.detach(), dim=1, keepdim=False)
            pseudo_supervision5 = dice_loss(image_output_soft_1_FFT, pseudo_image_output_2_FFT.unsqueeze(1))
            pseudo_supervision6 = dice_loss(image_output_soft_2_FFT, pseudo_image_output_1_FFT.unsqueeze(1))

            # ######################################################################
            # Uncertainty-Guided Disagreement Regularization
            # ######################################################################
            
            # 1. Get student predictions on the same unlabeled, weakly-augmented data
            unlabeled_preds_m1 = model_1(unlabeled_volume_batch)
            unlabeled_preds_m2 = model_2(unlabeled_volume_batch)
            
            unlabeled_softmax_m1 = torch.softmax(unlabeled_preds_m1, dim=1)
            unlabeled_softmax_m2 = torch.softmax(unlabeled_preds_m2, dim=1)
            
            # 2. Calculate pixel-wise disagreement (JSD) between students
            disagreement_map = jsd_loss(unlabeled_softmax_m1, unlabeled_softmax_m2) # Shape: [B_unlabeled, H, W]

            # 3. Get teacher's uncertainty map (entropy) on the same data
            with torch.no_grad():
                ema_preds_unlabeled = ema_model(unlabeled_volume_batch)
                ema_softmax_unlabeled = torch.softmax(ema_preds_unlabeled, dim=1)
                # Entropy: - sum(p * log(p))
                uncertainty_map = -torch.sum(ema_softmax_unlabeled * torch.log(ema_softmax_unlabeled + 1e-10), dim=1)

            # 4. Calculate the final disagreement loss, weighted by uncertainty
            # We detach the uncertainty map so that we only use its value as a weight
            # and don't backpropagate through the teacher model for this loss.
            loss_disagreement = torch.mean(uncertainty_map.detach() * disagreement_map) * args.disagreement_weight
            
            # ######################################################################
            # Final Loss Calculation
            # ######################################################################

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
            writer.add_scalar('info/disagreement_loss', loss_disagreement, iter_num) # Add to tensorboard
            writer.add_scalar('info/model1_loss', loss_1, iter_num)
            writer.add_scalar('info/model2_loss', loss_2, iter_num)
            # ... (rest of the writer logs are the same) ...
            writer.add_scalar('info/model1/mix_dice', loss_dice_1, iter_num)
            writer.add_scalar('info/model1/mix_ce', loss_ce_1, iter_num)
            writer.add_scalar('info/model2/mix_dice', loss_dice_2, iter_num)
            writer.add_scalar('info/model2/mix_ce', loss_ce_2, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)     

            logging.info('iteration %d: loss: %f, model1_loss: %f, model2_loss: %f, disagreement: %f' % (iter_num, loss, loss_1, loss_2, loss_disagreement))

            if iter_num > 0 and iter_num % 200 == 0:
                # ... (Evaluation loop remains exactly the same) ...
                model_1.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model_1, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/model1_val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/model1_val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)
                performance1 = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/model1_val_mean_dice', performance1, iter_num)

                metric_list = 0.0
                for _, sampled_batch in enumerate(testloader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model_1, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_test)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/model1_test_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/model1_test_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)
                performance1_test = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/model1_test_mean_dice', performance1_test, iter_num)

                if performance1 > best_performance1:
                    best_performance1 = performance1
                    
                    # 1. 始终保存当前最佳模型 (覆盖写)
                    save_best_path = os.path.join(snapshot_path,'{}_best_model1.pth'.format(args.model))
                    torch.save(model_1.state_dict(), save_best_path)

                    # 2. 只有当 iteration > 10000 时，才保存带有 iteration 的文件
                    if iter_num > 10000:
                        save_mode_path = os.path.join(snapshot_path, 'model1_iter_{}_dice_{}.pth'.format(iter_num, round(best_performance1, 4)))
                        torch.save(model_1.state_dict(), save_mode_path)


                logging.info('iteration %d : model1_mean_dice : %f' % (iter_num, performance1))
                logging.info('iteration %d : model1_mean_dice_test : %f' % (iter_num, performance1_test))
                model_1.train()

                model_2.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model_2, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/model2_val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/model2_val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)
                performance2 = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/model2_val_mean_dice', performance2, iter_num)

                metric_list = 0.0
                for _, sampled_batch in enumerate(testloader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model_2, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_test)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/model2_test_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/model2_test_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)
                performance2_test = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/model2_test_mean_dice', performance2_test, iter_num)

                if performance2 > best_performance2:
                    best_performance2 = performance2
                    
                    # 1. 始终保存当前最佳模型 (覆盖写)
                    save_best_path = os.path.join(snapshot_path, '{}_best_model2.pth'.format(args.model))
                    torch.save(model_2.state_dict(), save_best_path)

                    # 2. 只有当 iteration > 10000 时，才保存带有 iteration 的文件
                    if iter_num > 10000:
                        save_mode_path = os.path.join(snapshot_path, 'model2_iter_{}_dice_{}.pth'.format(iter_num, round(best_performance2, 4)))
                        torch.save(model_2.state_dict(), save_mode_path)


                logging.info('iteration %d : model2_mean_dice : %f' % (iter_num, performance2))
                logging.info('iteration %d : model2_mean_dice_test : %f' % (iter_num, performance2_test))
                model_2.train()
                afce_net.train()


            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


if __name__ == "__main__":
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    # -- path to save models
 
    pre_snapshot_path = "./Pre_model/label7"
    # Update snapshot path to reflect both innovations
    self_snapshot_path = "./ddsc_label7/ACDC_{}_{}_labeled/label7_ddsc".format(args.exp, args.labelnum) 
     
    for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
        if not os.path.exists(snapshot_path):
            os.makedirs(snapshot_path)
    
    shutil.copy(__file__, self_snapshot_path)
    
    # Pre_train is usually done once, so it's good practice to keep it commented out for subsequent runs
    # logging.basicConfig(filename=pre_snapshot_path+"/log.txt", level=logging.INFO, 
    #                    format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # logging.info(str(args))
    # pre_train(args, pre_snapshot_path)

    # Self_train
    logging.basicConfig(filename=self_snapshot_path+"/log.txt", level=logging.INFO, 
                       format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    self_train(args, pre_snapshot_path, self_snapshot_path) 