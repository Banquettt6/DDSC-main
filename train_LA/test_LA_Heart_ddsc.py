import os
import argparse
import h5py
import numpy as np
import torch
from tqdm import tqdm
from medpy import metric
import SimpleITK as sitk
import torch.nn.functional as F

from networks.vnet import VNet


parser = argparse.ArgumentParser()

parser.add_argument('--root_path', type=str,
                    default='/home/xuxf/MISCode/beta-FFT-main_new/data/LA/data/2018LA_Seg_Training_Set/',
                    help='dataset path')

parser.add_argument('--model_path', type=str,
                    default='/home/xuxf/MISCode/beta-FFT-main_new/train_LA/beta_FFT_LAHeart_models/LA_Beta_FFT_LAHeart_label4/Beta_FFT_LAHeart_best_model1.pth')

parser.add_argument('--save_result', type=bool,
                    default=True)

parser.add_argument('--save_path', type=str,
                    default='/home/xuxf/MISCode/beta-FFT-main_new/train_LA/predictions/prediction_label4_2')

parser.add_argument('--gpu', type=str,
                    default='0')

parser.add_argument('--num_classes', type=int,
                    default=2)

FLAGS = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu


# ===============================
# metric
# ===============================

def calculate_metric_percase(pred, gt):

    pred[pred > 0] = 1
    gt[gt > 0] = 1

    if pred.sum() == 0:
        dice = 0
        jc = 0
        hd95 = 0
        asd = 0
    else:
        dice = metric.binary.dc(pred, gt)
        jc = metric.binary.jc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        asd = metric.binary.asd(pred, gt)

    return dice, jc, hd95, asd


# ===============================
# save nii (已修改：同时保存 img, gt, pred)
# ===============================

def save_nii(image, gt, pred, save_path, case):

    # 1. 保存预测结果 pred_nii.gz
    pred_itk = sitk.GetImageFromArray(pred.astype(np.uint8))
    sitk.WriteImage(pred_itk, os.path.join(save_path, case + "_pred.nii.gz"))
    
    # 2. 保存真实标签 gt_nii.gz
    gt_itk = sitk.GetImageFromArray(gt.astype(np.uint8))
    sitk.WriteImage(gt_itk, os.path.join(save_path, case + "_gt.nii.gz"))
    
    # 3. 保存原始图像 img_nii.gz (图像通常包含连续的强度值，使用 float32)
    img_itk = sitk.GetImageFromArray(image.astype(np.float32))
    sitk.WriteImage(img_itk, os.path.join(save_path, case + "_img.nii.gz"))


# ===============================
# single volume inference
# ===============================

def test_single_volume(case, net):

    h5_path = os.path.join(FLAGS.root_path, case, "mri_norm2.h5")

    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"File not found: {h5_path}")

    h5f = h5py.File(h5_path, 'r')

    image = h5f['image'][:]
    label = h5f['label'][:]

    image = image.astype(np.float32)

    input_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).cuda()
    
    # ------------------ 新增：动态 Padding 逻辑 ------------------
    _, _, D, H, W = input_tensor.shape
    
    # 计算需要填充的大小，确保维度是 16 的倍数 (VNet 需要 2^4=16)
    pad_d = (16 - D % 16) % 16
    pad_h = (16 - H % 16) % 16
    pad_w = (16 - W % 16) % 16
    
    # F.pad 的填充格式是从最后一个维度往前推: (左, 右, 上, 下, 前, 后)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        input_tensor = F.pad(input_tensor, (0, pad_w, 0, pad_h, 0, pad_d))
    # -------------------------------------------------------------

    net.eval()

    with torch.no_grad():

        out = net(input_tensor, turnoff_drop=True)
        
        # ------------------ 新增：将输出裁剪回原始尺寸 ------------------
        out = out[:, :, :D, :H, :W]
        # ----------------------------------------------------------------

        out = torch.softmax(out, dim=1)

        prediction = torch.argmax(out, dim=1)

        prediction = prediction.cpu().numpy()[0]

    metric_res = calculate_metric_percase(prediction, label)

    # (已修改：将 image 和 label 也传给 save_nii 函数)
    if FLAGS.save_result:
        save_nii(image, label, prediction, FLAGS.save_path, case)

    return metric_res


# ===============================
# inference
# ===============================

def inference():

    if FLAGS.save_result:
        os.makedirs(FLAGS.save_path, exist_ok=True)

    with open(os.path.join(FLAGS.root_path, 'test.list'), 'r') as f:
        image_list = f.readlines()

    image_list = [item.replace('\n', '').split(".")[0] for item in image_list]

    print("test cases:", len(image_list))

    # ------------------------------
    # network
    # ------------------------------

    net = VNet(
        n_channels=1,
        n_classes=FLAGS.num_classes,
        normalization='batchnorm',
        has_dropout=True
    ).cuda()

    checkpoint = torch.load(FLAGS.model_path, map_location='cuda')

    if 'net' in checkpoint:
        net.load_state_dict(checkpoint['net'])
    else:
        net.load_state_dict(checkpoint)

    print("Loaded model:", FLAGS.model_path)

    # ------------------------------
    # metric
    # ------------------------------

    metric_total = np.zeros(4)

    for case in tqdm(image_list):

        metric_i = test_single_volume(case, net)

        metric_total += np.asarray(metric_i)

    metric_mean = metric_total / len(image_list)

    print("\n============================")
    print("Average Metric")
    print("============================")

    print("Dice:    {:.4f}".format(metric_mean[0]))
    print("Jaccard: {:.4f}".format(metric_mean[1]))
    print("HD95:    {:.4f}".format(metric_mean[2]))
    print("ASD:     {:.4f}".format(metric_mean[3]))

    return metric_mean


if __name__ == '__main__':

    inference()