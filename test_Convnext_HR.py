import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
np.seterr(divide='ignore',invalid='ignore')
from network.ours_ding import NestedUNet
from tqdm import tqdm
from tensorboardX import SummaryWriter
import torch
from torch.nn import functional as F
import torch.nn as nn
from utils.load_tdata import TrainData,Finetune_TrainData
from torch.utils.data import DataLoader
from IMD_dataloader import eval_dataset_loader_init
from utils.utils import findLastCheckpoint, save_image, adjust_learning_rate
from utils.config import get_pscc_args
from utils.utils1 import viz_log
from utils.load_vdata import TestData
from sklearn import metrics
import torchvision.transforms.functional as FF
torch.autograd.set_detect_anomaly(False)


_USE_CUDA = torch.cuda.is_available()
device_ids = [Id for Id in range(torch.cuda.device_count())] if _USE_CUDA else []
device = torch.device('cuda:0' if _USE_CUDA else 'cpu')

# 以下三个由 __main__ 解析命令行后覆盖（默认值 = 原脚本行为）
VAL_LIST = [0]            # 0=columbia 1=coverage 2=casia 3=NIST16 4=DSO
CKPT_DIR = './checkpoint/Convnext_checkpoint'
CKPT_NAME = 'Convnext'
SKIP_VIZ = False


def load_network_weight(net, checkpoint_dir, name):
    weight_path = '{}/{}.pth'.format(checkpoint_dir, name)
    net_state_dict = torch.load(weight_path, map_location=device)
    # 原权重是 DataParallel 存下来的（键带 module. 前缀），非 DataParallel 模型要先脱前缀
    if not isinstance(net, nn.DataParallel):
        net_state_dict = {(k[len('module.'):] if k.startswith('module.') else k): v
                          for k, v in net_state_dict.items()}
    net.load_state_dict(net_state_dict)
    print('{} weight-loading succeeds'.format(name))


def Inference_loc(
                args,LOSS_MAP=None,
                iter_num=None, 
                save_tag=False, 
                localization=True
                ):
    '''
        the inference pipeline for the pre-trained model.
        the image-level detection will dump to the csv file.
        the pixel-level localization will be saved as in the npy file.
    '''
        # define backbone
    FENet_name = 'Convnext'
    FENet = NestedUNet()
    # FENet = convnext_tiny()

    FENet_dir = CKPT_DIR
    # load FENet weight
    FENet = FENet.to(device)
    if device_ids:
        FENet = nn.DataParallel(FENet, device_ids=device_ids)
    load_network_weight(FENet, FENet_dir, CKPT_NAME)
    # print(FENet)
    # exit()

    seg_correct, seg_total, cls_correct, cls_total = [0] * 4
    val_list = VAL_LIST
    for val_tag in val_list:

        val_data_loader, data_label = eval_dataset_loader_init(args, val_tag)
        print(f"working on the dataset: {data_label}.")
        F1_lst, auc_lst = [], []
        F1_cls, auc_cls= [], []
   
        pred_soft_ncls = []
        ncls = []
        with torch.no_grad():
            FENet.eval()
            for step, val_data in enumerate(tqdm(val_data_loader)):
                image, mask, cls, image_names, mask_name = val_data
                image, mask = image.to(device), mask.to(device)
                mask = torch.squeeze(mask, axis=1)
                cls[cls != 0] = 1
                cls = cls.to(device)

                # model
                try:
                    feat = FENet(image)
                    pred_mask = feat

                except:
                    print(f"does not work on the ", image_names)
                    continue
                if pred_mask.shape != mask.shape:
                    pred_mask = F.interpolate(pred_mask, size=(mask.size(1), mask.size(2)), mode='bilinear', align_corners=True)

                binary_mask1 = torch.zeros_like(pred_mask)
                binary_mask1[pred_mask > 0.5] = 1
                binary_mask1[pred_mask <= 0.5] = 0
                

                seg_correct += (binary_mask1 == mask).sum().item()
                seg_total += int(torch.ones_like(mask).sum().item())


                if args.loss_type == 'dm':
                    loss_map, loss_manip, loss_nat = LOSS_MAP(binary_mask1, mask)
                    pred_mask = LOSS_MAP.dis_curBatch.squeeze(dim=1)
                    pred_mask_score = LOSS_MAP.dist.squeeze(dim=1)
                elif args.loss_type == 'ce':
                    pred_mask_score = binary_mask1
                    pred_mask = torch.zeros_like(binary_mask1)
                    pred_mask[binary_mask1 > 0.5] = 1
                    pred_mask[binary_mask1 <= 0.5] = 0
                image_name = os.path.basename(image_names[0])
                image_name = image_name.split('.')[0]
                save_image(pred_mask, image_name, data_label)
                if not SKIP_VIZ:
                    viz_log(args, mask, pred_mask, image, iter_num, f"{step}_{image_name}", mode='eval/'+data_label)

                mask = torch.unsqueeze(mask, axis=1)
                for img_idx, cur_img_name in enumerate(image_names):

                    mask_ = torch.unsqueeze(mask[img_idx,0], 0)
                    pred_mask_ = torch.unsqueeze(pred_mask[img_idx], 0)
                    pred_mask_score_ = torch.unsqueeze(pred_mask_score[img_idx], 0)

                    mask_ = mask_.cpu().clone().cpu().numpy().reshape(-1)
                    pred_mask_ = pred_mask_.cpu().clone().cpu().numpy().reshape(-1)
                    pred_mask_score_ = pred_mask_score_.cpu().clone().cpu().numpy().reshape(-1)

                    F1_a  = metrics.f1_score(mask_, pred_mask_, average='macro')
                    auc_a = metrics.roc_auc_score(mask_, pred_mask_score_)

                    pred_mask_[np.where(pred_mask_ == 0)] = 1
                    pred_mask_[np.where(pred_mask_ == 1)] = 0

                    F1_b  = metrics.f1_score(mask_, pred_mask_, average='macro')
                    if F1_a > F1_b:
                        F1 = F1_a
                    else:
                        F1 = F1_b
                    F1_lst.append(F1)
                    AUC_score = auc_a if auc_a > 0.5 else 1-auc_a
                    auc_lst.append(AUC_score)
        #print("segacc: ", seg_correct / seg_total)
        print("segacc: ", seg_correct / max(1, seg_total))
        print("F1: ", np.mean(F1_lst))
        print("AUC: ", np.mean(auc_lst))



if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='原 test_Convnext_HR.py 的推理入口，加设备/权重/数据集/日志开关')
    ap.add_argument('--val', default='0',
                    help='验证集，逗号分隔：0=columbia 1=coverage 2=casia 3=NIST16 4=DSO')
    ap.add_argument('--ckpt-dir', default='./checkpoint/Convnext_checkpoint')
    ap.add_argument('--ckpt-name', default='Convnext')
    ap.add_argument('--no-viz', action='store_true', help='不写 ./viz_eval/ 逐张 jpg（省时间）')
    cli = ap.parse_args()
    VAL_LIST = [int(v) for v in str(cli.val).split(',') if v.strip() != '']
    CKPT_DIR = cli.ckpt_dir
    CKPT_NAME = cli.ckpt_name
    SKIP_VIZ = bool(cli.no_viz)
    print('[配置] 设备 %s | 验证集 %s | 权重 %s/%s.pth | 数据根 %s'
          % (device, VAL_LIST, CKPT_DIR, CKPT_NAME,
             os.environ.get('IFDL_DATA_ROOT', './data_dir')))
    args = get_pscc_args()
    Inference_loc(args)
    # test(args)
