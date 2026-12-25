import os
import numpy as np
np.seterr(divide='ignore',invalid='ignore')
from network.ours_ding import NestedUNet

from tensorboardX import SummaryWriter
import torch
from torch.nn import functional as F
import torch.nn as nn
from utils.load_tdata import TrainData,Finetune_TrainData
from torch.utils.data import DataLoader
from IMD_dataloader import eval_dataset_loader_init
from utils.utils import findLastCheckpoint, save_image, adjust_learning_rate
from utils.config import get_pscc_args
torch.autograd.set_detect_anomaly(False)


device = torch.device('cuda:0')
device_ids = [0]
torch.manual_seed(40)
# for dice loss
def dice_loss(out, gt, smooth = 1.0):
    gt = gt.view(-1)
    out = out.view(-1)

    intersection = (gt * out).sum()
    dice = (2.0 * intersection + smooth) / (torch.square(gt).sum() + torch.square(out).sum() + smooth)

    return 1.0 - dice

def train(args):
    # define backbone
    FENet_name = 'Convnext'
    FENet = NestedUNet()

    # load train data
    #train_data_loader = DataLoader(TrainData(args), batch_size=args['train_bs'], shuffle=True, num_workers=8)
    #finetune
    train_data_loader = DataLoader(Finetune_TrainData(args), batch_size=args['train_bs'], shuffle=True, num_workers=8)
    # train_data_loader, data_label = eval_dataset_loader_init(args,batch_size=6, val_tag=3)  

    FENet = FENet.to(device)


    params = list(FENet.parameters())
    optimizer = torch.optim.Adam(params, lr=args['learning_rate'])

    FENet = nn.DataParallel(FENet, device_ids=device_ids)


    FENet_dir = './checkpoint/{}_checkpoint'.format(FENet_name)
    if not os.path.exists(FENet_dir):
        os.mkdir(FENet_dir)

    # load FENet weight
    try:
        FENet_weight_path = '{}/{}.pth'.format(FENet_dir, FENet_name)
        FENet_state_dict = torch.load(FENet_weight_path, map_location='cuda:0')
        FENet.load_state_dict(FENet_state_dict)
        print('{} weight-loading succeeds: {}'.format(FENet_name, FENet_weight_path))
    except:
        print('{} weight-loading fails'.format(FENet_name))


    # validation
    print('length of traindata: {}'.format(len(train_data_loader)))
    # previous_score = validation(FENet, args)
    previous_score = 0.6
    print('previous_score {0:.4f}'.format(previous_score))

    # cross entropy loss
    authentic_ratio = args['train_ratio'][0]
    fake_ratio = 1 - authentic_ratio
    print('authentic_ratio: {}'.format(authentic_ratio), 'fake_ratio: {}'.format(fake_ratio))
    weights = [1. / authentic_ratio, 1. / fake_ratio]
    weights = torch.tensor(weights)
    CE_loss = nn.CrossEntropyLoss(weight=weights).to(device)

    BCE_loss_full = nn.BCEWithLogitsLoss(reduction='none').to(device)

    initial_epoch = findLastCheckpoint(save_dir=FENet_dir)

    if initial_epoch > 0:
        try:
            FENet_checkpoint = torch.load(
                '{0}/{1}_{2}.pth'.format(FENet_dir, FENet_name, initial_epoch))
            FENet.load_state_dict(FENet_checkpoint['model'])
            print("resuming FENet by loading epoch {}".format(initial_epoch))

        except:
            print('cannot load checkpoint on epoch {}'.format(initial_epoch))
            initial_epoch = 0
            print("resuming by loading epoch {}".format(initial_epoch))

    for epoch in range(initial_epoch, args['num_epochs']):

        adjust_learning_rate(optimizer, epoch, args['lr_strategy'], args['lr_decay_step'])
        seg_total, seg_correct, seg_loss_sum,edge_loss_sum = [0] * 4
        cls_total, cls_correct, cls_loss_sum = [0] * 3

        for batch_id, train_data in enumerate(train_data_loader):

            image, masks, cls = train_data
            cls[cls != 0] = 1

            mask1, mask2, mask3, mask4 = masks

            # median-frequency class weighting
            mask1_balance = torch.ones_like(mask1)
            if (mask1 == 1).sum():
                mask1_balance[mask1 == 1] = 0.5 / ((mask1 == 1).sum().to(torch.float) / mask1.numel())
                mask1_balance[mask1 == 0] = 0.5 / ((mask1 == 0).sum().to(torch.float) / mask1.numel())
            else:
                print('Mask1 balance is not working!')

            mask2_balance = torch.ones_like(mask2)
            if (mask2 == 1).sum():
                mask2_balance[mask2 == 1] = 0.5 / ((mask2 == 1).sum().to(torch.float) / mask2.numel())
                mask2_balance[mask2 == 0] = 0.5 / ((mask2 == 0).sum().to(torch.float) / mask2.numel())
            else:
                print('Mask2 balance is not working!')

            mask3_balance = torch.ones_like(mask3)
            if (mask3 == 1).sum():
                mask3_balance[mask3 == 1] = 0.5 / ((mask3 == 1).sum().to(torch.float) / mask3.numel())
                mask3_balance[mask3 == 0] = 0.5 / ((mask3 == 0).sum().to(torch.float) / mask3.numel())
            else:
                print('Mask3 balance is not working!')

            mask4_balance = torch.ones_like(mask4)
            if (mask4 == 1).sum():
                mask4_balance[mask4 == 1] = 0.5 / ((mask4 == 1).sum().to(torch.float) / mask4.numel())
                mask4_balance[mask4 == 0] = 0.5 / ((mask4 == 0).sum().to(torch.float) / mask4.numel())
            else:
                print('Mask4 balance is not working!')

            image = image.to(device)
            mask1, mask2, mask3, mask4 = mask1.to(device), mask2.to(device), mask3.to(device), mask4.to(device)
            mask1_balance, mask2_balance, mask3_balance, mask4_balance, = mask1_balance.to(device), mask2_balance.to(
                device), mask3_balance.to(device), mask4_balance.to(device)

            cls = cls.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # feature extraction network
            FENet.train()
            feat = FENet(image)


            # pred_mask1, pred_mask2, pred_mask3, pred_mask4 = pred_mask1.squeeze(dim=1), pred_mask2.squeeze(
            #     dim=1), pred_mask3.squeeze(dim=1), pred_mask4.squeeze(dim=1)

            pred_mask = feat.squeeze(dim=1)
            # noise_pred = noise.squeeze(dim=1)
            # pred_mask3 = pred_mask3.squeeze(dim=1)

            # mask1_loss = torch.mean(BCE_loss_full(pred_mask1, mask1) * mask1_balance)
            # mask2_loss = torch.mean(BCE_loss_full(pred_mask2, mask2) * mask2_balance)
            # mask3_loss = torch.mean(BCE_loss_full(pred_mask3, mask3) * mask3_balance)
            # mask4_loss = torch.mean(BCE_loss_full(pred_mask4, mask4) * mask4_balance)

            # bce = BCE_loss_full(pred_mask, mask1)
            mask_main_loss = torch.mean(BCE_loss_full(pred_mask, mask1) * mask1_balance)
            # edge_loss_1 = boundary_iou_loss(pred_mask,mask1)
            # print(edge_loss_1)
            # noise_loss = F.binary_cross_entropy_with_logits(
            #     noise_pred, mask1
            # )
            seg_loss = mask_main_loss
            loss = seg_loss
            #
            # loss = seg_loss

            loss.backward()
            optimizer.step()

            # localization
            binary_mask1 = torch.zeros_like(pred_mask)
            binary_mask1[pred_mask > 0.5] = 1
            binary_mask1[pred_mask <= 0.5] = 0

            seg_correct += (binary_mask1 == mask1).sum().item()
            seg_total += int(torch.ones_like(mask1).sum().item())


            # print statistics
            seg_loss_sum += seg_loss.item()
            # edge_loss_sum += noise_loss.item()

            if batch_id % 3 == 1:
                print(
                    '[{0}, {1}] batch_loc_acc: [{2}/{3}] {4:.2f}, seg_loss: {5:.4f};'.format(epoch + 1, batch_id + 1, seg_correct, seg_total,
                                               seg_correct / seg_total * 100,
                                               seg_loss_sum / 100))

                seg_total, seg_correct, seg_loss_sum, cls_total, cls_correct, cls_loss_sum = [0] * 6

        if epoch % 5 == 0:
            FENet_checkpoint = {'model': FENet.state_dict(),
                                'optimizer': optimizer.state_dict()}
            torch.save(FENet_checkpoint,
                       '{0}/{1}_{2}.pth'.format(FENet_dir, FENet_name, epoch + 1))


            current_score = validation(FENet, args)
            print('current_score: {0:.4f}'.format(current_score))
            

            if current_score >= previous_score:
                torch.save(FENet.state_dict(), '{0}/{1}.pth'.format(FENet_dir, FENet_name))
                previous_score = current_score


def validation(FENet, args):
    #val_data_loader = DataLoader(ValData(args), batch_size=args['val_bs'], shuffle=False, num_workers=8)
    pred_soft_ncls = []
    ncls = []
    F1_lst, auc_lst = [], []
    seg_correct, seg_total, cls_correct, cls_total = [0] * 4
    val_list = [3]#[0,1,2,3,4]
    for val_tag in val_list:
        val_data_loader, data_label = eval_dataset_loader_init(args, val_tag)        
        print(f"working on the dataset: {data_label}.")

        

        for batch_id, val_data in enumerate(val_data_loader):

            image, mask, cls, name , mask_name = val_data

            image = image.to(device)
            mask = mask.to(device)
            cls[cls != 0] = 1
            cls = cls.to(device)

            with torch.no_grad():

                # feature extraction network
                FENet.eval()
                feat  = FENet(image)
                pred_mask= feat


            if pred_mask.shape != mask.shape:
                pred_mask = F.interpolate(pred_mask, size=(mask.size(1), mask.size(2)), mode='bilinear', align_corners=True)

            binary_mask1 = torch.zeros_like(pred_mask)
            binary_mask1[pred_mask > 0.5] = 1
            binary_mask1[pred_mask <= 0.5] = 0

            seg_correct += (binary_mask1 == mask).sum().item()
            seg_total += int(torch.ones_like(mask).sum().item())

            

            if args['save_tag']:
                save_image(binary_mask1, name, data_label)
            
    return (seg_correct / seg_total)

def boundary_iou_loss(pred, gt, dilation=3):
    pred_b = (F.max_pool2d(pred, dilation, 1, dilation//2) -
              F.avg_pool2d(pred, dilation, 1, dilation//2))
    gt_b = (F.max_pool2d(gt, dilation, 1, dilation//2) -
            F.avg_pool2d(gt, dilation, 1, dilation//2))
    return 1 - (pred_b * gt_b).sum() / ((pred_b + gt_b).sum() + 1e-6)



if __name__ == '__main__':
    args = get_pscc_args()
    train(args)
