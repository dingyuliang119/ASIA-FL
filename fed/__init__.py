"""fed —— 叠加在 Convnext_our 之上的联邦版本（原仓库文件一行不改）。

分工
----
原仓库（只读，不改）            fed/（新增）
---------------------------   --------------------------------------------
network/ours_ding.NestedUNet    origapi.build_model()       同一网络
train.py 的训练循环             engine.local_train()        逐行对应 95-204
train.py 的平衡 BCE             losses.balanced_bce()       逐位复刻 108-165
utils/config.get_pscc_args      origapi.build_args()        同一份参数对象
utils/utils.adjust_learning_rate engine.ladder_lr()         同一套阶梯（含夹取）
utils/load_tdata.data_aug       data.DomainDataset         同一 8 旋转增强
utils/load_tdata.generate_4masks data.DomainDataset         同一多尺度掩膜
test_Convnext_HR 的 F1/AUC      metrics.per_image_f1_auc()  同一公式
IMD_dataloader/eval_dataset_*   origapi.official_loader()   同一测试集

新增的只有联邦那一层：delta（稀疏通道 ΔW）、admit（双阈值准入）、
server（可信服务端注入）、config（旋钮）、data（业务线切分）。
"""
