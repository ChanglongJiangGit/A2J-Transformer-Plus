# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.


import os
import os.path as osp
import sys
import math
import numpy as np

def clean_file(path):
    for i in os.listdir(path): 
        content_path = os.path.join(path, i)
        if os.path.isdir(content_path):
            clean_file(content_path)
        else:
            assert os.path.isfile(content_path) is True 
            os.remove(content_path)



class Config:
    # ~~~~~~~~~~~~~~~~~~~~~~Dataset~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    ## Choose dataset
    dataset = 'rhd'  # InterHand2.6M ho3d rhd


    # ~~~~~~~~~~~~~~~~~~~~~~InterHand2.6M paths~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    ## Interhand2.6M dataset path. Please change to your dataset path.
    interhand_anno_dir = '/data/data3/jiangchanglong/datasets/Interhand2.6M_5fps/annotations/'
    interhand_images_path = '/data/data3/jiangchanglong/datasets/Interhand2.6M_5fps/images/'

    # ~~~~~~~~~~~~~~~~~~~~~~HO3D dataset paths~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    ## ho3d dataset path. Please change to your dataset path.
    ho3d_anno_dir = '/data/data3/jiangchanglong/datasets/HO3D_dataset/HO3D_v2/'
    ho3d_seg_dir = '/data/data3/jiangchanglong/datasets/HO3D_dataset/HO3D_v2_segmentations_rendered/'
    skeleton_file = '/data/data3/jiangchanglong/datasets/HO3D_dataset/HO3D_v2/skeleton.txt'
    obj_kps_dir = '/data/data3/jiangchanglong/datasets/HO3D_dataset/ho3d_object_kps/'
    
    # ~~~~~~~~~~~~~~~~~~~~~~RHD dataset paths~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    ## rhd dataset path. Please change to your dataset path.
    rhd_root_dir = '/data/data3/jiangchanglong/datasets/RHD_published_v2/'
    rootnet_output_path = '/data/data3/jiangchanglong/datasets/RHD_published_v2/rootnet_rhd_output.json'
    
    

    # ~~~~~~~~~~~~~~~~~~~~~~~~input, output~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    input_img_shape = (256, 256)
    output_hm_shape = (256, 256, 256)
    output_hm_shape_all = 256
    sigma = 2.5
    bbox_3d_size = 400
    bbox_3d_size_root = 400
    output_root_hm_shape = 64

    # ~~~~~~~~~~~~~~~~~~~~~~~~dataset config~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    use_single_hand_dataset = True ## Use single-handed data, default is True
    use_inter_hand_dataset = True ## Using interacting hand data, default is True
    generate_new_datalist = True ## Whether to generate new datalist, True for the first-run, False for rest
    if dataset in ['InterHand2.6M', 'ho3d', 'rhd']:
        keypoint_num = 42


    # ~~~~~~~~~~~~~~~~~~~~~~~~backbone config~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    resnet_type = 50 # 18, 34, 50, 101, 152
    num_feature_levels = 4
    lr_backbone = 1e-4
    masks = False
    backbone = 'resnet50' 
    dilation = True # If true, we replace stride with dilation in the last convolutional block (DC5)


    # ~~~~~~~~~~~~~~~~~~~~~~~~~model config~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    position_embedding = 'sine' #'sine' #'convLearned' # learned
    hidden_dim = 256
    dropout = 0.1
    nheads = 8
    dim_feedforward = 1024 # 2048
    enc_layers = 6
    dec_layers = 6
    pre_norm = False
    num_feature_levels = 4
    dec_n_points = 4
    enc_n_points = 4
    num_queries = 768  ## query numbers for stage 1, default is 256*3 = 768 
    ## surrounding anchor per joint for stage 2
    if dataset in ['InterHand2.6M', 'rhd']:
        num_points = 5  
    elif dataset in ['ho3d']:
        num_points = 10
    anchor_radius = 2.56  ## radius of the surrounding anchors
    num_queries_stage2 = keypoint_num + keypoint_num*num_points ## query numbers for stage 2
    two_stage = False  ## Whether to use the two-stage deformable-detr, default is False
    use_dab = True  ## Whether to use dab-detr, default is True.
    num_patterns = 0
    anchor_refpoints_xy = True  # Whether to use the anchor anchor point as the reference point coordinate, True.
    is_3D = True  # True  # True
    fix_anchor = True  # Whether to fix the position of reference points to prevent update, True.
    use_lvl_weights = False ##  ## Whether to assign different weights to the loss of each layer
    lvl_weights = [0.1, 0.15, 0.15, 0.15, 0.15, 0.3]


    # ~~~~~~~~~~~~~~~~~~~~~~~~training config~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    if dataset in ['InterHand2.6M', 'ho3d']:
        lr_dec_epoch = [24, 35]
        end_epoch = 42
    elif dataset in ['rhd']:
        lr_dec_epoch = [45,50]
        end_epoch = 60 
    lr = 1e-4
    lr_dec_factor = 5 
    train_batch_size = 24
    continue_train = False  ## Whether to continue training, default is False
    RegLossFactor = 3 ## Loss config


    # ~~~~~~~~~~~~~~~~~~~~~~~~test config~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    test_batch_size = 32
    trans_test = 'gt'


    # ~~~~~~~~~~~~~~~~~~~~~~~~others~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    num_thread = 8
    gpu_ids = '0'
    num_gpus = 1


    # ~~~~~~~~~~~~~~~~~~~~~~~~directory setup~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
    ## current file dir. change this path to your A2J-Transformer folder dir.
    cur_dir = '/data/data3/jiangchanglong/a2j_transformer/A2J_Transformer+'
    datalistDir = osp.join(cur_dir, 'datalist')
    data_dir = osp.join(cur_dir, 'data')
    main_dir = osp.join(cur_dir, 'main')
    all_output_dir = osp.join(cur_dir, 'output')
    output_dir = osp.join(all_output_dir, dataset)
    vis_2d_dir = osp.join(output_dir, 'vis_2d')
    vis_3d_dir = osp.join(output_dir, 'vis_3d')
    log_dir = osp.join(output_dir, 'log')
    result_dir = osp.join(output_dir, 'result')
    model_dir = osp.join(output_dir, 'model_dump') 
    tensorboard_dir = osp.join(output_dir, 'tensorboard_log')
    clean_tensorboard_dir = False
    clean_log_dir = False
    if clean_tensorboard_dir is True:
        clean_file(tensorboard_dir)
    if clean_log_dir is True:
        clean_file(log_dir)


    def set_args(self, gpu_ids, continue_train=False):
        self.gpu_ids = gpu_ids
        self.num_gpus = len(self.gpu_ids.split(','))
        self.continue_train = continue_train
        os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_ids
        print('>>> Using GPU: {}'.format(self.gpu_ids))


cfg = Config()
sys.path.insert(0, osp.join(cfg.cur_dir, 'common'))
from utils.dir import add_pypath, make_folder
add_pypath(osp.join(cfg.data_dir))
add_pypath(osp.join(cfg.data_dir, cfg.dataset))
add_pypath(osp.join(cfg.main_dir))
add_pypath(osp.join(cfg.datalistDir))
make_folder(cfg.all_output_dir)
make_folder(cfg.output_dir)
make_folder(cfg.model_dir)
make_folder(cfg.vis_2d_dir)
make_folder(cfg.vis_3d_dir)
make_folder(cfg.log_dir)
make_folder(cfg.result_dir)
make_folder(cfg.tensorboard_dir)