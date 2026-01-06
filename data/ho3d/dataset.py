# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

import torch
import torch.utils.data
from utils.preprocessing_ho3d import *
from utils.transforms import world2cam, cam2pixel, pixel2cam, transformManoParamsToCam, convert_pose_to_opencv
import json
from tqdm import tqdm
from utils.misc import get_root_rel_from_parent_rel_depths
from utils.misc import my_print
import os
import os.path as osp
import numpy as np
from config import cfg
import pickle

jointsMapManoToDefault = [
                         16, 15, 14, 13,
                         17, 3, 2, 1,
                         18, 6, 5, 4,
                         19, 12, 11, 10,
                         20, 9, 8, 7,
                         0]

class Dataset(torch.utils.data.Dataset):
    def __init__(self, transform, mode, annot_subset=None, capture=None, camera=None, seq_name_test=None):
        self.mode = mode  # train, test, val
        if mode == 'test':
            self.mode = 'evaluation' # train, test, val

        self.dataset_path = cfg.ho3d_anno_dir
        self.obj_kps_dir = cfg.obj_kps_dir
        self.dataset_seg_path = cfg.ho3d_seg_dir

        self.transform = transform
        self.joint_num = 21 # single hand
        self.root_joint_idx = {'right': 20, 'left': 41}
        self.joint_type = {'right': np.arange(0,self.joint_num), 'left': np.arange(self.joint_num,self.joint_num*2)}
        self.skeleton = load_skeleton(cfg.skeleton_file, self.joint_num*2)
        self.generate_new_datalist = cfg.generate_new_datalist
        self.use_single_hand_dataset = cfg.use_single_hand_dataset
        self.use_inter_hand_dataset = cfg.use_inter_hand_dataset     
        self.datalist_dir = cfg.datalistDir
            
        datalist_file_path = osp.join(self.datalistDir , self.mode + '_ho3d_datalist')
        datalist_file_path_sh = osp.join(datalist_file_path + '_sh_all.pkl')
        datalist_file_path_ih = osp.join(datalist_file_path + '_ih_all.pkl')

        # generate_new_datalist : whether to get datalist from existing file
        if osp.exists(datalist_file_path_sh) and osp.exists(datalist_file_path_ih):
            if (osp.getsize(datalist_file_path_sh) + osp.getsize(datalist_file_path_ih)) != 0:
                self.generate_new_datalist = False
        
        if self.generate_new_datalist is True:
            self.datalist = []
            self.datalist_sh = []
            self.datalist_ih = []
            self.sequence_names = []

            # load annotation
            with open(osp.join(self.dataset_path, self.mode+'.txt'), 'r') as f:
                self.filelist = f.readlines()
            self.filelist = [f.strip() for f in self.filelist]

            for fname in tqdm(self.filelist[::1]):
                seq_name = fname.split('/')[0]
                frame_idx = fname.split('/')[1]
                img_path = osp.join(self.dataset_path, self.mode, seq_name, 'rgb', frame_idx+'.png')
                anno_path = osp.join(self.dataset_path, self.mode, seq_name, 'meta', frame_idx+'.pkl')
                if seq_name_test is not None:
                    if seq_name_test != seq_name:
                        continue
                anno = load_pickle_data(anno_path)
                focal, princpt = np.array([anno['camMat'][0,0], anno['camMat'][1,1]], dtype=np.float32), np.array([anno['camMat'][0,2], anno['camMat'][1,2]], dtype=np.float32)
                if self.mode == 'evaluation':
                    anno_hand_joints_3d = np.expand_dims(anno['handJoints3D'],0)
                    anno_hand_joints_3d = np.concatenate([anno_hand_joints_3d, np.zeros((20,3))], axis=0)
                    anno['handPose'] = np.zeros((48,)) * 1.0
                    anno['handTrans'] = np.zeros((3,)) * 1.0
                    anno['handBeta'] = np.zeros((10,)) * 1.0
                else:
                    anno_hand_joints_3d = anno['handJoints3D']
                joint_cam = swap_coord_sys(anno_hand_joints_3d)[jointsMapManoToDefault]*1000
                joint_cam = np.concatenate([joint_cam, np.zeros_like(joint_cam)], axis=0)
                joint_img = cam2pixel(joint_cam, focal, princpt)[:,:2]
                
                obj_cam = swap_coord_sys(anno['objCorners3D'])*1000
                obj_img = cam2pixel(swap_coord_sys(anno['objCorners3D']), focal, princpt)[:,:2]  ## 8*3
                
                hand_type = 'right'
                joint_valid = np.ones((self.joint_num*2))
                joint_valid[21:] = 0

                obj_rot, obj_trans = convert_pose_to_opencv(anno['objRot'].squeeze(), anno['objTrans'])
                hand_type_valid = np.array([1.], dtype=np.float32)

                img_width, img_height = 640, 480
                if self.mode == 'evaluation':
                    hand_bb = np.array([[anno['handBoundingBox'][0], anno['handBoundingBox'][1]], [anno['handBoundingBox'][2], anno['handBoundingBox'][3]]])
                    tl = np.min(hand_bb, axis=0)
                    br = np.max(hand_bb, axis=0)
                    box_size = br - tl
                    bbox = np.concatenate([tl, box_size],axis=0)
                else:
                    tl = np.min(joint_img[joint_valid==1], axis=0)
                    br = np.max(joint_img[joint_valid==1], axis=0)
                    box_size = br - tl
                    bbox = np.concatenate([tl-30, box_size+30],axis=0)
                bbox = process_bbox(bbox, (img_height, img_width))
                abs_depth = {'right': joint_cam[self.root_joint_idx['right'],2], 'left': joint_cam[self.root_joint_idx['left'],2]}
                abs_root_joint = {'right': joint_cam[self.root_joint_idx['right']], 'left': joint_cam[self.root_joint_idx['left']]}

                obj_bb_rest = anno['objCorners3DRest']
                obj_kps_3d_rest = np.load(osp.join(self.obj_kps_dir, '%s.npy'%(anno['objName'])))
                obj_kps_3d = obj_kps_3d_rest.dot(cv2.Rodrigues(obj_rot)[0].T) + obj_trans
                obj_kps_2d = cam2pixel(obj_kps_3d, focal, princpt)[:,:2]
                obj_pose_valid = 1.

                cam_param = {'focal': focal, 'princpt': princpt}
                joint = {'cam_coord': joint_cam.astype(np.float32), 'img_coord': joint_img.astype(np.float32), 'valid': joint_valid.astype(np.float32)}
                object = {'cam_coord': obj_cam.astype(np.float32), 'img_coord': obj_img.astype(np.float32),
                        'obj_bb_rest': obj_bb_rest.astype(np.float32), 'obj_kps_2d':obj_kps_2d, 'obj_kps_3d':obj_kps_3d,
                        'obj_id': int(anno['objName'][:3]), 'obj_kps_3d_rest': obj_kps_3d_rest}
                data = {'img_path': img_path, 'seq_name': seq_name, 'cam_param': cam_param,
                        'bbox': bbox, 'joint': joint, 'object': object, 'hand_type': hand_type, 'hand_type_valid': hand_type_valid,
                        'abs_depth': abs_depth, 'file_name': frame_idx+'.png', 'capture': 0, 'cam': 0, 'abs_root_joint': abs_root_joint,
                        'frame': frame_idx, 'obj_rot': obj_rot, 'obj_trans': obj_trans, 'obj_pose_valid': obj_pose_valid}
                
                if hand_type == 'right' or hand_type == 'left':
                    self.datalist_sh.append(data)
                else:
                    self.datalist_ih.append(data)
                if seq_name not in self.sequence_names:
                    self.sequence_names.append(seq_name)
                    
            with open(datalist_file_path_sh, 'wb') as fs:
                pickle.dump(self.datalist_sh, fs)
            with open(datalist_file_path_ih, 'wb') as fi:
                pickle.dump(self.datalist_ih, fi)

        if self.use_single_hand_dataset is True:
            with open (datalist_file_path_sh, 'rb') as fsl:
                self.datalist_sh = pickle.load(fsl)
        else:
            self.datalist_sh = []
        if self.use_inter_hand_dataset is True:
            with open (datalist_file_path_ih, 'rb') as fil:
                self.datalist_ih = pickle.load(fil)
        else:
            self.datalist_ih = []

        self.datalist = self.datalist_sh + self.datalist_ih
        print('Number of annotations in single hand sequences: ' + str(len(self.datalist_sh)))
        print('Number of annotations in interacting hand sequences: ' + str(len(self.datalist_ih)))

    def handtype_str2array(self, hand_type):
        if hand_type == 'right':
            return np.array([1,0], dtype=np.float32)
        elif hand_type == 'left':
            return np.array([0,1], dtype=np.float32)
        elif hand_type == 'interacting':
            return np.array([1,1], dtype=np.float32)
        else:
            assert 0, print('Not supported hand type: ' + hand_type)
    
    def __len__(self):
        return len(self.datalist)

    def get_mano_vertices(self, pose, shape, transl, hand_type):
        mesh = self.mano_layer[hand_type](global_orient=torch.from_numpy(pose[:3]).float().unsqueeze(0),
                                              hand_pose=torch.from_numpy(pose[3:]).float().unsqueeze(0),
                                              betas=torch.from_numpy(shape).float().unsqueeze(0),
                                              transl=torch.from_numpy(transl).float().unsqueeze(0))

        return mesh.vertices[0].numpy(), self.mano_layer[hand_type].faces, mesh.joints[0].numpy()

    def restore_coord_cam_from_img(self, pred_joint_coord_img, inv_trans, data, do_flip):
        pred_joint_coord_img[:, 0] = pred_joint_coord_img[:, 0] / cfg.output_hm_shape[2] * cfg.input_img_shape[1]
        pred_joint_coord_img[:, 1] = pred_joint_coord_img[:, 1] / cfg.output_hm_shape[1] * cfg.input_img_shape[0]
        for j in range(self.joint_num * 2):
            pred_joint_coord_img[j, :2] = trans_point2d(pred_joint_coord_img[j, :2], inv_trans)
        # restore depth to original camera space

        pred_joint_coord_img[:, 2] = (pred_joint_coord_img[:, 2] / cfg.output_hm_shape[0] * 2 - 1) * (
                    cfg.bbox_3d_size / 2)


        # if cfg.dep_rel_to == 'parent':
        pred_joint_coord_img[:21, 2] = get_root_rel_from_parent_rel_depths(pred_joint_coord_img[:21,2])
        pred_joint_coord_img[21:, 2] = get_root_rel_from_parent_rel_depths(pred_joint_coord_img[21:, 2])

        # add root joint depth
        if do_flip:
            pred_joint_coord_img[self.joint_type['right'], 2] += data['abs_depth']['left']
            pred_joint_coord_img[self.joint_type['left'], 2] += data['abs_depth']['right']
        else:
            pred_joint_coord_img[self.joint_type['right'], 2] += data['abs_depth']['right']
            pred_joint_coord_img[self.joint_type['left'], 2] += data['abs_depth']['left']

        # back project to camera coordinate system
        pred_joint_coord_cam = pixel2cam(pred_joint_coord_img, data['cam_param']['focal'], data['cam_param']['princpt'])

        return pred_joint_coord_cam


    def __getitem__(self, idx):
        data = self.datalist[idx]
        img_path, bbox, joint, object, hand_type, hand_type_valid = data['img_path'], data['bbox'], data['joint'], data['object'], data['hand_type'], data['hand_type_valid']
        obj_rot, obj_trans = data['obj_rot'].copy(), data['obj_trans'].copy()
        joint_cam = joint['cam_coord'].copy(); joint_img = joint['img_coord'].copy(); joint_valid = joint['valid'].copy().astype(np.float32);
        obj_cam = object['cam_coord'].copy(); obj_img = object['img_coord'].copy(); obj_bb_rest = object['obj_bb_rest'];
        obj_kps_img = object['obj_kps_2d'].copy(); obj_kps_cam = object['obj_kps_3d'].copy(); obj_kps_rest = object['obj_kps_3d_rest'].copy()
        seq_name = data['seq_name']
        hand_type = self.handtype_str2array(hand_type)
        
        joint_coord = np.concatenate((joint_img, joint_cam[:,2,None].copy()),1)
        obj_coord = np.concatenate((obj_img, obj_cam[:,2,None].copy()),1)
        obj_kps_coord = np.concatenate((obj_kps_img, obj_kps_cam[:,2,None].copy()),1)

        # make the obj trans relative to hand, so that when augmentation is done its all good
        obj_trans = obj_trans - joint_cam[self.root_joint_idx['right']]/1000
        num_kps = obj_kps_coord.shape[0]
        joint_obj_coord = np.concatenate([joint_coord, obj_kps_coord, obj_coord],axis=0)
        joint_obj_cam = np.concatenate([joint_cam, obj_kps_cam, obj_cam],axis=0)

        # image load
        img = load_img(img_path)
        obj_seg = None
        # augmentation
        img, joint_obj_coord, joint_valid, hand_type, inv_trans, inv_trans_no_rot, do_flip,\
        joint_obj_cam, obj_seg, obj_rot, obj_trans =\
                augmentation(img, bbox, joint_obj_coord, joint_valid, hand_type, self.mode, self.joint_type,
                         joint_obj_cam, obj_seg, obj_rot, obj_trans)

        rel_root_depth = np.array([joint_coord[self.root_joint_idx['left'],2] - joint_coord[self.root_joint_idx['right'],2]],dtype=np.float32).reshape(1)
        obj_root_valid = np.array([1]) * 1.0
        root_valid = np.array([np.sum(joint_valid[21:])>0])*1.0

        # transform to output heatmap space
        joint_obj_coord, joint_valid, rel_root_depth, root_valid = transform_input_to_output_space(\
                        joint_obj_coord, joint_valid, rel_root_depth, root_valid,
                        self.root_joint_idx, self.joint_type, self.skeleton)
        
        joint_cam = joint_obj_cam[:42]
        obj_cam = joint_obj_cam[42:42+num_kps]
        obj_corners_cam = joint_obj_cam[42+num_kps:]
        
        joint_coord = joint_obj_coord[:42].astype(np.float32)
        obj_coord = joint_obj_coord[42:42+num_kps].astype(np.float32)
        obj_corners_coord = joint_obj_coord[42+num_kps:]

        obj_coord[:,2] = obj_coord[:,2] - obj_coord[0,2]
        img = self.transform(img.astype(np.float32)) / 255.
        
        # elif cfg.predict_type == 'vectors':
        joint_cam_no_trans = self.restore_coord_cam_from_img(joint_coord.copy(), inv_trans_no_rot, data, do_flip)

        rel_trans_hands_rTol = (joint_cam_no_trans[self.root_joint_idx['left']] - joint_cam_no_trans[
            self.root_joint_idx['right']]) / 1000
        rel_trans_obj = obj_trans
        if root_valid and (np.sum(joint_valid[:21]) == 0):  # when its only left hand image
            # when its only left hand, shift it closer to right hand
            rel_trans_hands_rTol = np.array([0.2, 0., 0.]).astype(np.float32)

        joint_cam_no_trans[self.joint_type['right']] -= joint_cam_no_trans[self.root_joint_idx['right']]
        joint_cam_no_trans[self.joint_type['left']] -= joint_cam_no_trans[self.root_joint_idx['left']]
        joint_cam_no_trans[self.joint_type['left']] += rel_trans_hands_rTol * 1000
        obj_kps_3d = obj_kps_rest.dot(cv2.Rodrigues(obj_rot)[0].T) + rel_trans_obj

        # use zero mask for now. Later if required put ones along padded pixels
        mask = np.zeros((img.shape[1], img.shape[2])).astype(np.bool)
        mask = self.transform(mask.astype(np.uint8))
        obj_pose_valid = data['obj_pose_valid']

        if 'AP1' in seq_name:
            # this is an unseen object, so pose cant be estimated
            obj_pose_valid *= 0

        if np.sum(img.numpy()) == 0:
            mano_valid *= False
            joint_valid *= 0
            root_valid *= 0
            hand_type_valid *= 0
            obj_pose_valid *= 0

        inputs = {'img': img, 'mask': mask}
        targets = {'joint_coord': joint_coord, 'rel_root_depth': rel_root_depth, 'hand_type': hand_type}
        meta_info = {'joint_valid': joint_valid, 'root_valid': root_valid, 'hand_type_valid': hand_type_valid, 
                     'inv_trans': inv_trans, 'capture': int(data['capture']), 'cam': int(data['cam']), 'frame': int(data['frame'])}

        return inputs, targets, meta_info
    

    def dump(self, pred_out_path, xyz_pred_list, verts_pred_list):
        """ Save predictions into a json file. """
        # make sure its only lists
        xyz_pred_list = [x.tolist() for x in xyz_pred_list]
        verts_pred_list = [x.tolist() for x in verts_pred_list]

        # save to a json
        with open(pred_out_path, 'w') as fo:
            json.dump(
                [
                    xyz_pred_list,
                    verts_pred_list
                ], fo)
        print('Dumped %d joints and %d verts predictions to %s' % (len(xyz_pred_list), len(verts_pred_list), pred_out_path))


    def evaluate(self, preds):
        print() 
        print('Evaluation start...')
        jointsNormalToManoMap = [20,
                                 7,6,5,
                                 11,10,9,
                                 19,18,17,
                                 15,14,13,
                                 3,2,1,
                                 0,4,8,12,16]
        gts = self.datalist
        preds_joint_coord, inv_trans, joint_valid_used = preds['joint_coord'], preds['inv_trans'], preds['joint_valid']
        
        assert len(gts) == len(preds_joint_coord)
        sample_num = len(gts)
        
        # init output containers
        xyz_pred_list, verts_pred_list = list(), list()

        for n in tqdm(range(sample_num),ncols=150):
            data = gts[n]
            bbox, cam_param, joint, gt_hand_type, hand_type_valid = data['bbox'], data['cam_param'], data['joint'], data['hand_type'], data['hand_type_valid']
            hand_type = data['hand_type']

            focal = cam_param['focal']
            princpt = cam_param['princpt']
            gt_joint_coord = joint['cam_coord']  
            gt_joint_img = joint['img_coord']
            joint_valid = joint['valid']

            # restore xy coordinates to original image space
            pred_joint_coord_img = preds_joint_coord[n].copy()
            pred_joint_coord_img[:,0] = pred_joint_coord_img[:,0]/cfg.output_hm_shape[2]*cfg.input_img_shape[1]
            pred_joint_coord_img[:,1] = pred_joint_coord_img[:,1]/cfg.output_hm_shape[1]*cfg.input_img_shape[0]
            for j in range(self.joint_num*2):
                pred_joint_coord_img[j,:2] = trans_point2d(pred_joint_coord_img[j,:2],inv_trans[n])
            pred_joint_coord_img[20,2] = 128
            # restore depth to original camera space
            pred_joint_coord_img[:,2] = (pred_joint_coord_img[:,2]/cfg.output_hm_shape[0] * 2 - 1) * (cfg.bbox_3d_size/2)
            # add root joint depth
            pred_joint_coord_img[self.joint_type['right'],2] += data['abs_depth']['right']
            pred_joint_coord_img[self.joint_type['left'],2] += data['abs_depth']['left']
            # back project to camera coordinate system
            pred_joint_coord_cam = pixel2cam(pred_joint_coord_img, focal, princpt)
            pred_joint_coord_cam[20,:] = data['abs_root_joint']['right']
            
            # root joint alignment
            for h in ('right', 'left'):
                pred_joint_coord_cam[self.joint_type[h]] = pred_joint_coord_cam[self.joint_type[h]] - pred_joint_coord_cam[self.root_joint_idx[h],None,:]
                gt_joint_coord[self.joint_type[h]] = gt_joint_coord[self.joint_type[h]] - gt_joint_coord[self.root_joint_idx[h],None,:]
                

            pred_joint_coord_cam = swap_coord_sys(pred_joint_coord_cam/1000)
            pred_joint_coord_img_new = swap_coord_sys(pred_joint_coord_img/1000)
            pred_joint_coord_cam = pred_joint_coord_cam[:21][jointsNormalToManoMap]
            pred_joint_coord_img_new = pred_joint_coord_img_new[:21][jointsNormalToManoMap]
            gt_joint_coord = gt_joint_coord[:21][jointsNormalToManoMap]
            
            verts = np.ones((778, 3)) # 3D coordinates of the shape vertices
            xyz_pred_list.append(pred_joint_coord_cam)
            verts_pred_list.append(verts)

        print('Start to dump results...')
        pred_out_path = os.path.join(cfg.output_dir, 'pred.json')
        # dump results
        self.dump(pred_out_path, xyz_pred_list, verts_pred_list)
        print('')
        print('Successfully dumped json file in ', pred_out_path)
        print('Please then zip -j this file and upload to leaderboard for evaluation.')

        return None, None, None
