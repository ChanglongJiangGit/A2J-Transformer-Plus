import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import cfg
import os


def generate_all_anchors_3d():
    ## Initialize the 3D anchor points of stage 1
    x_center = 7.5
    y_center = 7.5
    stride = 16
    step_h = 16
    step_w = 16
    step_d = 3

    if cfg.dataset in ["InterHand2.6M", 'rhd']:
        d_center = 63.5
        stride_d = 64
    elif cfg.dataset == "ho3d":
        d_center = 128
        stride_d = 64

    anchors_h = np.arange(0,step_h) * stride + x_center
    anchors_w = np.arange(0,step_w) * stride + y_center
    anchors_d = np.arange(0,step_d) * stride_d + d_center
    anchors_x, anchors_y, anchors_z = np.meshgrid(anchors_h, anchors_w, anchors_d)
    all_anchors = np.vstack((anchors_x.ravel(), anchors_y.ravel(), anchors_z.ravel())).transpose()  #256*3
    return all_anchors

def generate_anchors_near_keypoints_offset():
    ## Initialize the adaptive anchor positions near each joint in the second stage.
    n_points = cfg.num_points
    radius = cfg.anchor_radius ## If the depth error is 8mm, then the radius is 4mm. Projecting this into a space of 0-256 gives a radius of 2.56.
    points = np.zeros((n_points, 3))

    ## Use Fibonacci grid to balance anchor sampling
    for n in range(0,n_points):
        phi = np.arccos(-1.0 + (2.0 * (n+1) - 1.0) / n_points)
        theta = np.sqrt(n_points * np.pi) * phi
        points[n][0] = radius * np.cos(theta) * np.sin(phi)
        points[n][1] = radius * np.sin(theta) * np.sin(phi)
        points[n][2] = radius * np.cos(phi)
    points = np.array(points)
    return points
    
def generate_anchors_near_keypoints(pred_keypoints, init_anchors):
    ## Input the keypoint prediction results from the first stage
    ## Generate dynamic anchor points for the second stage.
    batch_size, j, _ = pred_keypoints.shape
    total_anchors = []
    init_anchors_batch = init_anchors.unsqueeze(0).expand(batch_size,-1,-1)
    for i in range(0,j):
        center = pred_keypoints[:,i,:].unsqueeze(1)
        each_anchors = init_anchors_batch + center
        total_anchors.append(each_anchors)
    total_anchors_near_keypoints = torch.stack(total_anchors).permute(1,0,2,3).reshape(batch_size,j*cfg.num_points,3)
    return total_anchors_near_keypoints



class generate_keypoints_coord_new(nn.Module): 
    def __init__(self, num_joints, is_3D=True):
        super(generate_keypoints_coord_new, self).__init__()
        self.is_3D = is_3D
        self.num_joints = num_joints

    def forward(self, total_coords, total_weights, total_references, meta_info):
        lvl_num, batch_size, a, _ = total_coords.shape
        total_coords = total_coords.reshape(lvl_num, batch_size, a, self.num_joints, -1)  ## l,b,a,j,3 = 6,b,768,42,3
        
        weights_softmax = F.softmax(total_weights, dim=2)
        weights = torch.unsqueeze(weights_softmax, dim=4).expand(-1,-1,-1,-1, 3) 
        
        keypoints = torch.unsqueeze(total_references, dim = 3).expand(-1,-1,-1,self.num_joints,-1) + total_coords
        pred_keypoints = (keypoints * weights).sum(2)  ## l,b,a,3 = 6,b,42,3
        anchors = (torch.unsqueeze(total_references, dim = 3) * weights).sum(2)

        return pred_keypoints, anchors


class a2jloss_new(nn.Module):
    def __init__(self, spatialFactor=0.5, is_3D=True, use_lvl_weights=False):
        super(a2jloss_new, self).__init__()
        self.is_3D = is_3D
        self.spatialFactor = spatialFactor
        self.use_lvl_weights = use_lvl_weights
        if self.use_lvl_weights is True:
            self.lvl_weights = cfg.lvl_weights

    def forward(self, total_keypoints_coord, total_anchor, annotations, joint_valid):
        lvl_num, batch_size, j, _ = total_keypoints_coord.shape
        # total_keypoints_coord  ## l,b,j,3
        # total_anchor           ## l,b,j,3
        # annotations            ##   b,j,3
        # joint_valid            ##   b,j
        
        total_annotations = torch.unsqueeze(annotations,0).expand(lvl_num,-1,-1,-1)  ## l,b,j,3 = 6,b,42,3
        total_joint_valid = joint_valid[None,:,:,None].expand(lvl_num,-1,-1, 3)  ## l,b,j,3 = 6,b,42,3
        
        per_batch_valid_num = torch.sum(joint_valid, dim = 1)
        per_batch_valid_num = torch.where(
                    torch.le(per_batch_valid_num, 0.5),
                    per_batch_valid_num+1,
                    per_batch_valid_num
        )
        per_batch_valid_num = torch.unsqueeze(per_batch_valid_num,0).expand(lvl_num,-1) * 3

        anchor_diff = torch.abs(total_anchor - total_annotations)
        anchor_loss = torch.where(
                    torch.le(anchor_diff, 1),
                    0.5 * 1 * torch.pow(anchor_diff, 2),
                    anchor_diff - 0.5 / 1
                    )
        anchor_loss_valid = (anchor_loss * total_joint_valid).reshape(lvl_num, batch_size, -1)  ## l,b,j*3 = 6,b,126
        anchor_loss_mean_batch = torch.mean(torch.sum(anchor_loss_valid, 2)/ per_batch_valid_num, 1)  ## l,b = 6,b -->  l = 6

        regression_diff_xy = torch.abs(total_keypoints_coord[:,:,:,0:2] - total_annotations[:,:,:,0:2])
        regression_loss_xy = torch.where(
                    torch.le(regression_diff_xy, 1),
                    0.5 * 1 * torch.pow(regression_diff_xy, 2),
                    regression_diff_xy - 0.5 / 1
                    )
        regression_diff_z = torch.abs(total_keypoints_coord[:,:,:,2] - total_annotations[:,:,:,2])
        regression_loss_z = torch.where(
                    torch.le(regression_diff_z, 3),
                    0.5 * (1/3) * torch.pow(regression_diff_z, 2),
                    regression_diff_z - 0.5 / (1/3)
                    )
        regression_loss = torch.cat((regression_loss_xy * self.spatialFactor, regression_loss_z.unsqueeze(3)), dim = 3)
        regression_loss_valid = (regression_loss * total_joint_valid).reshape(lvl_num, batch_size, -1)  ## l,b,j*3 = 6,b,126
        regression_loss_mean_batch = torch.mean(torch.sum(regression_loss_valid, 2)/ per_batch_valid_num, 1)  ## l,b = 6,b -->  l = 6
        
        if self.use_lvl_weights is True:
            anchor_loss_output = torch.mean(anchor_loss_mean_batch * torch.tensor(self.lvl_weights).to(anchor_loss_mean_batch.device))
            regression_loss_output = torch.mean(regression_loss_mean_batch * torch.tensor(self.lvl_weights).to(regression_loss_mean_batch.device))
        else:
            anchor_loss_output = torch.mean(anchor_loss_mean_batch)
            regression_loss_output = torch.mean(regression_loss_mean_batch)
        
        return anchor_loss_output, regression_loss_output