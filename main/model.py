# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import cv2
from config import cfg
import json

from anchor import *
from nets.layer  import MLP
from nets.position_encoding import build_position_encoding

# use dab-deformable-detr
from dab_deformable_detr.deformable_transformer import build_deforamble_transformer, build_deforamble_transformer_stage2
from dab_deformable_detr.backbone import build_backbone
from utils.miscdetr import inverse_sigmoid,NestedTensor,nested_tensor_from_tensor_list
import copy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class A2J_model(nn.Module):
    def __init__(self, backbone_net, position_embedding, transformer, transformer_stage2,  num_classes, 
                 num_queries, num_queries_stage2, num_feature_levels, with_box_refine=True, two_stage=False, use_dab=True, 
                 num_patterns=0, anchor_refpoints_xy=True, fix_anchor=False, is_3D=True, use_lvl_weights=False):
        """ Initializes the model.
        Parameters:
            backbone_net: torch module of the backbone to be used. 
            transformer: torch module of the transformer architecture. 
            num_classes: number of object classes, given 42
            num_queries: number of object queries, given 256*3
            num_feature_levels: number of feature layers used form backbone, default = 4
            with_box_refine: iterative bounding box refinement
            two_stage: two-stage Deformable DETR, default is False
            use_dab: using dab-deformable-detr
            num_patterns: number of pattern embeddings
            anchor_refpoints_xy: init the x,y of anchor boxes to A2J anchors and freeze them. 
            fix_anchor: if fix the reference points as the initial anchor points to stop renew them
            is_3D: if the model regresses 3D coords of the keypoints
        """
        super(A2J_model, self).__init__()
        self.backbone = backbone_net
        self.position_embedding = position_embedding
        self.transformer = transformer
        self.transformer_stage2 = transformer_stage2
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_queries_stage2 = num_queries_stage2 
        self.num_feature_levels = num_feature_levels
        self.with_box_refine = with_box_refine
        self.two_stage = two_stage
        self.use_dab = use_dab
        self.num_patterns = num_patterns
        self.anchor_refpoints_xy = anchor_refpoints_xy
        self.fix_anchor = fix_anchor
        self.is_3D = is_3D 
        self.use_lvl_weights = use_lvl_weights
        hidden_dim = transformer.d_model
        assert transformer.d_model == transformer_stage2.d_model
        
        self.bbox_embed_anchor = MLP(hidden_dim, hidden_dim, 2, 3) 
        if self.is_3D:
            self.bbox_embed_keypoints = MLP(hidden_dim, hidden_dim, self.num_classes *3, 3) 
            self.bbox_embed_keypoints_stage2 = MLP(hidden_dim, hidden_dim, self.num_classes *3, 3) 
        else:
            assert self.is_3D is False
            self.bbox_embed_keypoints = MLP(hidden_dim, hidden_dim, self.num_classes *2, 3) 
        self.anchor_weights = MLP(hidden_dim, hidden_dim, self.num_classes *1, 3)
        self.anchor_weights_stage2 = MLP(hidden_dim, hidden_dim, self.num_classes *1, 3)

        if not two_stage:
            if not use_dab:
                self.query_embed = nn.Embedding(num_queries, hidden_dim*2)
            else:
                self.tgt_embed = nn.Embedding(num_queries, hidden_dim)
                self.tgt_embed_stage2 = nn.Embedding(num_queries_stage2, hidden_dim)
                self.refpoint_embed = nn.Embedding(num_queries, 3)

                if anchor_refpoints_xy:
                    self.anchors = generate_all_anchors_3d()
                    self.anchors = torch.from_numpy(self.anchors).cuda().float() 
                    self.refpoint_embed.weight.data = self.anchors 
                    self.refpoint_embed.weight.data.requires_grad = False

        if num_feature_levels > 1:
            num_backbone_outs = len(self.backbone.strides) #8,16,32
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = self.backbone.num_channels[_] # [512, 1024, 2048]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(self.backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])
        
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        # if two-stage, the last class_embed and bbox_embed is for region proposal generation
        num_pred = (transformer.decoder.num_layers + 1) if two_stage else transformer.decoder.num_layers
        num_pred = (transformer_stage2.decoder.num_layers + 1) if two_stage else transformer_stage2.decoder.num_layers

        if with_box_refine:
            self.bbox_embed_anchor = _get_clones(self.bbox_embed_anchor, num_pred)
            self.transformer.decoder.bbox_embed = self.bbox_embed_anchor
            self.transformer_stage2.decoder.bbox_embed = self.bbox_embed_anchor
            
        else:
            nn.init.constant_(self.bbox_embed_anchor.layers[-1].bias.data[2:], -2.0)
            # self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            self.bbox_embed_anchor = nn.ModuleList([self.bbox_embed_anchor for _ in range(num_pred)])
            self.transformer.decoder.bbox_embed = None
            self.transformer_stage2.decoder.bbox_embed = None
            
        if two_stage:
            for box_embed in self.bbox_embed_anchor:
                nn.init.constant_(box_embed.layers[-1].bias.data[2:], 0.0)

        nn.init.constant_(self.bbox_embed_anchor[0].layers[-1].bias.data[2:], -2.0)
        self.bbox_embed_keypoints = _get_clones(self.bbox_embed_keypoints, num_pred)
        nn.init.constant_(self.bbox_embed_keypoints[0].layers[-1].bias.data[2:], -2.0)
        self.bbox_embed_keypoints_stage2 = _get_clones(self.bbox_embed_keypoints_stage2, num_pred)
        nn.init.constant_(self.bbox_embed_keypoints_stage2[0].layers[-1].bias.data[2:], -2.0)
        self.anchor_weights = _get_clones(self.anchor_weights, num_pred)
        nn.init.constant_(self.anchor_weights[0].layers[-1].bias.data[2:], -2.0)
        self.anchor_weights_stage2 = _get_clones(self.anchor_weights_stage2, num_pred)
        nn.init.constant_(self.anchor_weights_stage2[0].layers[-1].bias.data[2:], -2.0)

        self.a2jloss_new = a2jloss_new(is_3D = self.is_3D, use_lvl_weights= self.use_lvl_weights)
        self.generate_keypoints_coord_new = generate_keypoints_coord_new(self.num_classes, is_3D = self.is_3D)
        self.anchors_near_keypoints_offset = generate_anchors_near_keypoints_offset()
        self.anchors_near_keypoints_offset = torch.from_numpy(self.anchors_near_keypoints_offset).cuda().float() 


    def forward(self, inputs, targets, meta_info, mode):
        input_img = inputs['img']
        input_mask = inputs['mask']
        batch_size = input_img.shape[0]
        samples = NestedTensor(input_img, input_mask.squeeze(1))

        ## get pyramid features
        features, pos = self.backbone(samples)
        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None

        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)
        
        tgt_embed = self.tgt_embed.weight
        tgt_embed_stage2 = self.tgt_embed_stage2.weight

        ## Convert refanchor to [0,1] range
        refanchor = self.refpoint_embed.weight       # nq, 3
        refanchor = refanchor / cfg.output_hm_shape_all
        query_embeds = torch.cat((tgt_embed, refanchor), dim=1)
        
        ## Transformer module
        hs, init_reference, inter_references, enc_output = self.transformer(srcs, masks, pos, query_embeds)
        
        outputs_coords = []
        outputs_weights = []
        references = []

        ## Predict offset and weights for each layer. 
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference.squeeze(0).expand(batch_size,-1 ,-1)
            else:
                reference = inter_references[lvl - 1]
            outputs_weight = self.anchor_weights[lvl](hs[lvl]) 
            tmp = self.bbox_embed_keypoints[lvl](hs[lvl])
            reference = reference  * cfg.output_hm_shape_all
            outputs_coord = tmp * cfg.output_hm_shape_all
            outputs_coords.append(outputs_coord)
            outputs_weights.append(outputs_weight)
            references.append(reference)
            
        total_outputs_coord = torch.stack(outputs_coords)
        total_outputs_weights = torch.stack(outputs_weights)
        total_references = torch.stack(references)

        ## generate stage 1 output coords
        keypoints_coord, anchor = self.generate_keypoints_coord_new(total_outputs_coord, total_outputs_weights, total_references, meta_info)
        anchor_loss, regression_loss = self.a2jloss_new(keypoints_coord, anchor, targets['joint_coord'], meta_info['joint_valid'])
        pred_keypoints = keypoints_coord[-1]  ## b, j, 3
        
        ## For stage 2, generate adaptive joint-wise anchors
        old_refanchor = (self.refpoint_embed.weight).unsqueeze(0).repeat(batch_size,1,1) ## b, 768, 3
        anchor_near_keypoints = generate_anchors_near_keypoints(pred_keypoints, self.anchors_near_keypoints_offset.to(pred_keypoints.device))
        new_refanchor = torch.concat((anchor_near_keypoints, pred_keypoints), dim=1)

        ## Convert refanchor to [0,1] range
        new_refanchor = new_refanchor / cfg.output_hm_shape_all
        tgt_embed_stage2 = tgt_embed_stage2.unsqueeze(0).expand(batch_size, -1, -1)
        query_embeds_stage2 = torch.cat((tgt_embed_stage2, new_refanchor), dim=2)

        ## Transformer module for stage 2, re-use encoder embedding features
        hs_stage2, init_reference_stage2, inter_references_stage2 = self.transformer_stage2(srcs, masks, pos, query_embeds_stage2, enc_output)
        
        outputs_coords_stage2 = []
        outputs_weights_stage2 = []
        references_stage2 = []

        ## Predict offset and weights for each layer. 
        for lvl in range(hs_stage2.shape[0]):
            if lvl == 0:
                reference_stage2 = init_reference_stage2.squeeze(0).expand(batch_size,-1 ,-1)
            else:
                reference_stage2 = inter_references_stage2[lvl - 1]
            outputs_weight_stage2 = self.anchor_weights_stage2[lvl](hs_stage2[lvl]) 
            tmp_stage2 = self.bbox_embed_keypoints_stage2[lvl](hs_stage2[lvl]) 
            reference_stage2 = reference_stage2  * cfg.output_hm_shape_all
            outputs_coord_stage2 = tmp_stage2 * cfg.output_hm_shape_all

            outputs_coords_stage2.append(outputs_coord_stage2)
            outputs_weights_stage2.append(outputs_weight_stage2)
            references_stage2.append(reference_stage2)

        total_outputs_coord_stage2 = torch.stack(outputs_coords_stage2) ## A2Joffset
        total_outputs_weights_stage2 = torch.stack(outputs_weights_stage2)
        total_references_stage2 = torch.stack(references_stage2)
        
        ## generate stage 2 output coords
        keypoints_coord_stage2, anchor_stage2 = self.generate_keypoints_coord_new(total_outputs_coord_stage2, total_outputs_weights_stage2, total_references_stage2, meta_info)
        anchor_loss_stage2, regression_loss_stage2 = self.a2jloss_new(keypoints_coord_stage2, anchor_stage2, targets['joint_coord'], meta_info['joint_valid'])

        if mode == 'train':
            loss = {}
            loss['Cls_loss'] = anchor_loss
            loss['Reg_loss'] = regression_loss
            
            loss['A2Jloss'] = 1 *anchor_loss + regression_loss * cfg.RegLossFactor 
            loss['Stage2loss'] = 1 * anchor_loss_stage2 + regression_loss_stage2 * cfg.RegLossFactor 

            loss['total_loss'] =loss['A2Jloss'] + loss['Stage2loss'] * cfg.RegLossFactor 
            return loss

        elif mode == 'test':
            pred_keypoints = keypoints_coord_stage2[-1]
            pred_keypoints_stage1 = keypoints_coord[-1]

            out = {}
            out['joint_coord'] = pred_keypoints
            out['joint_coord_stage1'] = pred_keypoints_stage1

            if 'inv_trans' in meta_info:
                out['inv_trans'] = meta_info['inv_trans']
            if 'joint_coord' in targets:
                out['target_joint'] = targets['joint_coord']
            if 'joint_valid' in meta_info:
                out['joint_valid'] = meta_info['joint_valid']
            if 'hand_type_valid' in meta_info:
                out['hand_type_valid'] = meta_info['hand_type_valid']
            if "new_bbox" in meta_info:
                out["new_bbox"] = meta_info['new_bbox']
            if "cam_param_new" in meta_info:
                out["cam_param_new"] = meta_info['cam_param_new']
                
            return out



def get_model(mode):
    backbone_net = build_backbone(cfg)
    transformer = build_deforamble_transformer(cfg)
    transformer_stage2 = build_deforamble_transformer_stage2(cfg)
    position_embedding = build_position_encoding(cfg)
    model = A2J_model(backbone_net, 
                      position_embedding,
                      transformer,
                      transformer_stage2,
                      num_classes = cfg.keypoint_num, 
                      num_queries = cfg.num_queries, 
                      num_queries_stage2 = cfg.num_queries_stage2,
                      num_feature_levels = cfg.num_feature_levels, 
                      two_stage=cfg.two_stage,
                      use_dab=True,
                      num_patterns=cfg.num_patterns,
                      anchor_refpoints_xy=cfg.anchor_refpoints_xy,
                      fix_anchor = cfg.fix_anchor,
                      is_3D=cfg.is_3D,
                      use_lvl_weights=cfg.use_lvl_weights)
    
    ## Statistical Model Size
    print('BackboneNet No. of Params = %d M'%(sum(p.numel() for p in backbone_net.parameters() if p.requires_grad)/1e6))
    print('Transformer No. of Params = %d M'%(sum(p.numel() for p in transformer.parameters() if p.requires_grad)/1e6))
    print('Total No. of Params = %d M' % (sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6))

    return model