import torch
from torch.nn import functional as F

import torch.nn as nn
# import resnet
from nets.resnet import resnet50
from config import cfg
 

def make_linear_layers(feat_dims, relu_final=True):
    layers = []
    for i in range(len(feat_dims)-1):
        layers.append(nn.Linear(feat_dims[i], feat_dims[i+1]))

        # Do not use ReLU for final estimation
        if i < len(feat_dims)-2 or (i == len(feat_dims)-2 and relu_final):
            layers.append(nn.ReLU(inplace=True))

    return nn.Sequential(*layers)



class ResNetBackBone(nn.Module):
    def __init__(self):
        super(ResNetBackBone, self).__init__()
        
        self.model = resnet50(pretrained=True)
        
    def forward(self, x): 
        n, c, h, w = x.size()  # x: [B, 3, H ,W] 
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x1 = self.model.layer1(x)
        x2 = self.model.layer2(x1)
        x3 = self.model.layer3(x2)
        x4 = self.model.layer4(x3)
        
        return torch.stack(x2,x3,x4)




class DepthRegressionModel(nn.Module):
    def __init__(self, num_features_in, num_anchors=1, num_classes=42, feature_size=256): #feature_size代表了滤波器数量
        super(DepthRegressionModel, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(feature_size)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(feature_size)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(feature_size)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(feature_size)
        self.act4 = nn.ReLU()

        # self.output = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)

        self.avgpool33 = nn.AvgPool2d(kernel_size=(3,3), stride=1)
        self.avgpool13 = nn.AvgPool2d(kernel_size=(1,3), stride=1)
        self.avgpool31 = nn.AvgPool2d(kernel_size=(3,1), stride=1)

        self.output11 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
        self.output33 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
        self.output13 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
        self.output31 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)


    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.act3(out)
        out = self.conv4(out)
        out = self.bn4(out)
        out = self.act4(out)
        out_dict = {}

        # out is B x C x W x H, with C = 3*num_anchors  
        finalout = []
        for out in out_dict.values():

            out1 = out.permute(0, 3, 2, 1)
            batch_size, width, height, channels = out1.shape
            out2 = out1.view(batch_size, width, height, self.num_anchors, self.num_classes)
            out3 = out2.contiguous().view(out2.shape[0], -1, self.num_classes)
            finalout.append(out3)

        return finalout  


class RegressionModel(nn.Module):
    def __init__(self, num_features_in, num_anchors=1, num_classes=42, feature_size=256): 
        super(RegressionModel, self).__init__()

        self.hand_fc = make_linear_layers([2048,512,2],relu_final=False)
        self.root_fc = make_linear_layers([2048,512,cfg.output_root_hm_shape],relu_final=False)

        self.weight_pool = nn.AdaptiveAvgPool2d((1,1))
        self.weight_fc = nn.Linear(in_features= 256, out_features= 1, bias=False)


        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(feature_size)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(feature_size)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(feature_size)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(feature_size)
        self.act4 = nn.ReLU()

        self.avgpool33 = nn.AvgPool2d(kernel_size=(3,3), stride=1)
        self.avgpool13 = nn.AvgPool2d(kernel_size=(1,3), stride=1)
        self.avgpool31 = nn.AvgPool2d(kernel_size=(3,1), stride=1)

    def soft_argmax_1d(self, heatmap1d):
        heatmap1d = F.softmax(heatmap1d, 1)
        accu = heatmap1d * torch.arange(cfg.output_root_hm_shape).float().cuda()[None,:]
        coord = accu.sum(dim=1)
        return coord

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.act3(out)
        out = self.conv4(out)
        out = self.bn4(out)
        out = self.act4(out)

        avgpool11 = out
        avgpool33 = self.avgpool33(out)
        avgpool13 = self.avgpool13(out)
        avgpool31 = self.avgpool31(out)

        global_avgpool11 = self.weight_pool(avgpool11).squeeze(3).squeeze(2)
        global_avgpool33 = self.weight_pool(avgpool33).squeeze(3).squeeze(2)
        global_avgpool13 = self.weight_pool(avgpool13).squeeze(3).squeeze(2)
        global_avgpool31 = self.weight_pool(avgpool31).squeeze(3).squeeze(2)

        fc11 = self.weight_fc(global_avgpool11) 
        # fc11 = self.weight_fc2(fc11)
        fc33 = self.weight_fc(global_avgpool33)
        # fc33 = self.weight_fc2(fc33)
        fc13 = self.weight_fc(global_avgpool13)
        # fc13 = self.weight_fc2(fc13)
        fc31 = self.weight_fc(global_avgpool31)
        # fc31 = self.weight_fc2(fc31)

        out_dict = {}
        finalout = []
        out_for_weight = []
        for out in out_dict.values():

            out1 = out.permute(0, 3, 2, 1)
            batch_size, width, height, channels = out1.shape
            out2 = out1.view(batch_size, width, height, self.num_anchors, self.num_classes, 2) 
            out3 = out2.contiguous().view(out2.shape[0], -1, self.num_classes, 2)

            finalout.append(out3)

        out_weight = torch.concat((fc11,fc33,fc13,fc31),dim = 1)
        out_weight = F.softmax(out_weight,dim=1)  # batch_size * 4
        out_weight = out_weight.permute(1,0) # 4*batch_size

        img_feat_gap = F.avg_pool2d(x, (x.shape[2],x.shape[3])).view(-1,2048)
        root_heatmap1d = self.root_fc(img_feat_gap)
        root_depth = self.soft_argmax_1d(root_heatmap1d).view(-1,1)
        hand_type = torch.sigmoid(self.hand_fc(img_feat_gap))

        return finalout ,hand_type, root_depth , out_weight



class  ClassificationModel(nn.Module):
    def __init__(self, num_features_in, num_anchors=1, num_classes=42, prior=0.01, feature_size=256):
        super(ClassificationModel, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(feature_size)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(feature_size)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(feature_size)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(feature_size)
        self.act4 = nn.ReLU()

        self.avgpool33 = nn.AvgPool2d(kernel_size=(3,3), stride=1)
        self.avgpool13 = nn.AvgPool2d(kernel_size=(1,3), stride=1)
        self.avgpool31 = nn.AvgPool2d(kernel_size=(3,1), stride=1)

        self.output11 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
        self.output33 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
        self.output13 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
        self.output31 = nn.Conv2d(feature_size, num_anchors*num_classes, kernel_size=3, padding=1)
                
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.act3(out)
        out = self.conv4(out)
        out = self.bn4(out)
        out = self.act4(out)


        avgpool11 = out
        avgpool33 = self.avgpool33(out)
        avgpool13 = self.avgpool13(out)
        avgpool31 = self.avgpool31(out)

        out11 = self.output11(avgpool11)
        out33 = self.output33(avgpool33)
        out13 = self.output13(avgpool13)
        out31 = self.output31(avgpool31)
        
        # out = self.output(out)

        out_dict = {}

        out_dict['out11'] = out11  #16*42*16*16 = 16*256*42
        out_dict['out33'] = out33  #16*42*14*14 = 16*196*42
        out_dict['out13'] = out13  #16*42*16*14 = 16*224*42
        out_dict['out31'] = out31  #16*42*14*16 = 16*224*42

        # out is B x C x W x H, with C = 3*num_anchors 
        finalout = []
        for out in out_dict.values():

            out1 = out.permute(0, 3, 2, 1)
            batch_size, width, height, channels = out1.shape
            out2 = out1.view(batch_size, width, height, self.num_anchors, self.num_classes) 
            out3 = out2.contiguous().view(out2.shape[0], -1, self.num_classes)
            finalout.append(out3)

        return finalout

def ClassificationModelTwoHand(x_all,x1_all): #x:21 x1:2
    x2_all = []
    for i in range(0,len(x_all)):
        x = x_all[i]
        x1 = x1_all[i]
        b,c,j = x.size()
        b1,c1,j1 = x1.size()
        if b !=b1 or c != c1:
            print('channel dismatch!!!')
        x2 = x.repeat(1,1,2)

        for n in range(0,j1):
            for m in range(0,j):
                x2[:,:,n*20+m] = x[:,:,m] * x1[:,:,n]
                
        x2_all.append(x2)

    return x2_all





